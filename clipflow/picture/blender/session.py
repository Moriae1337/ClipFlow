"""Keep a single approved native scene resident for bounded interactive edits."""

import math
import shutil
import threading
from fractions import Fraction
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from clipflow.core import graphics_trust
from clipflow.core.files import StagingDirectory
from clipflow.core.workspace import Workspace
from clipflow.picture.blender.blender_process import BlenderWorker, encode_draft, verify_samples
from clipflow.picture.blender.executable import SCENE_RUNTIME, blender_path
from clipflow.picture.blender.scenes import BlenderChange, draft_result, scene_fingerprint

IDLE_SECONDS = 600
MAX_SAMPLES = 360


class LiveStep(BaseModel):
    """Use inclusive Blender frames and a target sampling rate in frames per second."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["inspect", "edit", "frame", "draft"]
    changes: Optional[list[BlenderChange]] = Field(None, min_length=1, max_length=128)
    frame: Optional[StrictInt] = Field(None, ge=1)
    end_frame: Optional[StrictInt] = Field(None, ge=1)
    height: StrictInt = Field(480, ge=32, le=1080)
    fps: StrictInt = Field(12, ge=1, le=60)
    query: str = ""
    object_type: str = ""
    offset: StrictInt = Field(0, ge=0)
    limit: StrictInt = Field(16, ge=1, le=32)

    @model_validator(mode="after")
    def validate_fields(self):
        allowed = {"inspect": {"query", "object_type", "offset", "limit", "frame"},
                   "edit": {"changes"}, "frame": {"frame", "height"},
                   "draft": {"frame", "end_frame", "height", "fps"}}
        if self.model_fields_set - allowed[self.action] - {"action"}:
            raise ValueError("Unexpected fields for this live action")
        if self.action == "edit" and not self.changes:
            raise ValueError("Supply at least one change")
        if self.action == "frame" and self.frame is None:
            raise ValueError("Supply a frame")
        return self


def sample_plan(report: dict, step: LiveStep) -> tuple[dict, Fraction]:
    """Sample without changing the duration of the inclusive source interval."""
    start = step.frame or report["frame_start"]
    end = start if step.action == "frame" else step.end_frame or report["frame_end"]
    if not report["frame_start"] <= start <= end <= report["frame_end"]:
        raise ValueError("Frame range outside the live scene")
    if not report["camera"] or set(report["warnings"]).intersection({
        "missing_camera", "multiview_enabled", "render_border_enabled", "unsupported_frame_rate",
        "missing_external_files",
    }):
        raise ValueError("Resolve camera, rate, files, border or multiview warnings first")
    source = Fraction(report["fps"]) / Fraction(report["fps_base"]).limit_denominator(10000)
    length = end - start + 1
    count = min(length, math.ceil(length * step.fps / source))
    if count > MAX_SAMPLES:
        raise ValueError("More than 360 samples. Shorten the range or lower fps.")
    height = min(step.height, report["height"])
    width = 2 * round(height * report["width"] / report["height"] / 2)
    height -= height % 2
    if width < 4 or height < 4 or width > 1920:
        raise ValueError("Unsupported draft dimensions. Try a lower height.")
    frames = [start + index * length // count for index in range(count)]
    return dict(width=width, height=height, frames=frames), source * count / length


class LiveSession:
    """Own one session per server, with serialized commands and automatic expiry."""

    def __init__(self, ws: Workspace):
        self.ws = ws
        self.lock = threading.RLock()
        self.worker: Optional[BlenderWorker] = None
        self.timer: Optional[threading.Timer] = None
        self.session_id: Optional[str] = None

    def _arm(self):
        if self.timer:
            self.timer.cancel()
        self.timer = threading.Timer(IDLE_SECONDS, self._expire)
        self.timer.daemon = True
        self.timer.start()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self.close()

    def close(self, session_id=None):
        with self.lock:
            if session_id is not None:
                self._require(session_id)
            if self.timer:
                self.timer.cancel()
                self.timer = None
            worker, self.worker = self.worker, None
            self.session_id = None
            if worker:
                worker.close()
            return {"status": "closed"}

    def _require(self, session_id):
        if not self.worker or self.session_id != session_id:
            raise ValueError("Unknown or expired Blender session")

    def _check(self):
        if self.require_trust and not graphics_trust.allowed(self.ws.root):
            raise PermissionError("Graphics trust is off. Reopen the Blender session with approval.")
        if not self.approved or scene_fingerprint(self.ws, self.request) != self.approved:
            raise PermissionError("Scene changed. Open a new session with fresh approval.")

    def open(self, request: dict, approved: str, check=None, *, require_trust: bool = False) -> dict:
        """Open the reviewed file and recheck profile consent for sessions that rely on it."""
        with self.lock:
            if self.worker:
                raise ValueError("Close the current Blender session first")
            self.request = dict(request)
            self.approved = approved
            self.require_trust = require_trust
            self._check()
            self.worker = BlenderWorker(blender_path(), Path(request["blend"]))
            try:
                self.report = self.worker.call(dict(action="open", **request), check=check)
                self._check()
                self.session_id = uuid4().hex
                self._arm()
                return dict(status="opened", session_id=self.session_id, inspection=self.report,
                            idle_seconds=IDLE_SECONDS)
            except BaseException:
                self.close()
                raise

    def run(self, session_id: str, step: LiveStep, check=None) -> dict:
        with self.lock:
            self._require(session_id)
            plan = sample_plan(self.report, step) if step.action in ("frame", "draft") else None
            try:
                self._check()
                if step.action == "inspect":
                    assert self.worker is not None
                    self.report = self.worker.call(step.model_dump(exclude_unset=True), check=check)
                    result = dict(status="inspected", inspection=self.report)
                else:
                    result = self._publish(step, plan, check)
                self._arm()
                return dict(result, session_id=session_id)
            except BaseException:
                self.close()
                raise

    def _publish(self, step, plan, check):
        run = self.ws.create_run("live-" + uuid4().hex)
        with StagingDirectory(dir=run) as tmp:
            folder = Path(tmp)
            if step.action == "edit":
                draft = folder / "draft"
                draft.mkdir()
                saved = draft / "source.blend"
                command = step.model_dump(mode="json", exclude_none=True, include={"action", "changes"})
                self.report = self.worker.call(dict(command, save=str(saved)), check=check)
                self._check()
                if self.ws.contained(saved) != saved or not saved.is_file() or not saved.stat().st_size:
                    raise RuntimeError("Missing or redirected live scene")
                shutil.copyfile(SCENE_RUNTIME, draft / "scene.py")
                target = draft.rename(run / "draft")
                original = Path(self.request["blend"]).relative_to(self.ws.root).as_posix()
                return dict(status="edited", **draft_result(self.ws, target, original, self.report))
            grid, rate = plan
            command = dict(grid, action=step.action, folder=str(folder))
            self.worker.call(command, timeout=600, check=check)
            count = len(grid["frames"])
            review = verify_samples(folder, **grid)
            sample = folder / "000000.png"
            result = dict(grid, status=step.action, review=review)
            if step.action == "draft":
                sample = encode_draft(folder, count, rate)
                result.update(fps_num=rate.numerator, fps_den=rate.denominator,
                              duration_seconds=float(count / rate), audio=False)
            if check:
                check()
            self._check()
            path = sample.rename(run / sample.name)
            return dict(result, media=path.relative_to(self.ws.root).as_posix())
