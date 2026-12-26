"""Inspect project clocks and render only affected independent shot ranges."""

import hashlib
import json
from pathlib import Path, PureWindowsPath
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from clipflow.core import processes
from clipflow.core.contracts.project import Adjustment
from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.workspace import Workspace
from clipflow.editing.project.project_render import load_project_plan, render_project
from clipflow.editing.project.project_revision import revise_clips
from clipflow.picture.rendering.frame_timeline import timeline_video_parts
from clipflow.sound.mix_revision import read_audio_version


class Prepare(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    music: str
    wait_seconds: float = Field(default=0, ge=0, le=120)
    overview: Optional[list[float]] = Field(default=None, min_length=2, max_length=2,
                                             description="Return available shots in [start, end] source seconds.")

    @model_validator(mode="after")
    def check_range(self):
        if self.overview and not 0 <= self.overview[0] < self.overview[1]:
            raise ValueError("Choose an increasing nonnegative overview interval")
        return self


def prepare(jobs, video, request: Prepare):
    """Overlap one background source job with song analysis, reusing existing jobs."""
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from functools import partial

    jobs.workspace.video(video)
    jobs.workspace.audio(request.music)
    with ThreadPoolExecutor(max_workers=1) as worker:
        options = {"until_shots": True} if request.overview else {}
        source_job = partial(jobs.prepare_source, video, wait_seconds=request.wait_seconds, **options)
        pending = worker.submit(copy_context().run, source_job)
        music = jobs.look_song(request.music)
        source = pending.result()
        report = dict(source=source, music=music)
        if request.overview and source["state"] == "preparing" and "shots" not in source:
            # Music analysis can outlast the original wait. Read progress without another model turn.
            source = report["source"] = jobs.prepare_source(video)
        if request.overview and "shots" in source and source["state"] in ("preparing", "done"):
            report["overview"] = jobs.look_source(video, *request.overview, include_frames=False)
        if source["state"] == "preparing":
            report["next"] = (
                "Study the song and overview now. For speech use inspect_scene.lines with wait_seconds=90."
                if "overview" in report else "Study the song now. Then read the shot table with wait_seconds=90."
            )
        return report


class Timeline(BaseModel, extra="forbid", allow_inf_nan=False, strict=True):
    plan: str
    beats: list[float] = Field(default_factory=list, max_length=4096, description="Original song seconds")
    music_analysis: Optional[str] = Field(default=None, description="Verified music.json from inspect_music")
    start: int = Field(default=0, ge=0)
    end: Optional[int] = Field(default=None, gt=0)
    offset: int = Field(default=0, ge=0)


class Changes(BaseModel, extra="forbid", strict=True, allow_inf_nan=False):
    plan: str
    clip_updates: Optional[list[dict]] = Field(default=None, min_length=1, max_length=32)
    adjustments: Optional[list[Adjustment]] = Field(default=None, description="Replace all grade intervals")
    handles: int = Field(default=0, ge=0, le=240, description="Extra frames on either side")
    compare: bool = False
    render: bool = False
    beats: list[float] = Field(default_factory=list, max_length=4096, description="Song seconds for the player")


class Sync(BaseModel, extra="forbid", allow_inf_nan=False, strict=True):
    video: str
    start: Optional[float] = Field(default=None, ge=0)
    end: Optional[float] = None
    ranges: Optional[list[list[float]]] = Field(default=None, min_length=1, max_length=3)
    frames: int = Field(default=8, ge=1, le=16)
    native: bool = False
    run: Optional[str] = Field(default=None, pattern="^[0-9a-f]{32}$")

    @model_validator(mode="after")
    def check_duration(self):
        if self.ranges is not None:
            if self.start is not None or self.end is not None or self.native:
                raise ValueError("Use ranges without start, end or native playback")
            if any(len(r) != 2 or r[0] < 0 or not 0 < r[1] - r[0] <= 5 for r in self.ranges):
                raise ValueError("Choose [start, end] pairs of up to five seconds")
        elif self.start is None or self.end is None or not 0 < self.end - self.start <= 5:
            raise ValueError("Choose up to five seconds on the file clock")
        return self


def native_excerpt(ws, request: Sync):
    """Provide an H.264/AAC excerpt for clients that decode embedded video resources."""
    from tempfile import TemporaryDirectory

    import av

    assert request.start is not None and request.end is not None  # `native` excludes ranges.
    source = ws.video(request.video, allow_generated=True)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "window.mp4"
        args = [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-ss", str(request.start), "-i", str(source),
            "-t", str(request.end - request.start), "-map", "0:V:0", "-map", "0:a:0",
            "-vf", "scale=640:-2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast",
            "-maxrate", "2000k", "-bufsize", "2000k", "-c:a", "aac", "-ac", "2", "-b:a", "160k",
            "-map_metadata", "-1", "-movflags", "+faststart", str(path),
        ]
        result = processes.run(args, capture_output=True, timeout=60)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace")[:500])
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError("Choose a shorter video window")
        with av.open(str(path)) as media:
            if not media.streams.video or not media.streams.audio:
                raise ValueError("Expected both video and sound in the selected range")
        return path.read_bytes()


def _spans(plan):
    parts, total = timeline_video_parts(plan.edit, plan.fps)
    spans, cursor = [], 0
    for part in parts:
        end = cursor + part.frame_count
        spans.append((cursor, end, part.input_index))
        cursor = end
    return spans, total


def _checked_audio(ws, plan):
    """Return the plan's own mix, or the locked one after checking they agree."""
    if not plan.audio_lock:
        return plan.audio
    _, checked = read_audio_version(ws, plan.audio_lock.path, plan.audio_lock.version)
    if plan.audio is not None and checked != plan.audio:
        raise ValueError("Project audio differs from the checked plan.")
    return checked


def _heard_beats(event, beats):
    """Keep the song beats inside the part of the song an event plays."""
    if event.reverse or event.anchor != "start" or event.tempo != 1:
        raise ValueError("Use a straight music bed to project source beats")
    return [t for t in beats if event.offset <= t < event.offset + event.duration]


def timeline(ws, request: Timeline, *, _all_events=False):
    """Map cuts, song accents and planned audio anchors onto one frame clock."""
    plan = load_project_plan(ws, request.plan)
    spans, total = _spans(plan)
    start, end = request.start, request.end or total
    if not start < end <= total:
        raise ValueError("Use a nonempty project frame interval")
    fps, edit = plan.fps, plan.edit
    audio = _checked_audio(ws, plan)
    rows = []

    def add(first, kind, stop=None, **values):
        if first < end and (first >= start if stop is None else stop > start):
            row = dict(frame=first, seconds=first / fps, kind=kind, **values)
            if stop is not None:
                row["end_frame"] = stop
            rows.append(row)

    for first, stop, index in spans:
        if index is None:
            add(first, "gap", stop)
        else:
            clip = edit.clips[index]
            add(first, "clip", stop, index=index, source=clip.asset_path,
                source_range=[clip.source_start, clip.source_end], speed=clip.speed,
                mapped=clip.time_map is not None)
    beats = request.beats
    if request.music_analysis:
        from clipflow.editing.cut.free_cut import load_music

        file = ws.contained(ws.root / request.music_analysis)
        if beats or file.suffix.lower() != ".json" or file.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("Choose either song beats or a music analysis JSON up to 32 MiB")
        beats = [b.time for b in load_music(file, ws.audio(edit.music_path)).beats]
    if audio:
        for track, event in [(row, event) for row in audio.tracks for event in row.events]:
            # Peak and energy anchors and tempo processing can shift actual bounds.
            plain = event.rate == 1 and event.tempo == 1 and event.anchor == "start"
            add(round(event.at * fps), track.role, round((event.at + event.duration) * fps) if plain else None,
                track=track.name, muted=track.muted, anchor=event.anchor, at=event.at, source=event.path,
                offset=event.offset)
            if beats and track.role == "music" and not track.muted and (
                ws.contained(ws.root / event.path) == ws.contained(ws.root / edit.music_path)
            ):
                for t in _heard_beats(event, beats):
                    add(round((event.at + (t - event.offset) / event.rate) * fps), "beat", song_time=t)
    else:
        for t in beats:
            add(preview_frame(t, edit.music_start, fps), "beat", song_time=t)
        add(0, "music", total, source=edit.music_path, offset=edit.music_start)
        for line in edit.dialogue_overlays:
            first = line.timeline_start - edit.music_start
            add(round(first * fps), "voice", round((first + line.source_end - line.source_start) * fps),
                source=line.asset_path, offset=line.source_start)
    for layer in plan.layers:
        add(layer.start_frame, "layer", layer.start_frame + layer.duration_frames, id=layer.id, enabled=layer.enabled)
    rows.sort(key=lambda row: row["frame"])
    stop = len(rows) if _all_events else request.offset + 80
    return dict(fps=fps, total=total, song_origin=edit.music_start, events=rows[request.offset:stop],
                next_offset=stop if len(rows) > stop else None, timing="planned anchors, exclusive end frames")


def changed_ranges(ws, request: Changes):
    """Merge neighboring revisions and preserve gaps between independent previews."""
    original = load_project_plan(ws, request.plan)
    if request.clip_updates is None and request.adjustments is None:
        raise ValueError("Supply clip_updates or adjustments")
    revised = revise_clips(ws, original, request.clip_updates) if request.clip_updates else original
    if request.adjustments is not None:
        revised = revised.model_copy(update={"adjustments": request.adjustments})
    if original.edit.transitions or original.animation:
        raise ValueError("Linked transitions or animation require a full picture render")
    spans, total = _spans(original)
    affected = [(a, b) for a, b, i in spans
                if i is not None and original.edit.clips[i] != revised.edit.clips[i]]
    if request.adjustments is not None:
        from itertools import zip_longest

        for old, new in zip_longest(original.adjustments, revised.adjustments):
            if old != new:
                affected.extend((item.start, item.end or total) for item in (old, new) if item is not None)
    ranges: list[list[int]] = []
    for first, stop in sorted(affected):
        left, right = max(0, first - request.handles), min(total, stop + request.handles)
        if ranges and ranges[-1][1] >= left:
            ranges[-1][1] = max(ranges[-1][1], right)
        else:
            ranges.append([left, right])
    if not request.render or not ranges:
        render_project(ws, revised)
    result = dict(ranges=ranges, fps=original.fps, total=total, previews=[],
                  note="Range previews only. Full audio mix retained. Review the assembled delivery separately.")
    if request.render:
        for left, right in ranges:
            report = render_project(ws, revised, True, left, right)
            item = dict(start=left, end=right, output=report["output"], plan=report["plan"],
                        qa=report["qa"], compatibility=report["compatibility"])
            if request.compare:
                before = render_project(ws, original, True, left, right)
                item["baseline"] = before["output"]
                clock = Timeline(plan=report["plan"], start=left, end=right, beats=request.beats)
                item["player"] = _player(ws, before["output"], report["output"], clock)
            result["previews"].append(item)
    return result


def _player(ws, baseline, revision, clock):
    """Keep playback on a single media clock when switching rendered variants."""
    import shutil

    folder = ws.create_run("compare-" + uuid4().hex)
    for label, path in (("A", baseline), ("B", revision)):
        shutil.copyfile(ws.video(path, allow_generated=True), folder / (label + ".mp4"))
    marks = []
    data = timeline(ws, clock, _all_events=True)
    for event in data["events"]:
        if event["kind"] in ("clip", "beat", "voice", "music", "sfx") and not event.get("muted"):
            marks.append([event["kind"], event["frame"], event.get("end_frame", event["frame"] + 1)])
    page = folder / "index.html"
    html = _HTML.replace("__FPS__", str(data["fps"])).replace("__START__", str(clock.start))
    page.write_text(html.replace("__END__", str(clock.end)).replace("__MARKS__", json.dumps(marks)), encoding="utf-8")
    return page.relative_to(ws.root).as_posix()


_HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ClipFlow | Compare</title>
<style>
body{background:#101318;color:#e8edf2;font:16px system-ui;max-width:1100px;margin:4vh auto;padding:0 3vw}
video{width:100%;max-height:70vh;background:black;border-radius:10px}
button,select{font:inherit;background:#232934;color:inherit;border:1px solid #596677;padding:.6em;border-radius:7px}
button[aria-pressed=true]{color:#081718;background:#79eadb}nav{display:flex;gap:.6em;align-items:center;flex-wrap:wrap}
output{font:14px monospace;margin-left:auto}h1{font-size:19px;letter-spacing:.02em}
#lanes{margin:18px 0 0 75px;position:relative;cursor:crosshair}
.lane{height:19px;background:#202633;position:relative;margin:4px 0;border-radius:3px}
.lane label{display:block;position:absolute;right:calc(100% + 12px);font-size:13px;color:#cbd5e1}
.lane span{position:absolute;top:2px;bottom:2px;min-width:2px;border-radius:2px;box-shadow:inset 0 0 0 1px #101318}
#cursor{position:absolute;top:0;bottom:0;width:2px;background:white;pointer-events:none}
</style><h1>ClipFlow &nbsp; / &nbsp; Compare</h1>
<video id="movie" src="A.mp4" controls loop playsinline></video>
<nav><button aria-pressed="true" id="A">A · Original</button>
<button aria-pressed="false" id="B">B · Revision</button>
<button id="prev">−1 frame</button><button id="next">+1 frame</button>
<select aria-label="Playback speed" id="rate"><option>0.25</option><option>0.5</option>
<option selected>1</option><option>1.5</option><option>2</option></select>
<output id="position"></output></nav><section id="lanes" aria-label="Project timeline"></section>
<script>
const v=document.querySelector('video'),fps=__FPS__,origin=__START__,el=id=>document.getElementById(id);
const stop=__END__,marks=__MARKS__,lanes=el('lanes'),span=stop-origin;
const pct=f=>Math.max(0,Math.min(100,(f-origin)*100/span));
for(const [kind,color] of Object.entries({clip:'#79eadb',music:'#8396fd',beat:'#f8c573',voice:'#eb93b7',sfx:'#91ceff'})){
 const visible=marks.filter(m=>m[0]===kind);if(!visible.length)continue;
 const row=document.createElement('div');row.className='lane';lanes.append(row);
 const label=document.createElement('label');label.textContent=kind.toUpperCase();row.append(label);
 for(const [,a,b] of visible){
  const mark=document.createElement('span');mark.title=kind+' · '+a+'–'+b;
  Object.assign(mark.style,{left:pct(a)+'%',width:(pct(b)-pct(a))+'%',background:color});row.append(mark);
 }
}
const cursor=document.createElement('div');cursor.id='cursor';lanes.append(cursor);
lanes.onclick=e=>{const box=lanes.getBoundingClientRect();
 v.currentTime=Math.max(0,Math.min(span-1,Math.floor(span*(e.clientX-box.left)/box.width)))/fps};
for(const id of ['A','B']) el(id).onclick=()=>{
 if(v.readyState<1||el(id).ariaPressed==='true')return;
 const at=v.currentTime,playing=!v.paused;
 for(const key of ['A','B'])el(key).setAttribute('aria-pressed',String(key===id));
 v.onloadedmetadata=()=>{v.currentTime=at;v.playbackRate=+el('rate').value;if(playing)v.play()};
 v.src=id+'.mp4';
};
el('rate').onchange=e=>v.playbackRate=+e.target.value;
for(const [key,n] of [['prev',-1],['next',1]])el(key).onclick=()=>{
 v.pause();v.currentTime=Math.max(0,Math.min(v.duration-1/fps,(Math.floor(v.currentTime*fps+1e-6)+n)/fps));
};
function tick(){cursor.style.left=pct(origin+v.currentTime*fps)+'%';
 el('position').value='Frame '+(origin+Math.floor(v.currentTime*fps+1e-6))+
 '  ·  '+(origin/fps+v.currentTime).toFixed(3)+' s';requestAnimationFrame(tick)}tick();
</script></html>"""


class Delivery(BaseModel, extra="forbid"):
    video: str
    filename: str = Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9 _-]{0,119}\.mp4$")


def deliver(workspace: Workspace, request: Delivery) -> dict:
    """Create a new MP4 in output/final without changing the original review record."""
    import av

    output = workspace.root / "output"
    source = workspace.video(request.video, allow_generated=True)
    if (not source.is_relative_to(output / "mcp") or source.suffix.lower() != ".mp4"
            or workspace.contained(output) != output or PureWindowsPath(request.filename).is_reserved()):
        raise ValueError("Use an MP4 under output/mcp and a non-reserved destination name")
    folder = workspace.contained(output / "final")
    folder.mkdir(exist_ok=True)
    target = folder / request.filename
    digest = hashlib.sha256()
    with source.open("rb") as reader:
        with av.open(reader, format="mp4") as media:
            if not media.streams.video:
                raise ValueError("Expected a video stream")
        reader.seek(0)
        with target.open("xb") as writer:
            try:
                while chunk := reader.read(1024 * 1024):
                    writer.write(chunk)
                    digest.update(chunk)
                writer.flush()
            except BaseException:
                writer.close()
                target.unlink(missing_ok=True)
                raise
    return {"output": target.relative_to(workspace.root).as_posix(), "sha256": digest.hexdigest()}
