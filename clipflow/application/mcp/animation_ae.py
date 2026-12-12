"""Build a new After Effects project in a disposable Windows process."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from threading import Lock
from uuid import uuid4

from clipflow.animation.after_effects import jsx
from clipflow.animation.edit import revision
from clipflow.animation.interchange import check_samples, preflight
from clipflow.application.mcp.animation import load_animation, snapshot
from clipflow.application.mcp.workspace import Workspace

_BUILD = Lock()


def _host_environment() -> dict[str, str]:
    """Restore the shared Adobe plug-in location omitted by minimal stdio clients."""
    env = os.environ.copy()
    common = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Common Files"
    env.setdefault("COMMONPROGRAMFILES", str(common))
    return env


def installed_host() -> Path:
    """Find the Windows console executable in a standard installation directory."""
    if os.name != "nt":
        raise ValueError("Automatic AEP builds require Windows. Export JSX for manual import.")
    adobe = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Adobe"
    hosts = sorted(adobe.glob("Adobe After Effects 20[0-9][0-9]/Support Files/AfterFX.com"))
    if not hosts:
        raise ValueError("AfterFX.com not found in Program Files. Export JSX for manual import.")
    return hosts[-1]


def build_script(compiled: str, destination: Path) -> str:
    """Wrap engine-generated code in a blank-project guard and completion receipt."""
    preamble = """(function () {
if (app.project && (app.project.file || app.project.numItems)) { return; }
app.beginSuppressDialogs();
try {
"""
    finish = """
var target = new File(%s);
if (target.exists) throw Error("Project already exists");
app.project.save(target);
} catch(err) {
    var log = new File(%s);
    if (log.open("w")) { log.writeln(err.toString() + " at line " + err.line); log.close(); }
} finally { app.endSuppressDialogs(false); }
})();
""" % (json.dumps(destination.as_posix()), json.dumps(destination.with_suffix(".error.txt").as_posix()))
    return preamble + compiled + finish


def build_project(workspace: Workspace, path: str, allow_approximation: bool) -> dict:
    """Compile validated data in memory. Never run a caller-supplied script."""
    plan = load_animation(workspace, path)
    check_samples(plan)
    report = preflight(plan, "after_effects")
    result = {"report": report, "revision": revision(plan)}
    if not report["supported"]:
        return {**result, "status": "unsupported"}
    if not allow_approximation and any(r["mode"] == "approximate" for r in report["effects"]):
        return {**result, "status": "approximation_required"}
    host = installed_host()
    media = workspace.video(plan.video, allow_generated=True)
    code = jsx(plan, media)
    if not _BUILD.acquire(blocking=False):
        raise ValueError("An After Effects build is already running.")
    try:
        directory = workspace.create_run("animation_ae_" + uuid4().hex)
        script = directory / "build.jsx"
        project = directory / "animation.aep"
        script.write_text(build_script(code, project), encoding="utf-8")
        result.update(snapshot(directory, plan))
        with (directory / "host.log").open("xb") as log:
            proc = subprocess.run([str(host), "-m", "-noui", "-r", str(script)], cwd=host.parent,
                                  env=_host_environment(), stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=300,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        error = project.with_suffix(".error.txt")
        if error.exists() or proc.returncode or not project.is_file() or project.stat().st_size == 0:
            detail = (error.read_text(errors="replace")[:600] if error.exists() else
                      f"Host exited with code {proc.returncode} without a verified result. Check host.log.")
            return {**result, "status": "host_error", "detail": detail}
        return {**result, "status": "written", "project": str(project), "host": str(host)}
    finally:
        _BUILD.release()
