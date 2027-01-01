"""Check Python effects, keep the user's approval and run approved ones in a separate interpreter."""

import argparse
import ast
import atexit
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any, Optional, TypeVar, cast

import numpy as np
from pydantic import ValidationError

from clipflow.core import processes
from clipflow.core.contracts.effects.custom_vfx import RenderFrame, VFXContext, VFXParams
from clipflow.core.files import direct, write_json_atomic
from clipflow.core.project_folder import settings_file
from clipflow.picture.effects.custom_library import CustomVFXLibrary

_P = TypeVar("_P", bound=VFXParams)


def _check_frame(image: Any, ctx: VFXContext, label: str) -> None:
    """Check normalized premultiplied RGBA against the effect canvas."""
    if not isinstance(image, np.ndarray) or image.dtype != np.float32:
        raise ValueError(f"{label} must be a float32 array.")
    if image.shape != (ctx.height, ctx.width, 4):
        raise ValueError(f"{label} must match the context height, width and four channels.")
    if not np.isfinite(image).all():
        raise ValueError(f"{label} contains non-finite values.")
    alpha = image[..., 3:]
    if alpha.min() < 0 or alpha.max() > 1:
        raise ValueError(f"{label} alpha must be in [0, 1].")
    color = image[..., :3]
    if color.min() < -1e-6 or np.any(color > alpha + 1e-6):
        raise ValueError(f"{label} must use normalized premultiplied RGB.")


def _render_checked(
    render: RenderFrame[_P], frame: np.ndarray, context: VFXContext, params: _P
) -> np.ndarray:
    """Apply one trusted callable to an isolated normalized RGBA input."""
    _check_frame(frame, context, "Input")
    controls = type(params).model_validate_json(params.model_dump_json())
    ctx = context.model_copy()
    source = frame.copy()
    source.flags.writeable = False
    result = render(source, ctx, controls)
    if not np.array_equal(source, frame) or controls != params or ctx != context:
        raise ValueError("Effect mutated its inputs.")
    _check_frame(result, context, "Output")
    return result.copy()


def check_custom_vfx(
    render: RenderFrame[_P], frame: np.ndarray, context: VFXContext, params: _P
) -> np.ndarray:
    """Probe a trusted effect at the requested frame and both ends of its window.

    Returns:
        A detached first result after checking replay and JSON settings.

    Raises:
        ValueError: If a sampled render breaks the single-frame contract.
    """
    if not isinstance(context, VFXContext) or not isinstance(params, VFXParams):
        raise TypeError("Expected VFXContext and VFXParams.")
    _check_frame(frame, context, "Input")
    payload = params.model_dump_json()
    if type(params).model_validate_json(payload) != params:
        raise ValueError("Effect settings did not survive a JSON round trip.")

    def sample(index: int) -> np.ndarray:
        ctx = VFXContext(**{**context.model_dump(), "frame": index})
        return _render_checked(render, frame, ctx, params)

    index = context.frame
    first = sample(index)
    for other in dict.fromkeys((context.frame_count - 1, 0)):
        if other != index:
            sample(other)
    if not np.array_equal(first, sample(index)):
        raise ValueError("Effect changed when revisiting the same frame.")
    return first


# The parent process: approval and warm workers.

def _source(root: Path, key: str) -> bytes:
    """Read the verified source of one revision."""
    code = CustomVFXLibrary(root).effect_source(key)
    if len(code) > 1024 * 1024:
        raise ValueError("Python effect exceeds 1 MiB.")
    return code


def _record(root: Path, key: str) -> Path:
    """Return the file outside the workspace that holds the user's approval."""
    if not re.fullmatch(r"python:[0-9a-f]{64}", key):
        raise ValueError("Expected python:<revision>.")
    profile = direct(settings_file().parent, "profile")
    workspace = os.path.normcase(str(root.resolve()))
    folder = profile / "python-vfx" / sha256(workspace.encode()).hexdigest()
    record = direct(folder / (key[7:] + ".json"))
    if record.is_relative_to(root.resolve()) or record == settings_file().resolve():
        raise ValueError("Keep Python VFX grants outside the workspace and settings file.")
    return record


def _grant(root: Path, key: str, code: bytes) -> dict[str, str]:
    return dict(workspace=os.path.normcase(str(root.resolve())), id=key, sha256=sha256(code).hexdigest())


def allowed(root: Path, key: str, code: bytes) -> bool:
    """Whether the user approved exactly this source in this workspace."""
    try:
        record = _record(root, key)
        return json.loads(record.read_bytes()) == _grant(root, key, code)
    except (ValueError, OSError, RuntimeError):
        return False


def manage(args: argparse.Namespace) -> int:
    """Run `clipflow vfx-trust`, which approves a revision only in an interactive terminal.

    Returns:
        The exit status.
    """
    try:
        root = Path(args.workspace).resolve(strict=True)
        key = args.id
        record = _record(root, key)
        if args.action == "revoke":
            record.unlink(missing_ok=True)
            print("Revoked.")
            return 0
        code = _source(root, key)
        if args.action == "allow":
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                raise ValueError("Approve Python VFX in an interactive terminal.")
            print(f"Workspace {root!r}\n{key}\nSource SHA-256 {sha256(code).hexdigest()}")
            print("Trusted Python can access your files and network. The worker is not a security sandbox.")
            print("Review the source before granting this workspace permission to execute it.")
            if input("Type ALLOW to continue: ") != "ALLOW":
                return 1
            write_json_atomic(record, _grant(root, key, code))
        print("Allowed" if allowed(root, key, code) else "Off")
        return 0
    except (EOFError, ValueError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


_lock = threading.Lock()
_workers: OrderedDict[tuple[str, str, bytes], "_Worker"] = OrderedDict()


class _Worker:
    """Own one interpreter that has loaded one effect."""

    def __init__(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="clipflow-vfx-", ignore_cleanup_errors=True)
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
        env.update(TEMP=self.temp.name, TMP=self.temp.name, OPENBLAS_NUM_THREADS="1")
        self.process: subprocess.Popen[bytes] = processes.popen(
            [sys.executable, "-I", "-B", "-m", "clipflow.picture.effects.custom_runtime"],
            cwd=Path(self.temp.name).parent, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

    def close(self) -> None:
        """Stop the interpreter and remove its folder."""
        self.process.kill()
        self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe is not None:
                pipe.close()
        self.temp.cleanup()

    def exchange(self, header: bytes, image: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Send one request and wait up to 15 seconds for the picture, or only for the check without one."""
        process = self.process
        assert process.stdin is not None and process.stdout is not None
        timer = threading.Timer(15, process.kill)
        timer.start()
        try:
            process.stdin.write(header + b"\n")
            if image is not None:
                process.stdin.write(image.tobytes())
            process.stdin.flush()
            status = process.stdout.readline(1024)
            if status != b"ok\n":
                raise ValueError("Python VFX failed: " + (status.decode("ascii", "replace").strip()
                                                          or "worker stopped or timed out"))
            if image is None:
                return None
            data = process.stdout.read(image.nbytes)
            if len(data) != image.nbytes:
                raise ValueError("Incomplete Python VFX frame.")
            return np.frombuffer(data, np.float32).reshape(image.shape).copy()
        finally:
            timer.cancel()


@atexit.register
def _shutdown() -> None:
    with _lock:
        while _workers:
            _workers.popitem()[1].close()


def _request(root: Path, effect_id: str, code: bytes, params: dict, context: Optional[VFXContext] = None,
             image: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Run one request in the effect's worker, keeping the four latest workers warm.

    Without `context` and `image` only the controls are checked.
    """
    with _lock:
        key = str(root), effect_id, sha256(code).digest()
        if not allowed(root, effect_id, code):
            if key in _workers:
                _workers.pop(key).close()
            raise ValueError(f"Run clipflow vfx-trust allow {effect_id} after review.")
        payload = dict(params=params, context=context and context.model_dump())
        header = json.dumps(payload, allow_nan=False).encode()
        if len(header) > 65536:
            raise ValueError("Python VFX controls exceed 64 KiB.")
        worker = _workers.pop(key, None)
        if worker is None:
            if len(_workers) >= 4:
                _workers.popitem(last=False)[1].close()
            worker = _Worker()
            header = base64.b64encode(code) + b"\n" + header
        try:
            result = worker.exchange(header, image)
            if context is not None:
                _check_frame(result, context, "Worker output")
        except BaseException:
            worker.close()
            raise
        _workers[key] = worker
        return result


def bind_effect(root: Path, effect_id: str, params: dict, fps: float) -> Callable[[np.ndarray, int, int], np.ndarray]:
    """Pin the verified source, check the controls in the worker and return a frame renderer.

    Returns:
        A function of a premultiplied float32 RGBA picture, a local frame and the effect's length in frames.
        Every call checks the user's approval again.
    """
    code = _source(root, effect_id)
    _request(root, effect_id, code, params)

    def render(image: np.ndarray, frame: int, frame_count: int) -> np.ndarray:
        context = VFXContext(width=image.shape[1], height=image.shape[0], fps=fps, frame=frame, frame_count=frame_count)
        return cast(np.ndarray, _request(root, effect_id, code, params, context, image))

    return render


# Inside the worker process.

def _limit_memory() -> None:
    """Cap private allocations on Windows and address space on Linux."""
    limit = 2 * 1024**3
    if sys.platform == "linux":
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        size = min(limit, hard) if hard != resource.RLIM_INFINITY else limit
        resource.setrlimit(resource.RLIMIT_AS, (size, size))
    elif sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Basic(c.Structure):
            _fields_ = [
                ("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", w.DWORD),
                ("min_ws", c.c_size_t), ("max_ws", c.c_size_t), ("processes", w.DWORD),
                ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD),
            ]

        class Extended(c.Structure):
            _fields_ = [
                ("basic", Basic), ("io", c.c_uint64 * 6), ("process_memory", c.c_size_t),
                ("job_memory", c.c_size_t), ("peak_process", c.c_size_t), ("peak_job", c.c_size_t),
            ]

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = w.HANDLE
        kernel.GetCurrentProcess.restype = w.HANDLE
        kernel.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
        kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        # Keep the unnamed job handle open for the worker lifetime.
        job = kernel.CreateJobObjectW(None, None)
        limits = Extended(basic=Basic(flags=0x108, processes=1), process_memory=limit)
        if not (job and kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
                and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
            raise c.WinError(c.get_last_error())


def _serve() -> None:
    """Load one effect inside the worker and answer requests until the input closes."""
    import cv2

    cv2.setNumThreads(1)
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr

    def restrict(event: str, args: tuple) -> None:
        if event == "open" or event.startswith(
            ("os.", "subprocess.", "socket.", "ctypes.", "winreg.", "shutil.")
        ):
            raise PermissionError("Restricted worker operation.")

    try:
        _limit_memory()
        tree = ast.parse(base64.b64decode(source.readline(), validate=False))
        modules = {"cv2", "numpy", "math", "typing", "pydantic", VFXParams.__module__}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in {"__import__", "exec", "eval", "compile", "breakpoint"}:
                raise PermissionError("Dynamic execution is unavailable.")
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise PermissionError("Private attributes are unavailable.")
            # Resolve the public type names without granting access to the rest of the package.
            if isinstance(node, ast.ImportFrom) and node.module == "clipflow":
                if all(item.name in {"VFXParams", "VFXContext"} for item in node.names):
                    node.module = VFXParams.__module__
            if isinstance(node, ast.ImportFrom) and (node.level or node.module not in modules):
                raise PermissionError("Unsupported import.")
            if isinstance(node, ast.Import) and any(alias.name not in modules for alias in node.names):
                raise PermissionError("Unsupported import.")
        sys.addaudithook(restrict)
        namespace: dict[str, Any] = {"__name__": "saved_effect"}
        exec(compile(tree, "effect.py", "exec"), namespace)
        model = namespace.get("Params", VFXParams)
        if not issubclass(model, VFXParams) or not callable(namespace.get("render")):
            raise TypeError("Expected Params and render.")
        while line := source.readline():
            request = json.loads(line)
            params = model.model_validate_json(json.dumps(request["params"]))
            result = None
            if request["context"]:
                ctx = VFXContext.model_validate(request["context"])
                data = source.read(ctx.height * ctx.width * 16)
                image = np.frombuffer(data, np.float32).reshape(ctx.height, ctx.width, 4)
                result = _render_checked(namespace["render"], image, ctx, params)
            sink.write(b"ok\n")
            if result is not None:
                sink.write(result.tobytes())
            sink.flush()
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_url=False)[0]
        sink.write(ascii((error["loc"], error["msg"]))[:900].encode() + b"\n")
    except Exception as exc:
        sink.write(type(exc).__name__.encode() + b"\n")


if __name__ == "__main__":
    _serve()
