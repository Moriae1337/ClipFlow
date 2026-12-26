"""Bind verified Python effects and exchange bounded frames with a separate interpreter."""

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
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from clipflow.core.contracts.effects.custom_vfx import VFXContext
from clipflow.core.contracts.effects.effect_stack import PythonEffect
from clipflow.core.files import direct, write_json_atomic
from clipflow.core.project_folder import settings_file
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.python.python_effect import validate_vfx_frame
from clipflow.picture.effects.python.python_library import CustomVFXLibrary


def _source(ws, key):
    from clipflow.picture.effects.python.python_trials import packages

    card = packages(ws)[0].get(key)
    if card is None:
        raise ValueError("Unknown Python VFX revision.")
    code = CustomVFXLibrary(ws.root).verified_source(card.slug, card.revision, personal=card.scope == "personal")
    if len(code) > 1024 * 1024:
        raise ValueError("Python effect exceeds 1 MiB.")
    return code


def _record(root, key):
    if not re.fullmatch(r"python:[0-9a-f]{64}", key):
        raise ValueError("Expected python:<revision>.")
    profile = direct(settings_file().parent, "profile")
    workspace = os.path.normcase(str(root.resolve()))
    folder = profile / "python-vfx" / sha256(workspace.encode()).hexdigest()
    record = direct(folder / (key[7:] + ".json"))
    if record.is_relative_to(root.resolve()) or record == settings_file().resolve():
        raise ValueError("Keep Python VFX grants outside the workspace and settings file.")
    return record


def _grant(root, key, code):
    return dict(workspace=os.path.normcase(str(root.resolve())), id=key, sha256=sha256(code).hexdigest())


def allowed(root, key, code):
    """Recheck workspace consent even when an interpreter is warm."""
    try:
        record = _record(root, key)
        return json.loads(record.read_bytes()) == _grant(root, key, code)
    except (ValueError, OSError, RuntimeError):
        return False


def manage(args):
    """Allow only interactive approval of a specific revision in this workspace."""
    try:
        root = Path(args.workspace).resolve(strict=True)
        key = args.id
        record = _record(root, key)
        if args.action == "revoke":
            record.unlink(missing_ok=True)
            print("Revoked.")
            return 0
        code = _source(Workspace(root), key)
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


def _references(value):
    if isinstance(value, PythonEffect):
        yield value
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from _references(getattr(value, name))
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _references(item)
    elif isinstance(value, dict):
        yield from _references(tuple(value.values()))


def prepare_python(ws, value, fps):
    """Pin verified bytes before cache lookup and validate controls in the worker."""
    sources = {}
    checked = set()
    for ref in _references(value):
        ref._render = None
        if ref.id not in sources:
            sources[ref.id] = _source(ws, ref.id)
        code = sources[ref.id]
        binding = str(ws.root), float(fps), code
        key = ref.id, ref.model_dump_json()
        if key not in checked:
            _request(ref, binding)
            checked.add(key)
        ref._render = partial(process_frame, binding)


_lock = threading.Lock()
_workers = OrderedDict()


class _Worker:
    def __init__(self):
        self.folder = Path(tempfile.mkdtemp(prefix="clipflow-vfx-"))
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
        env.update(TEMP=str(self.folder), TMP=str(self.folder), OPENBLAS_NUM_THREADS="1")
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-m", "clipflow.picture.effects.python.runtime"],
            cwd=self.folder.parent, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

    def close(self):
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        try:
            self.folder.rmdir()
        except OSError:
            # A locked temporary directory must not mask rejection or revocation.
            pass

    def exchange(self, header, image):
        process = self.process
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
            if image is not None:
                data = process.stdout.read(image.nbytes)
                if len(data) != image.nbytes:
                    raise ValueError("Incomplete Python VFX frame.")
                return np.frombuffer(data, np.float32).reshape(image.shape).copy()
        finally:
            timer.cancel()


@atexit.register
def _shutdown():
    with _lock:
        while _workers:
            _workers.popitem()[1].close()


def _request(ref, binding, context=None, image=None):
    root, _, code = binding
    with _lock:
        key = root, ref.id, sha256(code).digest()
        if not allowed(Path(root), ref.id, code):
            if key in _workers:
                _workers.pop(key).close()
            raise ValueError(f"Run clipflow vfx-trust allow {ref.id} after review or use SDK prepare_python_trial.")
        payload = dict(params=ref.params, context=context and context.model_dump())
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
            if image is not None:
                validate_vfx_frame(result, context, "Worker output")
        except BaseException:
            worker.close()
            raise
        _workers[key] = worker
        return result


def process_frame(binding, sample, frame, image):
    """Render on the local effect clock using only preflighted bytes."""
    ref = sample.effect
    context = VFXContext(width=image.shape[1], height=image.shape[0], fps=binding[1],
                         frame=frame, frame_count=sample.frame_count)
    return _request(ref, binding, context, image)


def _limit_memory():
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


def _serve():
    import ast

    import cv2
    from pydantic import ValidationError

    from clipflow.core.contracts.effects.custom_vfx import VFXParams
    from clipflow.picture.effects.python.python_effect import render_custom_frame

    cv2.setNumThreads(1)
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr

    def restrict(event, args):
        if event == "open" or event.startswith(
            ("os.", "subprocess.", "socket.", "ctypes.", "winreg.", "shutil.")
        ):
            raise PermissionError("Restricted worker operation.")

    try:
        _limit_memory()
        tree = ast.parse(base64.b64decode(source.readline(), validate=False))
        modules = {"cv2", "numpy", "math", "typing", "pydantic", "clipflow.contracts.custom_vfx",
                   "clipflow.core.contracts.effects.custom_vfx"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in {"__import__", "exec", "eval", "compile", "breakpoint"}:
                raise PermissionError("Dynamic execution is unavailable.")
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise PermissionError("Private attributes are unavailable.")
            if isinstance(node, ast.ImportFrom) and (node.level or node.module not in modules):
                raise PermissionError("Unsupported import.")
            if isinstance(node, ast.Import) and any(alias.name not in modules for alias in node.names):
                raise PermissionError("Unsupported import.")
        sys.modules["clipflow.contracts.custom_vfx"] = sys.modules[VFXParams.__module__]
        sys.addaudithook(restrict)
        namespace = {"__name__": "saved_effect"}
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
                result = render_custom_frame(namespace["render"], image, ctx, params)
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
