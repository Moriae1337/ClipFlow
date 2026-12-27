"""Call the OpenCL library that graphics drivers already install, without another package."""

import ctypes
import ctypes.util
import os
import sys
from ctypes import byref, c_char_p, c_int, c_size_t, c_uint, c_uint64, c_void_p
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock, RLock
from typing import Any, Optional

import numpy as np

GPU = 4
_NAMES = {"name": 0x102B, "vendor": 0x102C, "driver": 0x102D}
_NUMBERS = {"units": 0x1002, "clock": 0x100C, "memory": 0x101F, "shared": 0x1035}


class OpenCLError(RuntimeError):
    """A driver refused a call. The renderer then continues on the processor."""


@lru_cache(maxsize=1)
def _library():
    if sys.platform == "win32":
        names = ["OpenCL.dll"]
    elif sys.platform == "darwin":
        names = ["/System/Library/Frameworks/OpenCL.framework/OpenCL"]
    else:
        names = [ctypes.util.find_library("OpenCL") or "libOpenCL.so.1"]
    for name in names:
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        for function in ("clCreateContext", "clCreateCommandQueue", "clCreateBuffer", "clCreateProgramWithSource", "clCreateKernel"):
            getattr(library, function).restype = c_void_p
        return library
    return None


def _check(code: int, what: str) -> None:
    if code:
        raise OpenCLError(f"{what} failed with OpenCL error {code}.")


@dataclass(frozen=True)
class Device:
    """An OpenCL graphics device with the properties used to choose between devices."""

    handle: int
    name: str
    vendor: str
    driver: str
    units: int
    clock: int
    memory: int
    shared: int


def _describe(library, handle) -> Device:
    values: dict[str, Any] = {}
    for key, code in _NAMES.items():
        text = ctypes.create_string_buffer(256)
        library.clGetDeviceInfo(c_void_p(handle), c_uint(code), c_size_t(256), text, None)
        values[key] = text.value.decode(errors="replace").strip()
    for key, code in _NUMBERS.items():
        value = c_uint64(0)
        library.clGetDeviceInfo(c_void_p(handle), c_uint(code), c_size_t(8), byref(value), None)
        values[key] = int(value.value)
    return Device(handle, **values)


@lru_cache(maxsize=1)
def devices() -> tuple[Device, ...]:
    """List graphics cards, with separate cards before ones that share memory with the processor."""
    library = _library()
    if library is None:
        return ()
    count = c_uint(0)
    if library.clGetPlatformIDs(0, None, byref(count)) or not count.value:
        return ()
    platforms = (c_void_p * count.value)()
    library.clGetPlatformIDs(count, platforms, None)
    found = []
    for platform in platforms:
        count = c_uint(0)
        if library.clGetDeviceIDs(c_void_p(platform), c_uint64(GPU), 0, None, byref(count)) or not count.value:
            continue
        handles = (c_void_p * count.value)()
        library.clGetDeviceIDs(c_void_p(platform), c_uint64(GPU), count, handles, None)
        found += [_describe(library, handle) for handle in handles]
    return tuple(sorted(found, key=lambda d: (bool(d.shared), -d.memory)))


class Buffer:
    """Device memory that returns to its queue's pool when the last user lets go."""

    def __init__(self, queue: "Queue", handle: int, size: int) -> None:
        self.queue, self.handle, self.size = queue, handle, size

    def __del__(self) -> None:
        self.queue._recycle(self.handle, self.size)


class Pending:
    """A picture on its way back from the device."""

    def __init__(self, queue: "Queue", event: c_void_p, array: np.ndarray, keep) -> None:
        self.queue, self.array, self.keep = queue, array, keep
        self.event: Optional[c_void_p] = event  # None once the picture arrived.

    def wait(self) -> np.ndarray:
        if self.event is not None:
            event, self.event = self.event, None
            code = self.queue.library.clWaitForEvents(1, byref(event))
            self.queue.library.clReleaseEvent(event)
            self.keep = None
            _check(code, "Reading a frame")
        return self.array

    def __del__(self) -> None:
        # A stopped render drops frames in flight, whose arrays the driver still reads and writes.
        if self.event is not None:
            self.queue.library.clWaitForEvents(1, byref(self.event))
            self.queue.library.clReleaseEvent(self.event)


class Queue:
    """One ordered command queue. Callers hold `lock` while they add the commands of a frame."""

    def __init__(self, device: Device) -> None:
        self.library, self.device, self.lock = _library(), device, Lock()
        code = c_int(0)
        handle = c_void_p(device.handle)
        self.context = c_void_p(self.library.clCreateContext(None, 1, byref(handle), None, None, byref(code)))
        _check(code.value, "Opening the graphics card")
        self.queue = c_void_p(self.library.clCreateCommandQueue(self.context, handle, c_uint64(0), byref(code)))
        _check(code.value, "Opening the graphics card")
        self._free: dict[int, list[int]] = {}
        self._pool = RLock()  # Garbage collection may return a buffer while this thread takes another.

    def buffer(self, size: int) -> Buffer:
        with self._pool:
            free = self._free.get(size)
            if free:
                return Buffer(self, free.pop(), size)
        code = c_int(0)
        handle = self.library.clCreateBuffer(self.context, c_uint64(1), c_size_t(size), None, byref(code))
        _check(code.value, "Reserving graphics memory")
        return Buffer(self, handle, size)

    def _recycle(self, handle: int, size: int) -> None:
        # Commands run in order, so a reused buffer is overwritten only after its earlier readers finish.
        with self._pool:
            free = self._free.setdefault(size, [])
            if len(free) < 6:
                free.append(handle)
                return
        self.library.clReleaseMemObject(c_void_p(handle))

    def write(self, array: np.ndarray) -> Buffer:
        """Start an upload. Keep `array` alive and unchanged until the frame's result is read."""
        array = np.ascontiguousarray(array)
        result = self.buffer(array.nbytes)
        _check(self.library.clEnqueueWriteBuffer(self.queue, c_void_p(result.handle), 0, c_size_t(0), c_size_t(array.nbytes),
                                                 array.ctypes.data_as(c_void_p), 0, None, None), "Sending a frame")
        return result

    def read(self, source: Buffer, shape: tuple[int, ...], dtype, keep) -> Pending:
        """Start a download and return immediately. `keep` holds the uploaded arrays until it ends."""
        array, event = np.empty(shape, dtype), c_void_p()
        _check(self.library.clEnqueueReadBuffer(self.queue, c_void_p(source.handle), 0, c_size_t(0), c_size_t(array.nbytes),
                                                array.ctypes.data_as(c_void_p), 0, None, byref(event)), "Reading a frame")
        self.library.clFlush(self.queue)
        return Pending(self, event, array, (keep, source))

    def build(self, source: str, name: str = "run") -> c_void_p:
        text, code = source.encode(), c_int(0)
        program = c_void_p(self.library.clCreateProgramWithSource(
            self.context, 1, byref(c_char_p(text)), byref(c_size_t(len(text))), byref(code)))
        _check(code.value, "Loading an effect")
        handle = c_void_p(self.device.handle)
        if self.library.clBuildProgram(program, 1, byref(handle), b"-cl-mad-enable -cl-std=CL1.2", None, None):
            log = ctypes.create_string_buffer(8192)
            self.library.clGetProgramBuildInfo(program, handle, c_uint(0x1183), c_size_t(8192), log, None)
            raise OpenCLError(f"Compiling an effect failed: {log.value.decode(errors='replace')[:800]}")
        kernel = c_void_p(self.library.clCreateKernel(program, name.encode(), byref(code)))
        _check(code.value, "Loading an effect")
        return kernel

    def run(self, kernel: c_void_p, arguments, size: tuple[int, int], local_size: tuple[int, int] | None = None) -> None:
        for index, value in enumerate(arguments):
            if isinstance(value, Buffer):
                value = c_void_p(value.handle)
            elif isinstance(value, int):
                value = c_int(value)
            _check(self.library.clSetKernelArg(kernel, index, c_size_t(ctypes.sizeof(value)), byref(value)), "Starting an effect")
        area = (c_size_t * 2)(*size)
        local = (c_size_t * 2)(*local_size) if local_size else None
        _check(self.library.clEnqueueNDRangeKernel(self.queue, kernel, 2, None, area, local, 0, None, None), "Starting an effect")


def choose(preference: Optional[str] = None) -> Optional[Device]:
    """Pick a card from `gpu`, `gpu:1` or part of its name. `None` takes the first one."""
    found = devices()
    if not found:
        return None
    wanted = (preference or os.environ.get("CLIPFLOW_EFFECTS_GPU", "")).strip().lower()
    if wanted.isdecimal():
        return found[int(wanted)] if int(wanted) < len(found) else None
    return next((d for d in found if wanted in d.name.lower()), None)
