"""Run ONNX models on the computer's best graphics card, or on the processor when the card fails."""

from __future__ import annotations

import logging
import os
import sys
from collections import OrderedDict
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from typing import Any, Mapping, Optional

import numpy as np

from clipflow.core.hardware import available_memory

logger = logging.getLogger(__name__)


def _nvidia_hidden() -> bool:
    """Whether `CUDA_VISIBLE_DEVICES` hides every NVIDIA card. DirectML then crashes the process on such a card."""
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1")


@lru_cache(maxsize=1)
def windows_cards() -> list[tuple[int, int, int]]:
    """List hardware graphics cards as DXGI index, dedicated bytes and shared bytes; empty when unavailable.

    Hidden NVIDIA cards are left out.
    """
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        from ctypes import POINTER, Structure, byref, c_size_t, c_uint, c_void_p, c_wchar

        class GUID(Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class LUID(Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class DXGI_ADAPTER_DESC1(Structure):
            _fields_ = [
                ("Description", c_wchar * 128),
                ("VendorId", c_uint),
                ("DeviceId", c_uint),
                ("SubSysId", c_uint),
                ("Revision", c_uint),
                ("DedicatedVideoMemory", c_size_t),
                ("DedicatedSystemMemory", c_size_t),
                ("SharedSystemMemory", c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", c_uint),
            ]

        # IID_IDXGIFactory1: {770aae78-f26f-4dba-a829-253c83d1b387}
        iid_factory1 = GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        dxgi = ctypes.WinDLL("dxgi")
        factory = c_void_p()
        if dxgi.CreateDXGIFactory1(byref(iid_factory1), byref(factory)) != 0 or not factory.value:
            return []

        # COM vtable indices: Release=2, IDXGIFactory1::EnumAdapters1=12, IDXGIAdapter1::GetDesc1=10.
        def vfunc(obj: c_void_p, index: int, restype: Any, *argtypes: Any) -> Any:
            vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
            return ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[index])

        enum_adapters1 = vfunc(factory, 12, ctypes.c_long, c_uint, POINTER(c_void_p))
        release_factory = vfunc(factory, 2, ctypes.c_ulong)
        cards = []
        idx = 0
        try:
            while True:
                adapter = c_void_p()
                if enum_adapters1(factory, idx, byref(adapter)) != 0:
                    break
                try:
                    get_desc1 = vfunc(adapter, 10, ctypes.c_long, POINTER(DXGI_ADAPTER_DESC1))
                    desc = DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter, byref(desc)) == 0:
                        is_software = bool(desc.Flags & 0x2)  # DXGI_ADAPTER_FLAG_SOFTWARE
                        if not is_software and not (desc.VendorId == 0x10DE and _nvidia_hidden()):
                            cards.append((idx, int(desc.DedicatedVideoMemory), int(desc.SharedSystemMemory)))
                finally:
                    vfunc(adapter, 2, ctypes.c_ulong)(adapter)
                idx += 1
        finally:
            release_factory(factory)
        return cards
    except (OSError, AttributeError, ValueError):
        return []


def pick_windows_dml_device() -> int:
    """Return the DXGI index of the card with the most memory of its own, or 0 when none is listed."""
    return max(windows_cards(), key=lambda card: card[1], default=(0, 0, 0))[0]


def memory_budget() -> int:
    """Bytes that one model run may take safely on the device that `auto` selects.

    DirectML does not always fail when a card is overfilled. It can return a corrupted picture or hang the card,
    so large inputs must be divided beforehand.
    """
    import onnxruntime as ort

    provider = select_providers(ort.get_available_providers())[0]
    if isinstance(provider, tuple) and provider[0] == "DmlExecutionProvider":
        for index, dedicated, shared in windows_cards():
            if index == provider[1]["device_id"]:
                # An integrated card has almost no memory of its own and works in the system's.
                return int(dedicated * 0.75) if dedicated > 2**30 else shared // 2
        return 2 * 2**30
    if provider == "CPUExecutionProvider":
        return (available_memory() or 8 * 2**30) // 2
    return 6 * 2**30


def default_cpu_threads() -> int:
    """Return the configured thread count, or 0 to let ONNX Runtime use every physical core."""
    raw = os.environ.get("CLIPFLOW_ORT_THREADS", "").strip()
    return int(raw) if raw.isdigit() else 0


def select_providers(
    available: list[str],
    *,
    platform: Optional[str] = None,
    device: Optional[str] = None,
    dml_device_id: Optional[int] = None,
) -> list[Any]:
    """Choose ordered ONNX Runtime execution providers for the current OS.

    Args:
        available: Provider names reported by ``onnxruntime.get_available_providers()``.
        platform: Override ``sys.platform`` for testing.
        device: ``auto``, ``cpu``, ``gpu`` or a non-negative integer GPU index.
        dml_device_id: Explicit DirectML adapter index on Windows.

    Returns:
        Ordered list accepted by ``onnxruntime.InferenceSession(..., providers=...)``.
    """
    plat = sys.platform if platform is None else platform
    choice = (os.environ.get("CLIPFLOW_ONNX_DEVICE", "auto") if device is None else device).strip().lower()
    if choice == "cpu":
        return ["CPUExecutionProvider"]

    explicit_id = int(choice) if choice.isdigit() else None
    providers: list[Any] = []

    if plat == "win32":
        if "DmlExecutionProvider" in available and (windows_cards() or not _nvidia_hidden()):
            dev_id = (
                explicit_id
                if explicit_id is not None
                else (dml_device_id if dml_device_id is not None else pick_windows_dml_device())
            )
            providers.append(("DmlExecutionProvider", {"device_id": dev_id}))
        if "CUDAExecutionProvider" in available:
            opts = {"device_id": explicit_id} if explicit_id is not None else {}
            providers.append(("CUDAExecutionProvider", opts) if opts else "CUDAExecutionProvider")
    elif plat == "darwin":
        # No ClipFlow model has been checked on CoreML yet, so it runs only on request.
        if "CoreMLExecutionProvider" in available and choice != "auto":
            providers.append("CoreMLExecutionProvider")
    else:
        for ep in ("CUDAExecutionProvider", "ROCMExecutionProvider", "OpenVINOExecutionProvider"):
            if ep in available:
                if ep in ("CUDAExecutionProvider", "ROCMExecutionProvider") and explicit_id is not None:
                    providers.append((ep, {"device_id": explicit_id}))
                else:
                    providers.append(ep)

    if "CPUExecutionProvider" in available or not providers:
        providers.append("CPUExecutionProvider")
    return providers


def prefer_pytorch(weights: Path, *, recurrent: bool = False) -> bool:
    """Whether an installed PyTorch with CUDA should run a model instead, because ONNX Runtime would be slower.

    Args:
        weights: The model's PyTorch weights; without them the answer is no.
        recurrent: The model has recurrent layers, which DirectML runs two to three times slower than CUDA.
    """
    if os.environ.get("CLIPFLOW_ONNX_DEVICE", "auto").strip().lower() != "auto":
        return False
    if not weights.is_file() or find_spec("torch") is None:
        return False
    try:
        import onnxruntime as ort
    except ImportError:
        return True
    provider = select_providers(ort.get_available_providers())[0]
    name = provider if isinstance(provider, str) else provider[0]
    if name != "CPUExecutionProvider" and not (recurrent and name == "DmlExecutionProvider"):
        return False
    import torch

    return torch.cuda.is_available()


# Direct3D reports a removed, hung or reset card and exhausted memory by these codes.
_LOST_CARD = ("887a0005", "887a0006", "887a0007", "887a0020")
_NO_MEMORY = ("8007000e", "out of memory", "failed to allocate memory")


def _failed(error: BaseException, codes: tuple[str, ...]) -> bool:
    message = str(error).lower()
    return any(code in message for code in codes)


def _open(path: Path, providers: list[Any], sizes: Mapping[str, int], level: str, threads: int, lean: bool) -> Any:
    import onnxruntime as ort

    if "CUDAExecutionProvider" in [entry if isinstance(entry, str) else entry[0] for entry in providers]:
        ort.preload_dlls()  # Finds the CUDA libraries that pip installed; the loader does not look there.
    options = ort.SessionOptions()
    options.log_severity_level = 4  # Failures reach the caller as exceptions.
    options.graph_optimization_level = {
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    }[level]
    for name, size in sizes.items():
        options.add_free_dimension_override_by_name(name, size)
    if any(entry[0] == "DmlExecutionProvider" for entry in providers if isinstance(entry, tuple)):
        # DirectML supports neither memory patterns nor parallel execution.
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if lean:
            options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


class OnnxModel:
    """One model file that opens on first use and steps down when the graphics card runs out of memory.

    DirectML first compiles the whole graph, which is fastest. A size that does not fit then runs operation by
    operation, which needs about half the memory, and at last on the processor.
    """

    def __init__(self, path: Path, *, level: str = "all", device: Optional[str] = None, threads: Optional[int] = None,
                 keep: int = 1):
        """Prepare a model without reading it.

        Args:
            level: Graph optimization, `all` or `basic`.
            device: Overrides `CLIPFLOW_ONNX_DEVICE`: `auto`, `cpu`, `gpu` or a card number.
            threads: Processor threads; 0 lets ONNX Runtime choose.
            keep: How many input sizes stay loaded at once.
        """
        self.path = Path(path)
        self._level, self._device, self._keep = level, device, keep
        self._threads = default_cpu_threads() if threads is None else threads
        self._sessions: OrderedDict[tuple, Any] = OrderedDict()
        self._modes: dict[tuple, str] = {}  # Sizes that did not fit: "lean" or "cpu".
        self._lock = Lock()

    @property
    def provider(self) -> str:
        """The provider of the latest session, or an empty string before the first run."""
        return next(reversed(self._sessions.values())).get_providers()[0] if self._sessions else ""

    def _session(self, sizes: Mapping[str, int], key: tuple) -> Any:
        if key not in self._sessions:
            while len(self._sessions) >= self._keep:
                self._sessions.popitem(last=False)
            mode = self._modes.get(key)
            try:
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError("ONNX models need onnxruntime: uv sync") from error
            providers = select_providers(ort.get_available_providers(), device="cpu" if mode == "cpu" else self._device)
            self._sessions[key] = _open(self.path, providers, sizes, self._level, self._threads, mode == "lean")
            logger.info("Opened %s on %s", self.path.name, self._sessions[key].get_providers()[0])
        self._sessions.move_to_end(key)
        return self._sessions[key]

    def run(self, inputs: Mapping[str, np.ndarray], sizes: Optional[Mapping[str, int]] = None, *,
            lean: bool = False) -> list[np.ndarray]:
        """Compute every output. One run at a time, as DirectML requires.

        Args:
            sizes: Values of the model's named dimensions. Each combination opens its own faster session.
            lean: Start this size operation by operation, slower but in half the memory.
        """
        sizes = sizes or {}
        key = tuple(sorted(sizes.items()))
        with self._lock:
            if lean:
                self._modes.setdefault(key, "lean")
            while True:
                try:
                    return self._session(sizes, key).run(None, dict(inputs))
                except Exception as error:
                    mode, lost = self._modes.get(key), _failed(error, _LOST_CARD)
                    if mode == "cpu" or self._device == "cpu" or not (lost or _failed(error, _NO_MEMORY)):
                        raise
                    if lost:
                        self._device = "cpu"
                    self._modes[key] = "cpu" if lost or mode == "lean" else "lean"
                    logger.warning("%s steps down to %s: %s", self.path.name, self._modes[key], str(error)[-160:])
                    self._sessions.clear()  # A failed card also invalidates sessions of other sizes.
