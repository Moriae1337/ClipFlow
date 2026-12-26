"""Compare the exported ONNX models with PyTorch on this computer and write one report.

Each model runs in its own process, so a crash or a hang costs one row. Example:
`python compare_onnx.py --torch-python A --onnx-python B --models onnx-models --data data --output report`
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CASES = ("rife", "film", "anime", "general", "realbasicvsr", "sam", "minilm", "clap", "demucs", "bandit")
RUNS = (("torch", "gpu"), ("onnx", "gpu"), ("torch", "cpu"), ("onnx", "cpu"))
_FOLDERS = {
    "CLIPFLOW_VFI_DIR": "interpolation", "CLIPFLOW_ENHANCEMENT_DIR": "enhancement", "CLIPFLOW_SAM_DIR": "segmentation",
    "CLIPFLOW_DEMUCS_DIR": "dialogue", "CLIPFLOW_BANDIT_DIR": "bandit", "CLIPFLOW_CLAP_DIR": "clap",
}


def prepare(case: str, runtime: str, data: Path):
    """Load the inputs of one model and return a function that runs it."""
    frames = [cv2.imread(str(path)) for path in sorted((data / "shot").glob("*.jpg"))]
    if case in ("rife", "film"):
        from clipflow.picture.rendering.enhance.interpolation import _load

        size = (1280, 720) if case == "rife" else (640, 360)
        left, right = (cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in frames[:2])
        model = _load(case)
        return lambda: model.interpolate(left, right, 0.5)
    if case in ("anime", "general", "realbasicvsr"):
        from clipflow.picture.rendering.enhance import enhancement

        options = enhancement.Enhancement(model=case, scale=2)
        process, _ = enhancement._processor(options)
        video = case == "realbasicvsr"
        small = [cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA) for frame in frames[: 8 if video else 3]]
        return lambda: np.stack([image for batch in enhancement._batches(small, video)
                                 for image in enhancement._scale(batch, options, process)])
    if case == "sam":
        from clipflow.picture.segmentation.sam2_backend import SamVideoTracker

        tracker = SamVideoTracker("balanced")
        seed = cv2.imread(str(data / "seed.png"), cv2.IMREAD_GRAYSCALE)
        return lambda: np.stack([mask for _, mask in tracker.track(str(data / "tracking"), seed)])
    if case == "minilm":
        from clipflow.source.catalog import encoder

        if runtime == "torch":
            encoder.exported_files = lambda: None
        texts = [f"slow zoom on a face number {i} with glowing light" + " and rain" * (i % 9) for i in range(32)]
        model = encoder.LocalTextEncoder()
        return lambda: np.asarray(model.encode(texts))

    import soundfile

    sound = soundfile.read(data / "speech.wav", dtype="float32", always_2d=True)[0]
    if case == "clap":
        from scipy.signal import resample_poly

        from clipflow.core.workspace import Workspace
        from clipflow.sound.sfx.sound_search import ClapBackend

        mono = resample_poly(sound.mean(axis=1), 160, 147).astype(np.float32)
        backend = ClapBackend(Workspace(data))
        return lambda: np.concatenate([backend._encode(query="a heavy sword clash"),
                                       backend._encode(audio=[mono[:480000], mono[480000:960000], mono[:96000]])])
    if case == "demucs":
        from clipflow.source.dialogue.demucs import DemucsDialogueSeparator

        separator = DemucsDialogueSeparator()
        return lambda: separator.vocals(sound)
    from clipflow.sound.bandit import BanditEffectsSeparator

    effects = BanditEffectsSeparator()
    return lambda: effects.stems(sound[: 44100 * 10])["speech"]


def work(case: str, runtime: str, data: Path, output: Path) -> None:
    """Time one model in this process: loading with the first run, then two warm runs."""
    from clipflow.core import onnx_runtime

    providers, opened = set(), onnx_runtime._open

    def remember(*args):
        session = opened(*args)
        providers.add(session.get_providers()[0])
        return session

    onnx_runtime._open = remember
    start = time.perf_counter()
    run = prepare(case, runtime, data)
    result = run()
    times = [time.perf_counter() - start]
    while len(times) < 3 and sum(times) < 200:
        start = time.perf_counter()
        result = run()
        times.append(time.perf_counter() - start)
    np.save(output.with_suffix(".npy"), result)
    row = dict(first=times[0], warm=min(times[1:], default=None), providers=sorted(providers))
    torch = sys.modules.get("torch")
    if torch is not None:
        row.update(torch=torch.__version__, cuda=torch.cuda.is_available())
    output.write_text(json.dumps(row), encoding="utf-8")


def difference(case: str, reference: Path, result: Path) -> str:
    a, b = np.load(reference), np.load(result)
    if a.shape != b.shape:
        return f"shape {b.shape} instead of {a.shape}"
    if case == "sam":
        a, b = a > 0, b > 0
        overlap = (a & b).sum(axis=(1, 2)) / np.maximum((a | b).sum(axis=(1, 2)), 1)
        return f"IoU {overlap.min():.4f}"
    a, b = a.astype(np.float64), b.astype(np.float64)
    if a.ndim >= 3:
        return f"mean {np.abs(a - b).mean():.3f}/255"
    return f"SNR {10 * np.log10((a**2).mean() / max(((a - b) ** 2).mean(), 1e-20)):.1f} dB"


def launch(python: Path, case: str, runtime: str, device: str, args) -> dict:
    """Run one model in a new process and describe the outcome."""
    output = args.output / f"{case}-{runtime}-{device}.json"
    for stale in (output, output.with_suffix(".npy")):
        stale.unlink(missing_ok=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith("CLIPFLOW_")}
    root = args.models if runtime == "onnx" else args.weights
    env.update({key: str(root / name) for key, name in _FOLDERS.items()}, PYTHONIOENCODING="utf-8")
    env["CLIPFLOW_ONNX_DEVICE"] = "cpu" if device == "cpu" else "auto"
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    command = [str(python), "-W", "ignore", "-X", "faulthandler", __file__, "--case", case, "--runtime", runtime,
               "--data", str(args.data), "--output", str(output)]
    try:
        done = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return dict(status=f"longer than {args.timeout} s")
    if done.returncode or not output.is_file():
        return dict(status=f"failed, code {done.returncode}", error=done.stderr[-1500:])
    row = dict(status="ok", **json.loads(output.read_text(encoding="utf-8")))
    # MiniLM uses the processor on every computer.
    if device == "gpu" and case != "minilm" and (row["providers"] == ["CPUExecutionProvider"] if runtime == "onnx" else not row.get("cuda")):
        row["status"] = "ran on the processor"
    return row


def system() -> dict:
    """Describe the computer without names or paths."""
    found = dict(system=platform.system(), release=platform.release(), machine=platform.machine(),
                 python=platform.python_version(), threads=os.cpu_count())
    try:
        query = "--query-gpu=name,memory.total,driver_version"
        found["nvidia"] = subprocess.run(["nvidia-smi", query, "--format=csv,noheader"], capture_output=True, text=True,
                                         timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        found["nvidia"] = "nvidia-smi not found"
    if Path("/proc/cpuinfo").is_file():
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines()
        found["processor"] = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), "")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, help="folder of the ONNX models")
    parser.add_argument("--weights", type=Path, help="folder of the PyTorch weights")
    parser.add_argument("--torch-python", type=Path)
    parser.add_argument("--onnx-python", type=Path)
    parser.add_argument("--timeout", type=int, default=300, help="seconds for one model")
    parser.add_argument("--only", nargs="*", choices=CASES, default=CASES)
    parser.add_argument("--devices", nargs="*", choices=("gpu", "cpu"), default=("gpu", "cpu"))
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--runtime", choices=("torch", "onnx"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        work(args.case, args.runtime, args.data, args.output)
        return
    for name in ("data", "output", "models", "weights"):
        setattr(args, name, getattr(args, name).absolute())
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(system=system(), models={})
    for case in args.only:
        rows = report["models"][case] = {}
        for runtime, device in RUNS:
            if device not in args.devices:
                continue
            row = launch(args.torch_python if runtime == "torch" else args.onnx_python, case, runtime, device, args)
            files = [args.output / f"{case}-{name}-{device}.npy" for name in ("torch", runtime)]
            if runtime == "onnx" and all(path.is_file() for path in files):
                row["difference"] = difference(case, *files)
            rows[f"{runtime}-{device}"] = row
            warm = f"first {row['first']:.2f} s, then {row['warm'] or row['first']:.3f} s" if "first" in row else ""
            print(f"{case:13} {runtime:5} {device}  {row['status']}  {warm}  {row.get('difference', '')}", flush=True)
            (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for case in args.only:
        for runtime, device in RUNS:
            for suffix in (".json", ".npy"):
                (args.output / f"{case}-{runtime}-{device}{suffix}").unlink(missing_ok=True)
    print("Report:", args.output / "report.json")


if __name__ == "__main__":
    main()
