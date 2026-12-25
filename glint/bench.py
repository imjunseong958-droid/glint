"""How good GLINT's pictures are, and how long one takes: what `glint bench` measures and writes.

Pictures are scored by the measures of `glint.metrics` against the engine's own, what Intel's Open
Image Denoise makes of that, and a few traced paths a pixel, bare and denoised. Speed is one frame at
a time through the server's own code, from the bytes Gauge sends to the bytes it gets back, as MLPerf's
single stream is measured: warmed up first, and told by its 90th percentile and not by its mean.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import datetime
import json
import math
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch

from glint import gpb2, metrics
from glint.data import Gpb2SequenceDataset, make_synthetic_sequence
from glint.infer import GlintPosteriorAdapter
from glint.spec import GLINT_MODEL_VERSION, GLINT_OPTIONAL_TENSORS
from glint.study import gmacs_full_hd
from glint.train import evaluate_matcher

RESOLUTIONS = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4K": (3840, 2160)}
FOOTAGE = ("footage_rgb", "footage_alpha", "precision", "anisotropy")
STAGES = ("read", "net", "projector", "write")
WARM_UP = 5
LEAST_FRAMES = 20


def _run(*command: str) -> str:
    """What a program says, or nothing where there is no such program or it fails."""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=20, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _gpu_id(device: torch.device) -> str:
    """The GPU as `nvidia-smi` knows it, which `CUDA_VISIBLE_DEVICES` may have numbered otherwise."""
    properties = torch.cuda.get_device_properties(device)
    uuid = str(getattr(properties, "uuid", ""))
    if uuid:
        return uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    return str(device.index if device.index is not None else torch.cuda.current_device())


def machine(device: torch.device) -> dict[str, Any]:
    """What it was measured on, as far as a second run needs it to come out the same."""
    cpu = platform.processor() or platform.machine()
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    said: dict[str, Any] = {
        "device": cpu,
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "glint": GLINT_MODEL_VERSION,
        "commit": _run("git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"),
        "measured": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        said |= {
            "device": properties.name,
            "vram_gb": round(properties.total_memory / 1024**3, 1),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "driver": _run(
                "nvidia-smi", "-i", _gpu_id(device), "--query-gpu=driver_version", "--format=csv,noheader"
            ),
        }
    return said


@contextlib.contextmanager
def watched(device: torch.device) -> Iterator[dict[str, float]]:
    """What `nvidia-smi` reads of the GPU meanwhile, ten times a second, once the block is over."""
    said: dict[str, float] = {}
    watcher = None
    if device.type == "cuda":
        with contextlib.suppress(OSError):
            watcher = subprocess.Popen(
                [
                    "nvidia-smi", "-i", _gpu_id(device), "-lms", "100", "--format=csv,noheader,nounits",
                    "--query-gpu=power.draw,utilization.gpu,clocks.sm,temperature.gpu",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
    try:
        yield said
    finally:
        if watcher is not None:
            watcher.terminate()
            rows = []
            for line in watcher.communicate()[0].splitlines():
                with contextlib.suppress(ValueError):  # `[N/A]`, or a line cut off.
                    row = [float(cell) for cell in line.split(",")]
                    if len(row) == 4:
                        rows.append(row)
            if rows:
                watts, busy, clock, heat = np.array(rows).T
                said |= {
                    "watts": round(float(watts.mean()), 1),
                    "busy_pct": round(float(busy.mean()), 1),
                    "clock_mhz": round(float(clock.mean())),
                    "celsius": round(float(heat.max())),
                }


def _settled(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def live_frames(size: tuple[int, int]) -> list[dict[str, tuple[dict[str, Any], bytes]]]:
    """Two frames as Gauge streams them over footage, with every optional tensor GLINT reads.

    One larger than 1080p is a quarter of it four times over, which takes as long and is made sooner.
    """
    width, height = size
    times = 2 if width * height > 1920 * 1080 and width % 2 == height % 2 == 0 else 1
    sequence = make_synthetic_sequence(2, height // times, width // times, seed=7, rich_hdr=True)
    frames = []
    for sample in sequence:
        tensors = {}
        for name in ("direct_radiance", *GLINT_OPTIONAL_TENSORS):
            tensor = sample.get(name)
            if tensor is None:
                continue
            dtype = gpb2.SPEC[name]["dtype"]
            array = np.tile(tensor.permute(0, 2, 3, 1).cpu().numpy(), (1, times, times, 1))
            tensors[name] = (
                {"name": name, "dtype": dtype, "shape": list(array.shape)},
                gpb2.pack_array(dtype, array),
            )
        frames.append(tensors)
    return frames


def _stream(footage: bool) -> dict[str, Any]:
    policy: dict[str, Any] = {"mode": "forward"}
    if footage:
        policy |= {"preserve_observed_min_precision": 5.0, "y_obs_already_filtered": True}
    return {"policy": policy}


def _timed(once: Callable[[int], None], device: torch.device, seconds: float) -> dict[str, float]:
    """How long `once` takes in milliseconds, over `seconds` and `LEAST_FRAMES` at the least."""
    for at in range(WARM_UP):
        once(at)
    _settled(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    took: list[float] = []
    with watched(device) as gpu:
        began = time.perf_counter()
        while len(took) < LEAST_FRAMES or time.perf_counter() - began < seconds:
            start = time.perf_counter()
            once(WARM_UP + len(took))
            _settled(device)
            took.append(1000.0 * (time.perf_counter() - start))
        whole = time.perf_counter() - began
    p50, p90, p99 = np.percentile(took, (50, 90, 99))
    said = {
        "frames": len(took),
        "p50_ms": round(float(p50), 2),
        "p90_ms": round(float(p90), 2),
        "p99_ms": round(float(p99), 2),
        "fps": round(len(took) / whole, 2),
        **gpu,
    }
    if "watts" in gpu:
        said["joules"] = round(gpu["watts"] * whole / len(took), 3)
    if device.type == "cuda":
        said["vram_mb"] = round(torch.cuda.max_memory_allocated(device) / 1024**2)
    return said


def _stages(adapter: GlintPosteriorAdapter, step: Callable[[int], None], frames: int = 8) -> dict[str, float]:
    """Where a served frame's time goes, in milliseconds: the median of each of `STAGES`.

    Measured apart from its latency, as the GPU is waited for between them.
    """
    device, matcher = adapter.device, adapter.matcher
    marks: dict[str, float] = {}

    def now() -> float:
        _settled(device)
        return 1000.0 * time.perf_counter()

    def net_in(_net: Any, _inputs: Any) -> None:
        marks["net_from"] = now()

    def net_out(_net: Any, _inputs: Any, _made: Any) -> None:
        marks["net"] = marks.get("net", 0.0) + now() - marks["net_from"]

    sample = matcher.sample_ode

    def sampled(*args: Any, **kwargs: Any) -> Any:
        marks["sample_from"] = now()
        made = sample(*args, **kwargs)
        marks["sample_to"] = now()
        return made

    hooks = [matcher.net.register_forward_pre_hook(net_in), matcher.net.register_forward_hook(net_out)]
    matcher.sample_ode = sampled  # type: ignore[method-assign]
    each: dict[str, list[float]] = defaultdict(list)
    try:
        for at in range(frames + 1):
            marks.clear()
            start = now()
            step(at)
            end = now()
            if at == 0:
                continue
            each["read"].append(marks["sample_from"] - start)
            each["net"].append(marks["net"])
            each["projector"].append(marks["sample_to"] - marks["sample_from"] - marks["net"])
            each["write"].append(end - marks["sample_to"])
    finally:
        del matcher.sample_ode
        for hook in hooks:
            hook.remove()
    return {name: round(float(np.median(each[name])), 2) for name in STAGES}


def speed(
    adapters: dict[str, GlintPosteriorAdapter],
    resolutions: Sequence[str],
    *,
    seconds: float = 2.0,
    told: Callable[[dict[str, Any]], None] = lambda _row: None,
) -> list[dict[str, Any]]:
    """How long a frame takes each model, of a drawn scene and over footage, and OIDN beside them."""
    rows: list[dict[str, Any]] = []
    device = next(iter(adapters.values())).device
    for name in resolutions:
        size = RESOLUTIONS.get(name) or tuple(int(side) for side in name.split("x"))
        filmed = live_frames(size)
        drawn = [{tensor: sent for tensor, sent in f.items() if tensor not in FOOTAGE} for f in filmed]
        for footage, frames in ((False, drawn), (True, filmed)):
            for model, adapter in adapters.items():
                state, stream = adapter.new_state(), _stream(footage)

                def step(at: int) -> None:
                    adapter.step(state, stream, "continuous" if at else "cut", size, frames[at % 2])

                row = {"model": model, "resolution": name, "size": list(size), "footage": footage}
                try:
                    row |= _timed(step, device, seconds)
                    row["stages_ms"] = _stages(adapter, step)
                except torch.cuda.OutOfMemoryError:
                    row["failed"] = "out of memory"
                    torch.cuda.empty_cache()
                rows.append(row)
                told(row)
        if metrics.have("pyoidn"):
            import pyoidn

            picture = torch.rand(size[1], size[0], 3, device=device)
            row = {"model": "OIDN", "resolution": name, "size": list(size), "footage": False}
            try:
                row |= _timed(lambda _at: pyoidn.denoise(picture, picture, picture, hdr=True), device, seconds)
            except RuntimeError as refused:  # A GPU it does not know.
                row["failed"] = str(refused)
            rows.append(row)
            told(row)
    return rows


def _picture(frame: torch.Tensor) -> np.ndarray:
    return frame[0].permute(1, 2, 0).float().cpu().numpy()


def _made_by(adapter: GlintPosteriorAdapter, scene: list[dict[str, Any]]) -> dict[str, list[np.ndarray]]:
    """The engine's pictures, the model's and the targets of a scene, as evaluated in training."""
    kept: dict[str, list[np.ndarray]] = {"engine": [], "model": [], "target": []}

    def seen(engine: torch.Tensor, model: torch.Tensor, target: torch.Tensor) -> None:
        for name, frame in zip(kept, (engine, model, target)):
            kept[name].append(_picture(frame))

    evaluate_matcher(
        adapter.matcher,
        [scene],
        adapter.device,
        nfe_steps=adapter.cfg.nfe_steps,
        use_amp=adapter.amp,
        seen=seen,
    )
    return kept


def quality(
    adapters: dict[str, GlintPosteriorAdapter],
    held: dict[str, Sequence[str | Path]],
    traced: dict[str, dict[str, Path]] | None = None,
    *,
    told: Callable[[dict[str, Any]], None] = lambda _row: None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every way of making the picture, scored on each set; and one scene of each set to look at.

    `traced` has, by the name it is to be called, files of the same scenes and names whose targets
    were drawn with only a few paths. The scene to look at is the one the engine does middling on.
    """
    for name, files in held.items():
        if not files:
            raise ValueError(f"no .gpb2 files to score on in `{name}`")
        for few, by_name in (traced or {}).items():
            missing = [Path(file).name for file in files if Path(file).name not in by_name]
            if missing:
                raise ValueError(f"`{few}` has no {missing[0]}, which `{name}` has")
    rows, looks = [], []
    oidn = metrics.have("pyoidn")
    for name, files in held.items():
        scores: dict[str, list[dict[str, float]]] = defaultdict(list)
        frames: list[dict[str, list[np.ndarray]]] = []
        scenes = Gpb2SequenceDataset(list(files))
        for at, file in enumerate(files):
            scene = scenes[at]
            colours, normals = (
                [None if f.get(name) is None else _picture(f[name]) for f in scene]
                for name in ("albedo", "normals_cam")
            )
            surfaces = list(zip(colours, normals))
            made: dict[str, list[np.ndarray]] = {}
            for model, adapter in adapters.items():
                kept = _made_by(adapter, scene)
                made.setdefault("Engine", kept["engine"])
                made[model] = kept["model"]
            target = kept["target"]
            if oidn:
                made["Engine + OIDN"] = [metrics.denoised(f, *of) for f, of in zip(made["Engine"], surfaces)]
            for few, by_name in (traced or {}).items():
                noisy = [_picture(f["target_rgb"]) for f in Gpb2SequenceDataset([by_name[Path(file).name]])[0]]
                made[few] = noisy
                if oidn:
                    made[f"{few} + OIDN"] = [metrics.denoised(f, *of) for f, of in zip(noisy, surfaces)]
            for method, pictures in made.items():
                scores[method].append(metrics.compare_sequence(target, pictures))
            frames.append({"Target": target[:1], **{method: pictures[:1] for method, pictures in made.items()}})
        for method, each in scores.items():
            row = {"set": name, "method": method, "scenes": len(each), "model": method in adapters}
            row |= {m: float(np.mean([one[m] for one in each])) for m in metrics.METRICS if m in each[0]}
            by = "hdr_flip" if "hdr_flip" in row else "err_pct"
            row["better"] = sum(one[by] < engine[by] for one, engine in zip(each, scores["Engine"]))
            rows.append(row)
            told(row)
        order = np.argsort([one["err_pct"] for one in scores["Engine"]])
        middling = int(order[len(order) // 2])
        looks.append(
            {
                "set": name,
                "scene": Path(files[middling]).stem,
                "pictures": {method: pictures[0] for method, pictures in frames[middling].items()},
            }
        )
    return rows, looks


def read_curve(path: str | Path) -> list[dict[str, float]]:
    """The errors `glint train --val-every` writes beside its model, also while it still trains."""
    points = []
    with contextlib.suppress(FileNotFoundError):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(json.JSONDecodeError):  # The line being written.
                points.append(json.loads(line))
    return points


def model_name(path: str | Path) -> str:
    """`glint_research.gmdl` is Research."""
    stem = Path(path).stem.removeprefix("glint_").replace("_", " ")
    return stem[:1].upper() + stem[1:]


def bench(
    models: Sequence[str | Path],
    held: dict[str, Sequence[str | Path]],
    *,
    traced: dict[str, dict[str, Path]] | None = None,
    resolutions: Sequence[str] = tuple(RESOLUTIONS),
    device: str = "cpu",
    seconds: float = 2.0,
    told: Callable[[dict[str, Any]], None] = lambda _row: None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """All of it, of trained `.gmdl` files: the numbers, and the pictures to look at beside them."""
    dev = torch.device(device)
    adapters: dict[str, GlintPosteriorAdapter] = {}
    sizes, curves = [], {}
    for path in models:
        name = model_name(path)
        if name in adapters:
            raise ValueError(f"two models are called `{name}`: rename a file")
        adapters[name] = GlintPosteriorAdapter(gmdl_path=path, device=dev)
        net = adapters[name].matcher.net
        sizes.append(
            {
                "model": name,
                "params": net.num_parameters(),
                "fp16_mb": round(net.footprint_bytes_fp16() / 1024**2, 2),
                "gmacs_1080p": round(gmacs_full_hd(adapters[name].cfg), 1),
            }
        )
        curve = read_curve(Path(path).with_suffix(".curve.jsonl"))
        if curve:
            curves[name] = curve
    if dev.type == "cuda":  # The same nets again in half precision: is it quicker, and as good?
        for path, name in zip(models, list(adapters)):
            adapters[f"{name} FP16"] = GlintPosteriorAdapter(gmdl_path=path, device=dev, amp=True)
    said: dict[str, Any] = {"machine": machine(dev), "sizes": sizes, "curves": curves}
    said["quality"], looks = quality(adapters, held, traced, told=told) if held else ([], [])
    said["speed"] = speed(adapters, resolutions, seconds=seconds, told=told) if resolutions else []
    missing = [name for name in ("flip_evaluator", "pyoidn") if not metrics.have(name)]
    said["left_out"] = missing
    return said, looks
