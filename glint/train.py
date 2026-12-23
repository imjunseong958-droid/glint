"""GLINT 0002 3-Stage Curriculum Trainer (Stage 1 Single-Frame, Stage 2 Causal Rollout, Stage 3 ReFlow).

Industry-grade Kaggle `GPU T4 x2` & multi-GPU training engine:
- Runtime tuning (`configure_kaggle_runtime`): thread pinning, cuDNN benchmark, expandable CUDA allocator,
- Batched GPU self-supervised physics synthesis (`RealHdrSelfSupervisedDataset.synthesize_batch_on_device`)
  + 4 GiB RAM FP16 image cache with parallel warmup + async `ThreadPoolExecutor` / pinned-memory /
  dedicated CUDA H2D copy-stream prefetcher,
- Zero mid-step CPU-GPU sync stalls (deferred metrics sync, sync-free gates & canonical ref fusion,
  fused 6-channel `eps0` + `target_v` solve, shared Stage-3 `solve_ctx`, Stage-2 gate reuse),
- `channels_last` (NHWC) Tensor Core layout, optional `torch.compile`, gradient accumulation,
  linear LR warmup + Cosine Annealing, fused CUDA AdamW, and `_foreach_lerp_` EMA,
- Native 2xT4 NCCL DDP (`torchrun` / `ddp=True`) with `gradient_as_bucket_view=True`, FP16 gradient
  compression hook, and `no_sync()` across microsteps and Stage-2 frames,
- Fast cached batched AMP validation (`log-MSE`, `E_obs == 0` audit, sub-Nyquist linear-HDR drift),
- Automatic `.kmdl` v2 capsule export (`f16` or `f32`) for the trained EMA checkpoint.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import tempfile
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import torch

from glint.baseline import compute_metric_nyquist_base, nothing_drawn, observed_with_light, open_share
from glint.canonical_ref import PairedRefTensor
from glint.data import (
    Kpb2SequenceDataset,
    RealHdrSelfSupervisedDataset,
    collate_frame_batch,
    discover_image_files,
    make_synthetic_sequence,
)
from glint.flow import GlintFlowMatcher, _unwrap_module
from glint.kmdl import export_glint_to_kmdl, load_glint_from_kmdl
from glint.model import (
    apply_channels_last_4d,
    pack_conditioning_tensors,
    warp_feature_backward,
    warp_unit_noise_backward,
)
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import GLINT_MODEL_VERSION, GlintConfig
from glint.triton_ops import triton_available


# PyTorch TorchInductor's `is_big_gpu()` requires >= 68 SMs (Ampere+ class) to enable
# Triton GEMM/conv templates. On smaller Turing/Ada GPUs (e.g. Kaggle Tesla T4: SM 7.5,
# 40 SMs), Inductor emits `Not enough SMs to use max_autotune_gemm mode`, disables GEMM
# templates, and spends minutes compiling on low-vCPU hosts while the GPU idles at 0%.
_INDUCTOR_MIN_MAJOR: int = 8
_INDUCTOR_MIN_SMS: int = 68

# A slow step is told from a stuck one by its line: one at the least this often, whatever `log_every`.
LOG_AT_LEAST_EVERY_SEC: float = 15.0


def _ensure_writable_torch_caches(
    *,
    local_rank: int | None = None,
    ddp_active: bool = False,
) -> dict[str, str]:
    """Pre-create writable PyTorch CUDA kernel cache (and per-rank compile caches under DDP).

    PyTorch's CUDA jiterator (`jit_utils.cpp`) uses non-recursive `mkdir()` on
    `PYTORCH_KERNEL_CACHE_PATH` (default `$HOME/.cache/torch/kernels`), which fails inside
    fresh Kaggle containers where `/root/.cache/torch` does not exist yet — emitting a
    `UserWarning` and disabling CUDA kernel caching. Creating a writable directory before the
    first CUDA op fixes the warning and restores caching; per-rank Inductor/Triton subdirs
    also prevent cross-rank file lock contention under DDP.
    """
    paths: dict[str, str] = {}
    rank_suffix = f"rank_{int(local_rank)}" if (ddp_active and local_rank is not None) else ""

    kernel_env = os.environ.get("PYTORCH_KERNEL_CACHE_PATH", "").strip()
    if kernel_env:
        kernel_dir = Path(kernel_env)
    else:
        base_k = Path(tempfile.gettempdir()) / "glint_torch_kernels"
        kernel_dir = (base_k / rank_suffix) if rank_suffix else base_k
    try:
        kernel_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        kernel_dir = Path(tempfile.gettempdir()) / f"glint_torch_kernels_{os.getpid()}"
        kernel_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PYTORCH_KERNEL_CACHE_PATH"] = str(kernel_dir)
    paths["PYTORCH_KERNEL_CACHE_PATH"] = str(kernel_dir)

    if ddp_active and rank_suffix:
        for env_key, folder in (
            ("TORCHINDUCTOR_CACHE_DIR", "glint_torchinductor"),
            ("TRITON_CACHE_DIR", "glint_triton_cache"),
        ):
            existing = os.environ.get(env_key, "").strip()
            if existing:
                base_p = Path(existing)
                target_dir = base_p if base_p.name == rank_suffix else (base_p / rank_suffix)
            else:
                target_dir = Path(tempfile.gettempdir()) / folder / rank_suffix
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                os.environ[env_key] = str(target_dir)
                paths[env_key] = str(target_dir)
            except OSError:
                pass

    return paths


def _should_enable_inductor_compile(device: torch.device) -> tuple[bool, str]:
    """Decide whether TorchInductor `torch.compile` is net-beneficial on `device`.

    Honors `GLINT_DISABLE_COMPILE=1` (always disable) and `GLINT_FORCE_COMPILE=1` (override
    SM-count guard on smaller GPUs such as Tesla T4).
    """
    if os.environ.get("GLINT_DISABLE_COMPILE", "").strip().lower() in ("1", "true", "yes"):
        return False, "disabled via GLINT_DISABLE_COMPILE=1"
    if device.type != "cuda" or not torch.cuda.is_available():
        return False, f"device `{device}` is not CUDA"
    if not hasattr(torch, "compile"):
        return False, "torch.compile unavailable in this PyTorch build"
    if os.environ.get("GLINT_FORCE_COMPILE", "").strip().lower() in ("1", "true", "yes"):
        return True, "forced via GLINT_FORCE_COMPILE=1"
    try:
        props = torch.cuda.get_device_properties(device)
        major = int(getattr(props, "major", 0))
        minor = int(getattr(props, "minor", 0))
        sm_count = int(getattr(props, "multi_processor_count", 0))
        gpu_name = str(getattr(props, "name", device))
    except Exception as err:
        return False, f"unable to query CUDA device properties ({err})"
    if major < _INDUCTOR_MIN_MAJOR or sm_count < _INDUCTOR_MIN_SMS:
        return (
            False,
            f"{gpu_name} (SM {major}.{minor}, {sm_count} SMs < {_INDUCTOR_MIN_SMS} SM Inductor threshold); "
            "using eager NHWC cuDNN + FP16 AMP + Triton EWA/PCG for immediate full GPU occupancy "
            "(set GLINT_FORCE_COMPILE=1 to override)",
        )
    return True, f"{gpu_name} (SM {major}.{minor}, {sm_count} SMs)"


def configure_kaggle_runtime(*, num_workers: int = 1) -> dict[str, Any]:
    """Configure CPU threads, kernel caches, and CUDA/cuDNN settings cleanly for Kaggle runs."""
    cpu_cnt = os.cpu_count() or 4
    threads = max(1, cpu_cnt // max(1, int(num_workers)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env_ws = int(os.environ.get("WORLD_SIZE", "1") or "1")
    ddp_env = env_ws > 1 or int(num_workers) > 1
    if ddp_env or cpu_cnt <= 4:
        os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    local_rank = int(os.environ.get("LOCAL_RANK", "0") or "0") if env_ws > 1 else None
    cache_paths = _ensure_writable_torch_caches(local_rank=local_rank, ddp_active=env_ws > 1)
    torch.set_num_threads(threads)
    cuda_avail = torch.cuda.is_available()
    if cuda_avail:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return {
        "cpu_count": cpu_cnt,
        "torch_threads": threads,
        "cuda_available": cuda_avail,
        "gpu_count": torch.cuda.device_count() if cuda_avail else 0,
        "kernel_cache_dir": cache_paths.get("PYTORCH_KERNEL_CACHE_PATH", ""),
    }


@dataclass
class TrainConfig:
    # `research`, `scaled` or `<width>x<depth>`; when None, what `init_checkpoint` is, else `research`.
    preset: str | None = None
    stage1_steps: int = 200
    stage2_steps: int = 100
    stage3_steps: int = 60
    batch_size: int = 1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.995
    cosine_lr: bool = True
    seq_frames: int = 4
    height: int = 32
    width: int = 32
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "cpu"
    rich_hdr_data: bool = False
    use_amp: bool = True
    log_every: int = 0
    val_every: int = 0
    kmdl_dtype: str = "f16"
    # The model; beside it, as `.curve.jsonl`, how far off it was at each `val_every`, as it is measured.
    out_kmdl: str | None = None
    init_checkpoint: str | None = None
    # High-throughput GPU & multi-GPU training options (backwards-compatible defaults).
    channels_last: bool = True
    use_compile: bool = False
    grad_accum_steps: int = 1
    warmup_steps: int = 0
    gpu_data_synth: bool = True
    prefetch_batches: int = 2
    image_cache_gb: float = 4.0
    ddp: bool = False


def _transfer_paired_refs(
    refs: list[PairedRefTensor] | None,
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> list[PairedRefTensor] | None:
    """Move `PairedRefTensor` payloads to `device` once (no-op if already resident)."""
    if not refs:
        return refs
    needs_move = any(
        r.ref_rgb.device != device
        or r.ref_canonical_xyz.device != device
        or (r.ref_mask is not None and r.ref_mask.device != device)
        for r in refs
    )
    if not needs_move:
        return refs
    return [
        PairedRefTensor(
            entity_id=r.entity_id,
            ref_rgb=(
                r.ref_rgb
                if r.ref_rgb.device == device
                else r.ref_rgb.to(device=device, non_blocking=non_blocking)
            ),
            ref_canonical_xyz=(
                r.ref_canonical_xyz
                if r.ref_canonical_xyz.device == device
                else r.ref_canonical_xyz.to(device=device, non_blocking=non_blocking)
            ),
            ref_mask=(
                None
                if r.ref_mask is None
                else (
                    r.ref_mask
                    if r.ref_mask.device == device
                    else r.ref_mask.to(device=device, non_blocking=non_blocking)
                )
            ),
            batch_idx=r.batch_idx,
            batch_size=r.batch_size,
        )
        for r in refs
    ]


def _pin_recursive(obj: Any) -> Any:
    """Pin CPU tensors inside nested dicts/lists/PairedRefTensor for async CUDA DMA."""
    if isinstance(obj, torch.Tensor):
        return obj.pin_memory() if obj.device.type == "cpu" and not obj.is_pinned() else obj
    if isinstance(obj, PairedRefTensor):
        return PairedRefTensor(
            entity_id=obj.entity_id,
            ref_rgb=_pin_recursive(obj.ref_rgb),
            ref_canonical_xyz=_pin_recursive(obj.ref_canonical_xyz),
            ref_mask=_pin_recursive(obj.ref_mask) if obj.ref_mask is not None else None,
            batch_idx=obj.batch_idx,
            batch_size=obj.batch_size,
        )
    if isinstance(obj, dict):
        return {k: _pin_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_pin_recursive(v) for v in obj]
    return obj


def _stage_to_device_recursive(obj: Any, device: torch.device, *, non_blocking: bool) -> Any:
    """Transfer CPU tensors in nested payload to `device` (preserves dtypes, e.g. FP16 sub_imgs)."""
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device=device, non_blocking=non_blocking)
    if isinstance(obj, PairedRefTensor):
        return _transfer_paired_refs([obj], device, non_blocking=non_blocking)[0]  # type: ignore[index]
    if isinstance(obj, dict):
        return {k: _stage_to_device_recursive(v, device, non_blocking=non_blocking) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stage_to_device_recursive(v, device, non_blocking=non_blocking) for v in obj]
    return obj


def _record_stream_recursive(obj: Any, stream: Any) -> None:
    """Register `stream` on tensors staged via a separate CUDA copy stream."""
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, PairedRefTensor):
        if obj.ref_rgb.is_cuda:
            obj.ref_rgb.record_stream(stream)
        if obj.ref_canonical_xyz.is_cuda:
            obj.ref_canonical_xyz.record_stream(stream)
        if obj.ref_mask is not None and obj.ref_mask.is_cuda:
            obj.ref_mask.record_stream(stream)
    elif isinstance(obj, dict):
        for v in obj.values():
            _record_stream_recursive(v, stream)
    elif isinstance(obj, list):
        for v in obj:
            _record_stream_recursive(v, stream)


class _AsyncStagePrefetcher:
    """In-process ThreadPoolExecutor + CUDA copy-stream prefetcher.

    Shares the 4 GiB in-RAM FP16 image cache across threads without multiprocessing RAM
    duplication or fork-after-NCCL deadlocks, while overlapping CPU crop/mask prep and
    pinned H2D DMA copies with GPU forward/backward execution.
    """

    def __init__(
        self,
        jobs: list[Any],
        cpu_worker_fn: Callable[[Any], tuple[str, Any]],
        finalize_fn: Callable[[str, Any], Any],
        *,
        device: torch.device,
        prefetch_batches: int = 2,
        max_workers: int = 2,
    ) -> None:
        self._jobs = jobs
        self._cpu_worker_fn = cpu_worker_fn
        self._finalize_fn = finalize_fn
        self._device = device
        self._prefetch = max(0, int(prefetch_batches))
        self._use_cuda_stream = device.type == "cuda" and self._prefetch > 0
        self._copy_stream = torch.cuda.Stream(device=device) if self._use_cuda_stream else None
        worker_init = (lambda: torch.cuda.set_device(device)) if device.type == "cuda" else None
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=max(1, int(max_workers)), initializer=worker_init)
            if (self._prefetch > 0 and len(jobs) > 0)
            else None
        )
        self._next_submit = 0
        self._futures: deque[Future[tuple[str, Any]]] = deque()
        self._staged: tuple[str, Any] | None = None
        if self._executor is not None:
            self._fill_queue()
            if self._use_cuda_stream:
                self._stage_one()

    def _fill_queue(self) -> None:
        assert self._executor is not None
        while self._next_submit < len(self._jobs) and len(self._futures) < self._prefetch + 1:
            job = self._jobs[self._next_submit]
            self._next_submit += 1
            self._futures.append(self._executor.submit(self._cpu_worker_fn, job))

    def _stage_one(self) -> None:
        if not self._futures or self._copy_stream is None:
            self._staged = None
            return
        kind, payload = self._futures.popleft().result()
        self._fill_queue()
        if kind != "synth_main":
            with torch.cuda.stream(self._copy_stream):
                payload = _stage_to_device_recursive(payload, self._device, non_blocking=True)
        self._staged = (kind, payload)

    def next(self) -> Any:
        if self._executor is None:
            job = self._jobs[self._next_submit]
            self._next_submit += 1
            kind, payload = self._cpu_worker_fn(job)
            return self._finalize_fn(kind, payload)

        if self._use_cuda_stream and self._copy_stream is not None:
            assert self._staged is not None
            kind, payload = self._staged
            cur_stream = torch.cuda.current_stream(self._device)
            cur_stream.wait_stream(self._copy_stream)
            _record_stream_recursive(payload, cur_stream)
            # Launch H2D staging for the next batch on `copy_stream` before running finalize/compute.
            self._stage_one()
            return self._finalize_fn(kind, payload)

        kind, payload = self._futures.popleft().result()
        self._fill_queue()
        return self._finalize_fn(kind, payload)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._futures.clear()
        self._staged = None


def _observation_held(
    matcher: GlintFlowMatcher,
    sample: dict[str, Any],
    device: torch.device,
    gates: dict[str, Any],
    *,
    non_blocking: bool,
) -> torch.Tensor | None:
    """The observation the sampled frame is held to, as the server holds it (`None` without footage)."""
    if sample.get("footage_rgb") is None:
        return None

    def on_device(key: str) -> torch.Tensor | None:
        v = sample.get(key)
        return v if v is None or v.device == device else v.to(device, non_blocking=non_blocking)

    return observed_with_light(
        on_device("footage_rgb"),
        [on_device(k) for k in ("indirect_diffuse", "indirect_specular", "volume_radiance", "sss_radiance")],
        mode=on_device("mode_id"),
        gates=gates,
        projector=matcher.projector,
        y_obs_already_filtered=bool(sample.get("y_obs_already_filtered", False)),
    )


def _prepare_step_inputs(
    matcher: GlintFlowMatcher,
    sample: dict[str, Any],
    device: torch.device,
    *,
    cached_gates: dict[str, Any] | None = None,
    non_blocking: bool | None = None,
    allow_sync: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    if sample.get("direct_radiance") is None:
        raise ValueError("training sample is missing required `direct_radiance` tensor")
    if sample.get("target_rgb") is None:
        raise ValueError(
            "training sample is missing required `target_rgb` supervision tensor "
            "(export training `.kpb2` bundles with `kerf posterior dataset`)"
        )
    nb = (device.type == "cuda") if non_blocking is None else bool(non_blocking)
    sync_ok = (device.type != "cuda") if allow_sync is None else bool(allow_sync)

    direct_raw = sample["direct_radiance"]
    target_raw = sample["target_rgb"]
    direct = direct_raw if direct_raw.device == device else direct_raw.to(device, non_blocking=nb)
    target = target_raw if target_raw.device == device else target_raw.to(device, non_blocking=nb)
    _, _, h, w = direct.shape

    opt_cache: dict[str, torch.Tensor | None] = {}

    def opt(key: str) -> torch.Tensor | None:
        if key in opt_cache:
            return opt_cache[key]
        v = sample.get(key)
        res = None if v is None else (v if v.device == device else v.to(device, non_blocking=nb))
        opt_cache[key] = res
        return res

    pre_gates = cached_gates if cached_gates is not None else sample.get("_gates")
    if (
        pre_gates is not None
        and isinstance(pre_gates, dict)
        and isinstance(pre_gates.get("m_obs"), torch.Tensor)
        and pre_gates["m_obs"].device == device
        and tuple(pre_gates["m_obs"].shape[-2:]) == (h, w)
        and pre_gates["m_obs"].shape[0] == direct.shape[0]
    ):
        gates = dict(pre_gates)  # What is added below is of this frame alone.
    else:
        gates = matcher.projector.build_gates(
            opt("precision"),
            opt("anisotropy"),
            (h, w),
            direct.shape[0],
            device,
            direct.dtype,
            preserve_threshold=sample.get("preserve_threshold"),
            use_nyquist=True,
            allow_sync=sync_ok,
        )

    mode_id = opt("mode_id")
    l_init, _, _ = compute_metric_nyquist_base(
        direct,
        indirect_diffuse=opt("indirect_diffuse"),
        indirect_specular=opt("indirect_specular"),
        volume_radiance=opt("volume_radiance"),
        sss_radiance=opt("sss_radiance"),
        footage_rgb=opt("footage_rgb"),
        footage_alpha=opt("footage_alpha"),
        gates=gates,
        projector=matcher.projector,
        mode=mode_id if mode_id is not None else "forward",
        y_obs_already_filtered=bool(sample.get("y_obs_already_filtered", False)),
        compute_telemetry=False,
    )
    gates["open"] = open_share(opt("depth"))
    gates["nothing"] = nothing_drawn(
        l_init,
        opt("depth"),
        gates=gates,
        mode=mode_id if mode_id is not None else "forward",
        footage_rgb=opt("footage_rgb"),
        footage_alpha=opt("footage_alpha"),
    )
    cond_phys = pack_conditioning_tensors(
        LogRadianceCodec.encode(l_init),
        indirect_diffuse=opt("indirect_diffuse"),
        indirect_specular=opt("indirect_specular"),
        volume_radiance=opt("volume_radiance"),
        sss_radiance=opt("sss_radiance"),
        albedo=opt("albedo"),
        normals_cam=opt("normals_cam"),
        depth=opt("depth"),
        pbr=opt("pbr"),
        disocclusion=opt("disocclusion"),
        gates=gates,
    )
    return l_init, target, cond_phys, gates


def _safe_optimizer_step(
    parameters: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    grad_clip: float,
    scaler: Any | None = None,
) -> bool:
    """Clip gradients and step optimizer only when total gradient norm is finite.

    Prevents transient NaN/Inf gradients (e.g. extreme sunlit HDR spikes on CUDA) from
    permanently corrupting model or EMA weights.
    """
    params = [p for p in parameters if p.grad is not None]
    if not params:
        optimizer.zero_grad(set_to_none=True)
        return False
    if scaler is not None:
        scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip)
    if not bool(torch.isfinite(grad_norm).item()):
        if scaler is not None:
            scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return False
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return True


def _update_ema(
    ema_model: torch.nn.Module, model: torch.nn.Module, decay: float, step: int
) -> None:
    eff_decay = min(float(decay), (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        ema_params = [p.data for p in ema_model.parameters()]
        src_params = [p.data for p in model.parameters()]
        if ema_params and hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(ema_params, src_params, 1.0 - eff_decay)
        else:
            for p_ema, p in zip(ema_params, src_params):
                p_ema.mul_(eff_decay).add_(p, alpha=1.0 - eff_decay)


def _prepare_val_cache(
    matcher: GlintFlowMatcher,
    val_sequences: list[list[dict[str, Any]]],
    device: torch.device,
) -> dict[str, Any]:
    """Pre-collate and pre-prepare static validation sequences on `device` once."""
    nb = device.type == "cuda"
    # Check if all validation sequences share uniform frame count, spatial shape, and target role -> batch!
    can_batch = len(val_sequences) > 1 and all(len(s) > 0 for s in val_sequences)
    if can_batch:
        n_f = len(val_sequences[0])
        hw0 = tuple(val_sequences[0][0]["direct_radiance"].shape[-2:])
        obs0 = bool(val_sequences[0][0].get("y_obs_already_filtered", False))
        for sq in val_sequences:
            if len(sq) != n_f:
                can_batch = False
                break
            for fr in sq:
                if (
                    tuple(fr["direct_radiance"].shape[-2:]) != hw0
                    or bool(fr.get("y_obs_already_filtered", False)) != obs0
                    or str(fr.get("role") or "target").lower() == "anchor"
                    or fr.get("direct_radiance").shape[0] != 1
                ):
                    can_batch = False
                    break
            if not can_batch:
                break

    if can_batch:
        n_f = len(val_sequences[0])
        batched_frames: list[dict[str, Any]] = []
        last_prec = None
        last_aniso = None
        last_gates = None
        for t_idx in range(n_f):
            batch = collate_frame_batch([sq[t_idx] for sq in val_sequences])
            prec_t = batch.get("precision")
            aniso_t = batch.get("anisotropy")
            cached_g = (
                last_gates
                if (last_gates is not None and prec_t is last_prec and aniso_t is last_aniso)
                else None
            )
            l_init, target, cond_phys, gates = _prepare_step_inputs(
                matcher, batch, device, cached_gates=cached_g, non_blocking=nb, allow_sync=True
            )
            last_prec, last_aniso, last_gates = prec_t, aniso_t, gates
            batched_frames.append(
                {
                    "l_init": l_init,
                    "target": target,
                    "cond_phys": cond_phys,
                    "gates": gates,
                    "motion_dev": (
                        batch["motion_bwd"].to(device, non_blocking=nb)
                        if batch.get("motion_bwd") is not None
                        else None
                    ),
                    "disocc_dev": (
                        batch["disocclusion"].to(device, non_blocking=nb)
                        if batch.get("disocclusion") is not None
                        else None
                    ),
                    "footage_dev": _observation_held(matcher, batch, device, gates, non_blocking=nb),
                    "mode_dev": batch["mode_id"].to(device, non_blocking=nb),
                    "canon_dev": (
                        batch["canonical_xyz"].to(device, non_blocking=nb)
                        if batch.get("canonical_xyz") is not None
                        else None
                    ),
                    "ent_dev": (
                        batch["entity_id"].to(device, non_blocking=nb)
                        if batch.get("entity_id") is not None
                        else None
                    ),
                    "refs_dev": _transfer_paired_refs(batch.get("paired_refs"), device, non_blocking=nb),
                    "continuities": batch.get("continuities") or [batch.get("continuity", "continuous")] * l_init.shape[0],
                    "obs_filtered": bool(batch.get("y_obs_already_filtered", False)),
                }
            )
        return {"batched": True, "frames": batched_frames}

    # Heterogeneous fallback: pre-prepare per sequence.
    prepared_seqs: list[list[dict[str, Any]]] = []
    for seq in val_sequences:
        p_seq: list[dict[str, Any]] = []
        last_prec = None
        last_aniso = None
        last_gates = None
        for sample in seq:
            prec_t = sample.get("precision")
            aniso_t = sample.get("anisotropy")
            cached_g = (
                last_gates
                if (last_gates is not None and prec_t is last_prec and aniso_t is last_aniso)
                else None
            )
            l_init, target, cond_phys, gates = _prepare_step_inputs(
                matcher, sample, device, cached_gates=cached_g, non_blocking=nb, allow_sync=True
            )
            last_prec, last_aniso, last_gates = prec_t, aniso_t, gates
            p_seq.append(
                {
                    "l_init": l_init,
                    "target": target,
                    "cond_phys": cond_phys,
                    "gates": gates,
                    "motion_dev": (
                        sample["motion_bwd"].to(device, non_blocking=nb)
                        if sample.get("motion_bwd") is not None
                        else None
                    ),
                    "disocc_dev": (
                        sample["disocclusion"].to(device, non_blocking=nb)
                        if sample.get("disocclusion") is not None
                        else None
                    ),
                    "footage_dev": _observation_held(matcher, sample, device, gates, non_blocking=nb),
                    "mode_dev": sample["mode_id"].to(device, non_blocking=nb),
                    "canon_dev": (
                        sample["canonical_xyz"].to(device, non_blocking=nb)
                        if sample.get("canonical_xyz") is not None
                        else None
                    ),
                    "ent_dev": (
                        sample["entity_id"].to(device, non_blocking=nb)
                        if sample.get("entity_id") is not None
                        else None
                    ),
                    "refs_dev": _transfer_paired_refs(sample.get("paired_refs"), device, non_blocking=nb),
                    "continuity": sample.get("continuity"),
                    "role": str(sample.get("role") or "target").lower(),
                    "obs_filtered": bool(sample.get("y_obs_already_filtered", False)),
                }
            )
        prepared_seqs.append(p_seq)
    return {"batched": False, "seqs": prepared_seqs}


def _add_to_normal(
    normal: torch.Tensor,
    change: torch.Tensor,
    wanted: torch.Tensor,
    active: torch.Tensor,
    share: torch.Tensor | None,
) -> None:
    """Add each frame's part of the least squares of `wanted ~ (a (1 - s) + b s) change`."""
    over = (1, 2, 3)
    weight = active.to(torch.float64) / (active.sum(dim=over, keepdim=True).clamp(min=1) * change.shape[1])
    size = (change.double().square() * weight).sum(dim=over)
    along = (change.double() * wanted.double() * weight).sum(dim=over)
    s = torch.zeros_like(size) if share is None else share.double().flatten().expand_as(size)
    basis = torch.stack([1.0 - s, s])
    normal[:, :2] += ((basis * size) @ basis.T).to(normal.device)
    normal[:, 2] += (basis @ along).to(normal.device)


def trust_in(normal: torch.Tensor) -> tuple[float, float]:
    """How much of the net's change to serve, `GlintConfig.trust`: the least squares, each in [0, 1].

    `(0, 0)` is the engine's own picture and `(1, 1)` the net's as it is. Both are among what is
    chosen from, so on the scenes this is solved on the square of the log light that is off is no
    more than of either. The square is convex: its least in the box is where its slope is none,
    or on an edge.
    """
    h, r = normal[:, :2].cpu(), normal[:, 2].cpu()

    def cost(at: torch.Tensor) -> float:
        return float(at @ h @ at - 2.0 * at @ r)

    # A little of the net's own trust, so that a kind of frame nobody scored keeps it.
    ridge = 1e-6 * max(float(h.trace()), 1e-30)
    h = h + ridge * torch.eye(2, dtype=h.dtype)
    r = r + ridge
    tried = [torch.linalg.solve(h, r)]
    for held in (0, 1):
        other = 1 - held
        for value in (0.0, 1.0):
            at = torch.zeros(2, dtype=h.dtype)
            at[held] = value
            at[other] = ((r[other] - h[other, held] * value) / h[other, other]).clamp(0.0, 1.0)
            tried.append(at)
    best = min((at for at in tried if bool(((at >= 0.0) & (at <= 1.0)).all())), key=cost)
    return float(best[0]), float(best[1])


@torch.no_grad()
def evaluate_matcher(
    matcher: GlintFlowMatcher,
    val_sequences: list[list[dict[str, Any]]],
    device: torch.device,
    *,
    nfe_steps: int = 2,
    eval_seed: int = 12345,
    use_amp: bool = False,
    prepared_cache: dict[str, Any] | None = None,
    seen: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None,
    shared: bool = False,
    normal: torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate `matcher` on a fixed validation suite against `L_init` baseline.

    When `shared`, each process of the group is given its part of the suite, all call this at the
    same time, and each is told the score of the whole.

    To `normal`, `[2, 3]` in FP64, are added the normal equations `trust_in` solves.

    `seen` is handed each frame's engine picture, model's picture and target, `[B,3,H,W]`.

    Uses deterministic seeded Lagrangian noise transport across continuous frames so
    validation metrics are reproducible and match streaming inference behavior.
    Automatically batches uniform validation sequences and reuses `prepared_cache` when provided.
    """
    matcher.eval()
    mse_init = 0.0
    mse_pred = 0.0
    max_obs_err = 0.0
    rel_hdr_ewa_err = 0.0
    off_init = off_pred = light = 0.0
    count = 0

    cache = (
        prepared_cache
        if (prepared_cache is not None and "batched" in prepared_cache)
        else _prepare_val_cache(matcher, val_sequences, device)
    )
    if prepared_cache is not None and "batched" not in prepared_cache:
        prepared_cache.update(cache)

    amp_active = bool(use_amp) and (device.type == "cuda")

    if cache["batched"]:
        prev_mem = None
        prev_raw_noise: tuple[torch.Tensor, torch.Tensor] | None = None
        gen = torch.Generator(device=device).manual_seed(int(eval_seed))
        for frame in cache["frames"]:
            cont_list: list[str] = frame["continuities"]
            if all(c in ("cut", "seek") for c in cont_list):
                prev_mem = None
                prev_raw_noise = None
            elif prev_mem is not None and any(c in ("cut", "seek") for c in cont_list):
                keep_m = torch.tensor(
                    [0.0 if c in ("cut", "seek") else 1.0 for c in cont_list],
                    device=device,
                    dtype=prev_mem.dtype,
                ).view(-1, 1, 1, 1)
                prev_mem = prev_mem * keep_m
                if prev_raw_noise is not None:
                    prev_raw_noise = (prev_raw_noise[0] * keep_m, prev_raw_noise[1] * keep_m)

            l_init = frame["l_init"]
            target = frame["target"]
            gates = frame["gates"]
            motion_dev = frame["motion_dev"]
            disocc_dev = frame["disocc_dev"]
            if prev_mem is not None and tuple(prev_mem.shape[-2:]) == tuple(l_init.shape[-2:]):
                prev_mem = warp_feature_backward(prev_mem, motion_dev, disocc_dev)
            else:
                prev_mem = None
            warped_noise = None
            if prev_raw_noise is not None and tuple(prev_raw_noise[0].shape) == tuple(l_init.shape):
                warped_noise = (
                    warp_unit_noise_backward(prev_raw_noise[0], motion_dev, disocc_dev, generator=gen),
                    warp_unit_noise_backward(prev_raw_noise[1], motion_dev, disocc_dev, generator=gen),
                )
            footage_dev = frame["footage_dev"]
            obs_filtered = bool(frame["obs_filtered"])
            pred, next_mem, next_raw_noise = matcher.sample_ode(
                l_init,
                frame["cond_phys"],
                gates,
                frame["mode_dev"],
                prev_mem=prev_mem,
                canonical_xyz=frame["canon_dev"],
                entity_id=frame["ent_dev"],
                paired_refs=frame["refs_dev"],
                steps=nfe_steps,
                y_obs_linear=footage_dev,
                y_obs_already_filtered=obs_filtered,
                raw_noise_pair=warped_noise,
                generator=gen,
                return_raw_noise=True,
                use_amp=amp_active,
            )
            prev_mem = next_mem
            prev_raw_noise = next_raw_noise
            if seen is not None:
                seen(l_init, pred, target)

            u_tgt = LogRadianceCodec.encode(target)
            u_init = LogRadianceCodec.encode(l_init)
            u_pred = LogRadianceCodec.encode(pred)
            active = (gates["m_obs"] + gates["w_hi_free"]) > 0.05
            if normal is not None:
                _add_to_normal(normal, u_pred - u_init, u_tgt - u_init, active, gates.get("open"))
            hard_lock = gates["hard_lock"]
            if bool(hard_lock.any()):
                obs_diff = (pred - l_init).abs()[hard_lock.expand_as(pred)].max().item()
                max_obs_err = max(max_obs_err, float(obs_diff))

            sub_hard = gates["hard_obs"] & gates["sub_nyquist"]
            has_sub = footage_dev is not None and gates["has_sub_nyquist"] and bool(sub_hard.any())
            pred_low = None
            ref_low = None
            if has_sub:
                pred_low = matcher.projector.apply_ewa(pred, gates["ewa_weights"], gates["gather_indices"])
                ref_low = (
                    footage_dev
                    if obs_filtered
                    else matcher.projector.apply_ewa(
                        footage_dev, gates["ewa_weights"], gates["gather_indices"]
                    )
                )

            on = active.expand_as(target)
            off_init += float((l_init - target).abs()[on].sum().item())
            off_pred += float((pred - target).abs()[on].sum().item())
            light += float(target[on].sum().item())
            b_val = l_init.shape[0]
            for bi in range(b_val):
                act_i = active[bi : bi + 1]
                if bool(act_i.any()):
                    a3 = act_i.expand_as(u_tgt[bi : bi + 1])
                    mse_init += float(((u_init[bi : bi + 1] - u_tgt[bi : bi + 1])[a3] ** 2).mean().item())
                    mse_pred += float(((u_pred[bi : bi + 1] - u_tgt[bi : bi + 1])[a3] ** 2).mean().item())
                if has_sub and pred_low is not None and ref_low is not None:
                    sh_i = sub_hard[bi : bi + 1]
                    if bool(sh_i.any()):
                        sub3 = sh_i.expand_as(pred_low[bi : bi + 1])
                        err = (
                            (pred_low[bi : bi + 1] - ref_low[bi : bi + 1]).abs()
                            / (1.0 + ref_low[bi : bi + 1].abs())
                        )[sub3].mean().item()
                        rel_hdr_ewa_err += float(err)
                count += 1
    else:
        for seq_idx, seq in enumerate(cache["seqs"]):
            prev_mem = None
            prev_raw_noise = None
            gen = torch.Generator(device=device).manual_seed(int(eval_seed) + seq_idx)
            for frame in seq:
                if frame["continuity"] in ("cut", "seek"):
                    prev_mem = None
                    prev_raw_noise = None
                l_init = frame["l_init"]
                target = frame["target"]
                gates = frame["gates"]
                motion_dev = frame["motion_dev"]
                disocc_dev = frame["disocc_dev"]
                if prev_mem is not None and tuple(prev_mem.shape[-2:]) == tuple(l_init.shape[-2:]):
                    prev_mem = warp_feature_backward(prev_mem, motion_dev, disocc_dev)
                else:
                    prev_mem = None
                warped_noise = None
                if prev_raw_noise is not None and tuple(prev_raw_noise[0].shape) == tuple(l_init.shape):
                    warped_noise = (
                        warp_unit_noise_backward(prev_raw_noise[0], motion_dev, disocc_dev, generator=gen),
                        warp_unit_noise_backward(prev_raw_noise[1], motion_dev, disocc_dev, generator=gen),
                    )
                footage_dev = frame["footage_dev"]
                obs_filtered = bool(frame["obs_filtered"])
                pred, next_mem, next_raw_noise = matcher.sample_ode(
                    l_init,
                    frame["cond_phys"],
                    gates,
                    frame["mode_dev"],
                    prev_mem=prev_mem,
                    canonical_xyz=frame["canon_dev"],
                    entity_id=frame["ent_dev"],
                    paired_refs=frame["refs_dev"],
                    steps=nfe_steps,
                    y_obs_linear=footage_dev,
                    y_obs_already_filtered=obs_filtered,
                    raw_noise_pair=warped_noise,
                    generator=gen,
                    return_raw_noise=True,
                    use_amp=amp_active,
                )
                prev_mem = next_mem
                prev_raw_noise = next_raw_noise
                if frame["role"] == "anchor":
                    continue
                if seen is not None:
                    seen(l_init, pred, target)
                u_tgt = LogRadianceCodec.encode(target)
                u_init = LogRadianceCodec.encode(l_init)
                u_pred = LogRadianceCodec.encode(pred)
                active = (gates["m_obs"] + gates["w_hi_free"]) > 0.05
                if normal is not None:
                    _add_to_normal(normal, u_pred - u_init, u_tgt - u_init, active, gates.get("open"))
                if bool(active.any()):
                    active3 = active.expand_as(u_tgt)
                    mse_init += float(((u_init - u_tgt)[active3] ** 2).mean().item())
                    mse_pred += float(((u_pred - u_tgt)[active3] ** 2).mean().item())
                    off_init += float((l_init - target).abs()[active3].sum().item())
                    off_pred += float((pred - target).abs()[active3].sum().item())
                    light += float(target[active3].sum().item())
                hard_lock = gates["hard_lock"]
                if bool(hard_lock.any()):
                    obs_diff = (pred - l_init).abs()[hard_lock.expand_as(pred)].max().item()
                    max_obs_err = max(max_obs_err, float(obs_diff))
                sub_hard = gates["hard_obs"] & gates["sub_nyquist"]
                if footage_dev is not None and gates["has_sub_nyquist"] and bool(sub_hard.any()):
                    pred_low = matcher.projector.apply_ewa(pred, gates["ewa_weights"], gates["gather_indices"])
                    ref_low = (
                        footage_dev
                        if obs_filtered
                        else matcher.projector.apply_ewa(
                            footage_dev, gates["ewa_weights"], gates["gather_indices"]
                        )
                    )
                    sub3 = sub_hard.expand_as(pred_low)
                    err = ((pred_low - ref_low).abs() / (1.0 + ref_low.abs()))[sub3].mean().item()
                    rel_hdr_ewa_err += float(err)
                count += 1

    if shared:
        sums = torch.tensor(
            [mse_init, mse_pred, rel_hdr_ewa_err, off_init, off_pred, light, float(count)],
            device=device,
            dtype=torch.float64,
        )
        most = torch.tensor(max_obs_err, device=device, dtype=torch.float64)
        torch.distributed.all_reduce(sums)
        if normal is not None:
            whole = normal.to(device)
            torch.distributed.all_reduce(whole)
            normal.copy_(whole)
        torch.distributed.all_reduce(most, op=torch.distributed.ReduceOp.MAX)
        mse_init, mse_pred, rel_hdr_ewa_err, off_init, off_pred, light, count = sums.tolist()
        max_obs_err = float(most.item())

    denom = max(1, count)
    avg_init = mse_init / denom
    avg_pred = mse_pred / denom
    gain_pct = 100.0 * (avg_init - avg_pred) / max(avg_init, 1e-12)
    return {
        "val_log_mse_init": avg_init,
        "val_log_mse_pred": avg_pred,
        "val_improvement_pct": gain_pct,
        # How far from the target the engine's own picture and the model's are, as a share of its light.
        "val_engine_err_pct": 100.0 * off_init / max(light, 1e-12),
        "val_model_err_pct": 100.0 * off_pred / max(light, 1e-12),
        "val_max_obs_err": max_obs_err,
        "val_subnyquist_rel_hdr_err": rel_hdr_ewa_err / denom,
    }


def held_back(files: int) -> int:
    """How many of so many Kerf files are not trained on but scored, the last ones."""
    # Of many files, enough to hold each kind of scene: a net can better rooms and spoil what stands
    # under a sky, and three rooms do not say so.
    return max(1, min(3, files // 5), min(8, files // 25)) if files >= 2 else 0


def _split_kpb2_train_val(
    kpb2_paths: list[str | Path],
    val_kpb2_paths: list[str | Path] | None,
    max_cache_bytes: int = 0,
) -> tuple[Kpb2SequenceDataset, list[list[dict[str, Any]]], list[int] | None, list[str]]:
    """Build strictly disjoint train/val `.kpb2` sets (zero file or frame leakage)."""
    warnings_out: list[str] = []
    paths = [Path(p) for p in kpb2_paths]
    if val_kpb2_paths:
        train_ds = Kpb2SequenceDataset(paths, max_cache_bytes=max_cache_bytes)
        val_ds = Kpb2SequenceDataset(list(val_kpb2_paths))
        val_seqs = [val_ds[i] for i in range(min(3, len(val_ds)))]
        return train_ds, val_seqs, None, warnings_out

    if len(paths) >= 2:
        n_val = held_back(len(paths))
        train_ds = Kpb2SequenceDataset(paths[:-n_val], max_cache_bytes=max_cache_bytes)
        val_ds = Kpb2SequenceDataset(paths[-n_val:])
        val_seqs = [val_ds[i] for i in range(len(val_ds))]
        return train_ds, val_seqs, None, warnings_out

    # Single .kpb2 file: hold out tail target frame(s) so validation stays strictly disjoint and non-anchor.
    full_ds = Kpb2SequenceDataset(paths)
    n_frames = full_ds.num_frames(0)
    target_idxs = full_ds.target_frame_indices(0)
    if n_frames >= 3 and len(target_idxs) >= 2:
        n_val_targets = max(1, len(target_idxs) // 5)
        val_idxs = target_idxs[-n_val_targets:]
        val_set = set(val_idxs)
        train_frame_slice = [t for t in range(n_frames) if t not in val_set]
        val_seq = [full_ds.get_frame(0, t) for t in val_idxs]
        return full_ds, [val_seq], train_frame_slice, warnings_out

    warnings_out.append(
        "Only one short .kpb2 file (< 3 frames) was supplied; validation overlaps training data."
    )
    return full_ds, [full_ds[0]], None, warnings_out


def _split_image_train_val(
    image_paths: list[str | Path],
    val_image_paths: list[str | Path] | None,
    *,
    height: int,
    width: int,
    seq_frames: int,
    projector: MetricNyquistOrthogonalProjector,
    hdr_sampling_weight: float,
    seed: int,
    n_val_seqs: int,
    train_seed: int | None = None,
    max_cache_bytes: int = 4 * 1024 * 1024 * 1024,
    val_share: slice = slice(None),
) -> tuple[RealHdrSelfSupervisedDataset | None, list[list[dict[str, Any]]], dict[str, int], list[str]]:
    """Build strictly disjoint stratified HDR/SDR train & val sets for RealHdrSelfSupervisedDataset."""
    warnings_out: list[str] = []
    hdr_files, sdr_files = discover_image_files(list(image_paths), filter_decodable=True)
    if not hdr_files and not sdr_files:
        warnings_out.append(
            "No decodable HDR/SDR images found under supplied `image_paths`; falling back to synthetic/other data."
        )
        return None, [], {"train_hdr": 0, "train_sdr": 0, "val_files": 0}, warnings_out

    def _interleave_paths(a: list[Path], b: list[Path]) -> list[Path]:
        out: list[Path] = []
        n = max(len(a), len(b))
        for i in range(n):
            if i < len(a):
                out.append(a[i])
            if i < len(b):
                out.append(b[i])
        return out

    if val_image_paths:
        val_hdr, val_sdr = discover_image_files(list(val_image_paths), filter_decodable=True)
        train_files = hdr_files + sdr_files
        val_files = _interleave_paths(val_hdr, val_sdr)
    else:
        train_hdr: list[Path] = []
        val_hdr_split: list[Path] = []
        train_sdr: list[Path] = []
        val_sdr_split: list[Path] = []
        if len(hdr_files) >= 2:
            nv = max(1, min(8, len(hdr_files) // 10))
            train_hdr, val_hdr_split = hdr_files[:-nv], hdr_files[-nv:]
        else:
            train_hdr = list(hdr_files)
        if len(sdr_files) >= 2:
            nv = max(1, min(8, len(sdr_files) // 10))
            train_sdr, val_sdr_split = sdr_files[:-nv], sdr_files[-nv:]
        else:
            train_sdr = list(sdr_files)

        train_files = train_hdr + train_sdr
        val_files = _interleave_paths(val_hdr_split, val_sdr_split)
        if not val_files:
            # Handle 2 total files (1 HDR + 1 SDR) or single-file folder cleanly.
            if len(train_files) >= 2:
                val_files = [train_files[-1]]
                train_files = train_files[:-1]
            else:
                val_files = list(train_files)
                warnings_out.append(
                    "Only one image file was supplied; validation uses separate crops/seeds from the same image."
                )

    train_ds = RealHdrSelfSupervisedDataset(
        train_files,
        height=height,
        width=width,
        seq_frames=seq_frames,
        projector=projector,
        hdr_sampling_weight=hdr_sampling_weight,
        seed=seed if train_seed is None else int(train_seed),
        deterministic=False,
        max_cache_bytes=max_cache_bytes,
    )
    val_ds = RealHdrSelfSupervisedDataset(
        val_files,
        height=height,
        width=width,
        seq_frames=seq_frames,
        projector=projector,
        hdr_sampling_weight=1.0,
        seed=9000 + seed,
        deterministic=True,
        max_cache_bytes=min(max_cache_bytes, 512 * 1024 * 1024),
    )
    val_count = max(1, min(int(n_val_seqs), max(len(val_ds), 2)))
    val_seqs = [val_ds.sample_sequence(i) for i in range(val_count)[val_share]]
    stats = {
        "train_hdr": train_ds.num_hdr_files,
        "train_sdr": train_ds.num_sdr_files,
        "val_files": len(val_files),
    }
    return train_ds, val_seqs, stats, warnings_out


_ARCH_COMPAT_FIELDS: tuple[str, ...] = (
    "base_dim",
    "depth",
    "mem_dim",
    "ref_dim",
    "fno_modes",
    "use_fno_bottleneck",
    "use_canonical_ref_fusion",
    "residual_x1_param",
)


def _check_checkpoint_arch_compat(
    target_cfg: GlintConfig,
    ckpt_cfg_dict: dict[str, Any],
    ckpt_path: Path,
) -> None:
    target_dict = target_cfg.to_dict()
    mismatches: list[str] = []
    for key in _ARCH_COMPAT_FIELDS:
        if key in ckpt_cfg_dict and ckpt_cfg_dict[key] != target_dict[key]:
            mismatches.append(f"{key}: ckpt={ckpt_cfg_dict[key]!r} != target={target_dict[key]!r}")
    if mismatches:
        raise ValueError(
            f"Checkpoint `{ckpt_path}` architecture does not match target preset: "
            + ", ".join(mismatches)
        )


def _checkpoint_config(checkpoint_path: str | Path) -> GlintConfig:
    """What a `.kmdl` or `.pt` checkpoint says it is."""
    p = Path(checkpoint_path)
    if not p.is_file():
        raise FileNotFoundError(f"init_checkpoint not found: `{p}`")
    if p.suffix.lower() == ".kmdl":
        return load_glint_from_kmdl(p)[0]
    payload = torch.load(p, map_location="cpu", weights_only=True)
    said = payload.get("config") if isinstance(payload, dict) else None
    if not isinstance(said, dict):
        raise ValueError(f"Checkpoint `{p}` does not say its size: give it as `--preset`")
    return GlintConfig.from_dict(said)


def _load_init_checkpoint(
    matcher: GlintFlowMatcher,
    checkpoint_path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    """Load pretrained weights from a `.kmdl` capsule or `.pt` PyTorch checkpoint for fine-tuning."""
    p = Path(checkpoint_path)
    if not p.is_file():
        raise FileNotFoundError(f"init_checkpoint not found: `{p}`")

    if p.suffix.lower() == ".kmdl":
        cfg_ckpt, sd_ckpt, manifest = load_glint_from_kmdl(p, device=device)
        _check_checkpoint_arch_compat(matcher.cfg, cfg_ckpt.to_dict(), p)
        matcher.net.load_state_dict(sd_ckpt, strict=True)
        return {
            "path": str(p),
            "format": "kmdl",
            "version": str(manifest.get("version", "")),
            "tensors": len(sd_ckpt),
        }

    try:
        payload = torch.load(p, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(p, map_location=device)
    if isinstance(payload, dict) and "state_dict" in payload:
        if isinstance(payload.get("config"), dict):
            _check_checkpoint_arch_compat(matcher.cfg, payload["config"], p)
        sd_ckpt = payload["state_dict"]
        ckpt_ver = str(payload.get("version", ""))
    elif isinstance(payload, dict):
        sd_ckpt = payload
        ckpt_ver = ""
    else:
        raise ValueError(f"Unsupported checkpoint payload type `{type(payload).__name__}` in `{p}`")
    matcher.net.load_state_dict(sd_ckpt, strict=True)
    return {
        "path": str(p),
        "format": "pt",
        "version": ckpt_ver,
        "tensors": len(sd_ckpt),
    }


def train_glint(
    tcfg: TrainConfig,
    *,
    kpb2_paths: list[str | Path] | None = None,
    val_kpb2_paths: list[str | Path] | None = None,
    image_paths: list[str | Path] | None = None,
    val_image_paths: list[str | Path] | None = None,
    hdr_sampling_weight: float = 3.0,
    kpb2_mix_ratio: float = 0.5,
) -> tuple[GlintFlowMatcher, dict[str, Any]]:
    """Run the full 3-stage GLINT 0002 curriculum (Stage 1 -> Stage 2 -> Stage 3 ReFlow).

    Accepts `.kpb2` bundles (`kpb2_paths`), real HDR/EXR/PNG/JPG folders (`image_paths`),
    or both simultaneously (mixing batches by `kpb2_mix_ratio`), with automatic disjoint
    train/val splits, optional pretrained `.kmdl`/`.pt` checkpoint resume (`tcfg.init_checkpoint`),
    GPU batched data synthesis + async prefetcher, `channels_last` + `torch.compile`, native
    multi-GPU NCCL DDP (`tcfg.ddp=True`), and fallback to procedural HDR sequences.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if tcfg.ddp else 1
    ddp_active = bool(tcfg.ddp) and world_size > 1 and torch.distributed.is_available()
    rank = 0
    local_rank = 0
    owns_pg = False

    if ddp_active:
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        _ensure_writable_torch_caches(local_rank=local_rank, ddp_active=True)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        if not torch.distributed.is_initialized():
            backend = "nccl" if device.type == "cuda" else "gloo"
            if device.type == "cuda":
                try:
                    torch.distributed.init_process_group(backend=backend, device_id=device)
                except TypeError:
                    torch.distributed.init_process_group(backend=backend)
            else:
                torch.distributed.init_process_group(backend=backend)
            owns_pg = True
    else:
        device = torch.device(tcfg.device)
        if device.type == "cuda":
            _ensure_writable_torch_caches(local_rank=None, ddp_active=False)

    is_main = rank == 0
    nb_cuda = device.type == "cuda"

    def _say(what: str) -> None:
        """What is being done, where a run would else be silent for long enough to seem stuck."""
        if is_main and tcfg.log_every > 0:
            print(f"[GLINT {GLINT_MODEL_VERSION} {tcfg.preset or 'research'}] {what}", flush=True)

    grad_accum = max(1, int(tcfg.grad_accum_steps))
    ddp_net: Any | None = None

    try:
        # Identical initial weights across ranks before DDP; distinct data RNG per rank below.
        torch.manual_seed(tcfg.seed)
        if nb_cuda:
            torch.cuda.manual_seed(tcfg.seed)
            torch.cuda.reset_peak_memory_stats(device)

        if tcfg.preset is None and tcfg.init_checkpoint:
            # How far it was trusted is found again, once it is trained further.
            mcfg = replace(_checkpoint_config(tcfg.init_checkpoint), trust=(1.0, 1.0))
        else:
            mcfg = GlintConfig.preset(tcfg.preset or "research")
        tcfg = replace(tcfg, preset=tcfg.preset or f"{mcfg.base_dim}x{mcfg.depth}")
        matcher = GlintFlowMatcher(mcfg).to(device)
        init_info: dict[str, Any] | None = None
        if tcfg.init_checkpoint:
            init_info = _load_init_checkpoint(matcher, tcfg.init_checkpoint, device)

        use_channels_last = bool(tcfg.channels_last) and nb_cuda
        if use_channels_last:
            apply_channels_last_4d(matcher.net)

        # Keep EMA on unwrapped, uncompiled weights (channels_last on CUDA for fast eval).
        ema_matcher = copy.deepcopy(matcher).to(device)
        if use_channels_last:
            apply_channels_last_4d(ema_matcher.net)

        warnings_list: list[str] = []
        raw_net = matcher.net
        amp_active = bool(tcfg.use_amp) and nb_cuda
        compiled_active = False
        if bool(tcfg.use_compile) and nb_cuda:
            allow_compile, compile_reason = _should_enable_inductor_compile(device)
            if allow_compile:
                try:
                    # Avoid Inductor SubprocPool fork-after-CUDA/NCCL/threads & low-vCPU thrash.
                    if ddp_active or (os.cpu_count() or 4) <= 4:
                        try:
                            import torch._inductor.config as inductor_cfg

                            inductor_cfg.compile_threads = 1
                        except Exception:
                            pass
                    raw_net.compile_subgraphs(mode="default")
                    matcher._texture_loss_fn = torch.compile(matcher._texture_loss_fn, mode="default")
                    compiled_active = True
                except Exception as err:
                    raw_net.disable_compile()
                    warnings_list.append(f"torch.compile unavailable ({err}); falling back to eager CUDA.")
            else:
                warnings_list.append(f"Skipping torch.compile: {compile_reason}.")
                if is_main and tcfg.log_every > 0:
                    print(
                        f"[GLINT {GLINT_MODEL_VERSION} {tcfg.preset}] Skipping torch.compile: {compile_reason}",
                        flush=True,
                    )

        if ddp_active:
            from torch.nn.parallel import DistributedDataParallel as DDP

            ddp_kwargs: dict[str, Any] = {
                "gradient_as_bucket_view": True,
                "find_unused_parameters": False,
            }
            if nb_cuda:
                ddp_kwargs["device_ids"] = [local_rank]
                ddp_kwargs["output_device"] = local_rank
            ddp_net = DDP(raw_net, **ddp_kwargs)
            # Skip FP16 comm compression while FP16 GradScaler is active: scaled gradients
            # (initial scale 65536 > FP16 max 65504) can overflow to inf during all-reduce.
            if nb_cuda and not amp_active:
                try:
                    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as comm_hooks

                    ddp_net.register_comm_hook(state=None, hook=comm_hooks.fp16_compress_hook)
                except Exception:
                    pass
            matcher.net = ddp_net

        # Distinct per-rank PyTorch RNG AFTER model init so stochastic noise / time sampling differ per rank!
        if ddp_active:
            torch.manual_seed(int(tcfg.seed) + rank * 7919)
            if nb_cuda:
                torch.cuda.manual_seed(int(tcfg.seed) + rank * 7919)

        optimizer: torch.optim.Optimizer | None = None
        if nb_cuda:
            try:
                optimizer = torch.optim.AdamW(
                    raw_net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay, fused=True
                )
            except (RuntimeError, TypeError):
                optimizer = None
        if optimizer is None:
            try:
                optimizer = torch.optim.AdamW(
                    raw_net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay, foreach=True
                )
            except (RuntimeError, TypeError):
                optimizer = torch.optim.AdamW(
                    raw_net.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
                )

        scaler = torch.amp.GradScaler("cuda", enabled=amp_active) if amp_active else None

        total_steps = max(1, tcfg.stage1_steps + tcfg.stage2_steps + tcfg.stage3_steps)
        warmup = max(0, min(int(tcfg.warmup_steps), total_steps - 1))
        if tcfg.cosine_lr or warmup > 0:
            eta_min_ratio = 0.05

            def _lr_lambda(step_idx: int) -> float:
                if warmup > 0 and step_idx < warmup:
                    return float(step_idx + 1) / float(warmup)
                if not tcfg.cosine_lr:
                    return 1.0
                denom = max(1, total_steps - warmup)
                progress = min(1.0, float(step_idx - warmup) / float(denom))
                return eta_min_ratio + 0.5 * (1.0 - eta_min_ratio) * (1.0 + math.cos(math.pi * progress))

            scheduler: Any | None = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        else:
            scheduler = None

        train_frame_slice: list[int] | None = None
        kpb2_dataset: Kpb2SequenceDataset | None = None
        img_dataset: RealHdrSelfSupervisedDataset | None = None
        # What is scored is shared out: were it all one GPU's, the rest would stand idle meanwhile.
        share = slice(rank, None, world_size) if ddp_active else slice(None)
        val_seqs: list[list[dict[str, Any]]] = []
        img_stats = {"train_hdr": 0, "train_sdr": 0, "val_files": 0}
        cache_bytes = int(max(0.25, float(tcfg.image_cache_gb)) * 1024 * 1024 * 1024)
        rank_data_seed = int(tcfg.seed) + rank * 100_003

        if kpb2_paths:
            kpb2_dataset, kpb2_val_seqs, train_frame_slice, split_warns = _split_kpb2_train_val(
                kpb2_paths, val_kpb2_paths, cache_bytes
            )
            warnings_list.extend(split_warns)
            val_seqs.extend(kpb2_val_seqs[share])

        if image_paths:
            _say("Decoding the pictures to score on...")
            cpu_proj = MetricNyquistOrthogonalProjector(
                radius=mcfg.ewa_radius,
                prior_tau=mcfg.prior_tau,
                strang_fix_ewa=mcfg.strang_fix_ewa,
            )
            img_dataset, img_val_seqs, img_stats, img_warns = _split_image_train_val(
                image_paths,
                val_image_paths,
                height=tcfg.height,
                width=tcfg.width,
                seq_frames=tcfg.seq_frames,
                projector=cpu_proj,
                hdr_sampling_weight=hdr_sampling_weight,
                seed=tcfg.seed,
                train_seed=rank_data_seed,
                n_val_seqs=12 if nb_cuda else 2,
                max_cache_bytes=cache_bytes,
                val_share=share,
            )
            warnings_list.extend(img_warns)
            val_seqs.extend(img_val_seqs)

        if kpb2_dataset is None and img_dataset is None:
            val_seqs = [
                make_synthetic_sequence(
                    tcfg.seq_frames,
                    tcfg.height,
                    tcfg.width,
                    seed=9000 + i,
                    device=device,
                    projector=matcher.projector,
                    rich_hdr=tcfg.rich_hdr_data,
                )
                for i in range(3 if tcfg.rich_hdr_data else 2)[share]
            ]

        # Some of what is trained on, scored beside what is held back: how well the net has learned
        # what it is taught, against how well that carries over.
        taught_seqs: list[list[dict[str, Any]]] = []
        curve_out = Path(tcfg.out_kmdl).with_suffix(".curve.jsonl") if tcfg.out_kmdl else None
        draws_curve = tcfg.val_every > 0 and curve_out is not None
        if draws_curve:
            if kpb2_dataset is not None:
                files = len(kpb2_dataset)
                some = min(files, max(3, len(kpb2_val_seqs)))
                taught_seqs += [
                    [kpb2_dataset.get_frame(at, t) for t in train_frame_slice]
                    if train_frame_slice is not None
                    else kpb2_dataset[at]
                    for at in sorted({i * files // some for i in range(some)})[share]
                ]
            if img_dataset is not None and len(img_dataset) > 0:
                taught_seqs += [
                    img_dataset.sample_sequence(i, device="cpu") for i in range(len(img_val_seqs))
                ]
            if kpb2_dataset is None and img_dataset is None:
                taught_seqs = [
                    make_synthetic_sequence(
                        tcfg.seq_frames,
                        tcfg.height,
                        tcfg.width,
                        seed=rank_data_seed + i,
                        device=device,
                        projector=matcher.projector,
                        rich_hdr=tcfg.rich_hdr_data,
                    )
                    for i in range(len(val_seqs))
                ]

        if kpb2_dataset is not None and img_dataset is not None:
            data_source = "kpb2+real_hdr"
        elif kpb2_dataset is not None:
            data_source = "kpb2"
        elif img_dataset is not None:
            data_source = "real_hdr"
        else:
            data_source = "synthetic"

        if kpb2_dataset is None and img_dataset is not None:
            pictures_alone = (
                "Trained on pictures alone: they have no reflected light, normals, depth or materials, "
                "and bounce light only in `harmonize`. Add `.kpb2` files of `kerf posterior dataset` "
                "for the net to learn light."
            )
            warnings_list.append(pictures_alone)
            if is_main and tcfg.log_every > 0:
                print(f"[GLINT {GLINT_MODEL_VERSION} {tcfg.preset}] {pictures_alone}", flush=True)

        # Warm up 4 GiB RAM FP16 image cache in parallel BEFORE step 1 on CUDA (zero step-time disk I/O!).
        cache_warmup_sec = 0.0
        if img_dataset is not None and len(img_dataset) > 0 and nb_cuda:
            _say(f"Decoding {len(img_dataset)} pictures to train on...")
            t_warm0 = time.perf_counter()
            warmed_n = img_dataset.warmup_cache(max_workers=2 if ddp_active else 4)
            cache_warmup_sec = time.perf_counter() - t_warm0
            if is_main and tcfg.log_every > 0:
                print(
                    f"[GLINT {GLINT_MODEL_VERSION} {tcfg.preset}] Warmed RAM FP16 cache "
                    f"({warmed_n} files in {cache_warmup_sec:.1f}s); starting training...",
                    flush=True,
                )

        # Measure FNO spectral mode coverage at the effective training resolution
        # (even-symmetric Neumann mirror extension doubles 1/8-scale FFT length to 2*bh -> bh + 1 rfft bins).
        if val_seqs and val_seqs[0] and val_seqs[0][0].get("direct_radiance") is not None:
            eff_h, eff_w = val_seqs[0][0]["direct_radiance"].shape[-2:]
        else:
            eff_h, eff_w = int(tcfg.height), int(tcfg.width)
        active_fno_y = min(mcfg.fno_modes, max(1, (eff_h // 8) + 1))
        active_fno_x = min(mcfg.fno_modes, max(1, (eff_w // 8) + 1))
        if mcfg.use_fno_bottleneck and (active_fno_y < mcfg.fno_modes or active_fno_x < mcfg.fno_modes):
            min_side = 8 * max(1, mcfg.fno_modes - 1)
            warnings_list.append(
                f"Resolution {eff_h}x{eff_w} activates only ({active_fno_y}, {active_fno_x})/{mcfg.fno_modes} "
                f"SpectralFnoBlock2d modes at 1/8 scale (use >= {min_side}x{min_side} for full FNO coverage)."
            )

        use_gpu_synth = bool(tcfg.gpu_data_synth) and (img_dataset is not None and len(img_dataset) > 0)
        data_gen = torch.Generator().manual_seed(rank_data_seed + 101)
        # The same on each GPU, so that none waits while another has the slower kind of batch.
        kind_gen = torch.Generator().manual_seed(int(tcfg.seed) + 103)
        bs = max(1, int(tcfg.batch_size))
        n_seq_cfg = max(1, int(tcfg.seq_frames))

        def _pick_use_kpb2() -> bool:
            if kpb2_dataset is not None and img_dataset is not None:
                return float(torch.rand((), generator=kind_gen).item()) < float(kpb2_mix_ratio)
            return kpb2_dataset is not None

        def _build_single_frame_jobs(n_steps: int, base_offset: int) -> list[dict[str, Any]]:
            jobs: list[dict[str, Any]] = []
            for m_idx in range(n_steps * grad_accum):
                base_step = base_offset + m_idx
                pick_kpb2 = _pick_use_kpb2()
                if pick_kpb2 and kpb2_dataset is not None and len(kpb2_dataset) > 0:
                    picks: list[tuple[int, int]] = []
                    for _ in range(bs):
                        file_idx = int(torch.randint(0, len(kpb2_dataset), (1,), generator=data_gen).item())
                        t_cands = kpb2_dataset.target_frame_indices(file_idx)
                        if train_frame_slice is not None:
                            allowed_set = set(train_frame_slice)
                            t_cands = [t for t in t_cands if t in allowed_set] or list(train_frame_slice)
                        pick = int(torch.randint(0, len(t_cands), (1,), generator=data_gen).item())
                        picks.append((file_idx, t_cands[pick]))
                    jobs.append({"kind": "kpb2_batch", "picks": picks})
                elif img_dataset is not None and len(img_dataset) > 0:
                    seq_indices = [base_step * bs + bi for bi in range(bs)]
                    f_per_item = [[(base_step + bi) % n_seq_cfg] for bi in range(bs)]
                    jobs.append(
                        {
                            "kind": "hdr_raw" if use_gpu_synth else "hdr_cpu",
                            "seq_indices": seq_indices,
                            "frame_indices_per_item": f_per_item,
                        }
                    )
                else:
                    jobs.append({"kind": "synth_batch", "base_step": base_step})
            return jobs

        def _build_stage3_jobs(n_steps: int, base_offset: int) -> list[dict[str, Any]]:
            """Build Stage 3 ReFlow jobs: 50% 2-frame pairs (preserving temporal `prev_mem`) + 50% single-frame."""
            if n_seq_cfg < 2:
                return _build_single_frame_jobs(n_steps, base_offset)
            jobs: list[dict[str, Any]] = []
            for m_idx in range(n_steps * grad_accum):
                base_step = base_offset + m_idx
                use_pair = (m_idx % 2) == 0
                pick_kpb2 = _pick_use_kpb2()
                if pick_kpb2 and kpb2_dataset is not None and len(kpb2_dataset) > 0:
                    if use_pair:
                        f_idxs = [
                            int(torch.randint(0, len(kpb2_dataset), (1,), generator=data_gen).item())
                            for _ in range(bs)
                        ]
                        jobs.append({"kind": "kpb2_seq", "file_indices": f_idxs})
                    else:
                        picks = []
                        for _ in range(bs):
                            file_idx = int(torch.randint(0, len(kpb2_dataset), (1,), generator=data_gen).item())
                            t_cands = kpb2_dataset.target_frame_indices(file_idx)
                            if train_frame_slice is not None:
                                allowed_set = set(train_frame_slice)
                                t_cands = [t for t in t_cands if t in allowed_set] or list(train_frame_slice)
                            pick = int(torch.randint(0, len(t_cands), (1,), generator=data_gen).item())
                            picks.append((file_idx, t_cands[pick]))
                        jobs.append({"kind": "kpb2_batch", "picks": picks})
                elif img_dataset is not None and len(img_dataset) > 0:
                    seq_indices = [base_step * bs + bi for bi in range(bs)]
                    if use_pair:
                        f_per_item = [
                            [f0, f0 + 1]
                            for f0 in ((base_step + bi) % max(1, n_seq_cfg - 1) for bi in range(bs))
                        ]
                        jobs.append(
                            {
                                "kind": "hdr_pair_raw" if use_gpu_synth else "hdr_pair_cpu",
                                "seq_indices": seq_indices,
                                "frame_indices_per_item": f_per_item,
                            }
                        )
                    else:
                        f_per_item = [[(base_step + bi) % n_seq_cfg] for bi in range(bs)]
                        jobs.append(
                            {
                                "kind": "hdr_raw" if use_gpu_synth else "hdr_cpu",
                                "seq_indices": seq_indices,
                                "frame_indices_per_item": f_per_item,
                            }
                        )
                else:
                    jobs.append(
                        {"kind": "synth_seq" if use_pair else "synth_batch", "base_step": base_step}
                    )
            return jobs

        def _build_seq_jobs(n_steps: int, base_offset: int) -> list[dict[str, Any]]:
            jobs: list[dict[str, Any]] = []
            for m_idx in range(n_steps * grad_accum):
                base_step = base_offset + m_idx
                pick_kpb2 = _pick_use_kpb2()
                if pick_kpb2 and kpb2_dataset is not None and len(kpb2_dataset) > 0:
                    f_idxs = [
                        int(torch.randint(0, len(kpb2_dataset), (1,), generator=data_gen).item())
                        for _ in range(bs)
                    ]
                    jobs.append({"kind": "kpb2_seq", "file_indices": f_idxs})
                elif img_dataset is not None and len(img_dataset) > 0:
                    seq_indices = [base_step * bs + bi for bi in range(bs)]
                    jobs.append(
                        {
                            "kind": "hdr_seq_raw" if use_gpu_synth else "hdr_seq_cpu",
                            "seq_indices": seq_indices,
                        }
                    )
                else:
                    jobs.append({"kind": "synth_seq", "base_step": base_step})
            return jobs

        def _cpu_worker(job: dict[str, Any]) -> tuple[str, Any]:
            kind = job["kind"]
            if kind == "hdr_raw":
                assert img_dataset is not None
                raw = img_dataset.prepare_raw_batch_cpu(
                    job["seq_indices"],
                    frame_indices_per_item=job["frame_indices_per_item"],
                    pin_memory=nb_cuda,
                )
                return "hdr_raw_single", raw
            if kind == "hdr_pair_raw":
                assert img_dataset is not None
                raw = img_dataset.prepare_raw_batch_cpu(
                    job["seq_indices"],
                    frame_indices_per_item=job["frame_indices_per_item"],
                    pin_memory=nb_cuda,
                )
                return "hdr_raw_seq", raw
            if kind == "hdr_seq_raw":
                assert img_dataset is not None
                raw = img_dataset.prepare_raw_batch_cpu(
                    job["seq_indices"],
                    frame_indices_per_item=None,
                    pin_memory=nb_cuda,
                )
                return "hdr_raw_seq", raw
            if kind == "kpb2_batch":
                assert kpb2_dataset is not None
                samples = [kpb2_dataset.get_frame(fi, ti) for fi, ti in job["picks"]]
                batch = collate_frame_batch(samples)
                return "ready_single", _pin_recursive(batch) if nb_cuda else batch
            if kind == "hdr_cpu":
                assert img_dataset is not None
                samples = [
                    img_dataset.sample_sequence(si, frame_indices=fi, device="cpu")[0]
                    for si, fi in zip(job["seq_indices"], job["frame_indices_per_item"])
                ]
                batch = collate_frame_batch(samples)
                return "ready_single", _pin_recursive(batch) if nb_cuda else batch
            if kind == "hdr_pair_cpu":
                assert img_dataset is not None
                seqs = [
                    img_dataset.sample_sequence(si, frame_indices=fi, device="cpu")
                    for si, fi in zip(job["seq_indices"], job["frame_indices_per_item"])
                ]
                if len(seqs) == 1:
                    out_seq = seqs[0]
                else:
                    out_seq = [collate_frame_batch([sq[t] for sq in seqs]) for t in range(len(seqs[0]))]
                return "ready_seq", _pin_recursive(out_seq) if nb_cuda else out_seq
            if kind == "kpb2_seq":
                assert kpb2_dataset is not None
                seqs = []
                for fi in job["file_indices"]:
                    if train_frame_slice is not None:
                        seqs.append([kpb2_dataset.get_frame(fi, t) for t in train_frame_slice])
                    else:
                        seqs.append(kpb2_dataset[fi])
                if len(seqs) == 1:
                    out_seq = seqs[0]
                else:
                    nf0 = len(seqs[0])
                    hw0 = seqs[0][0]["direct_radiance"].shape[-2:]
                    if all(len(sq) == nf0 and sq[0]["direct_radiance"].shape[-2:] == hw0 for sq in seqs):
                        out_seq = [collate_frame_batch([sq[t] for sq in seqs]) for t in range(nf0)]
                    else:
                        out_seq = seqs[0]
                return "ready_seq", _pin_recursive(out_seq) if nb_cuda else out_seq
            if kind == "hdr_seq_cpu":
                assert img_dataset is not None
                seqs = [img_dataset.sample_sequence(si, device="cpu") for si in job["seq_indices"]]
                if len(seqs) == 1:
                    out_seq = seqs[0]
                else:
                    out_seq = [collate_frame_batch([sq[t] for sq in seqs]) for t in range(len(seqs[0]))]
                return "ready_seq", _pin_recursive(out_seq) if nb_cuda else out_seq
            # Synthetic fallback runs on main thread so CUDA projector calls stay on main thread.
            return "synth_main", job

        def _finalize_payload(kind: str, payload: Any) -> Any:
            if kind == "hdr_raw_single":
                assert img_dataset is not None
                return img_dataset.synthesize_batch_on_device(
                    payload, device=device, projector=matcher.projector, allow_sync=not nb_cuda
                )[0]
            if kind == "hdr_raw_seq":
                assert img_dataset is not None
                return img_dataset.synthesize_batch_on_device(
                    payload, device=device, projector=matcher.projector, allow_sync=not nb_cuda
                )
            if kind in ("ready_single", "ready_seq"):
                return payload
            # Synthetic fallback on main thread.
            job = payload
            base_step = int(job["base_step"])
            if job["kind"] == "synth_batch":
                samples = []
                for bi in range(bs):
                    f_idx = (base_step + bi) % n_seq_cfg
                    seq_one = make_synthetic_sequence(
                        tcfg.seq_frames,
                        tcfg.height,
                        tcfg.width,
                        seed=rank_data_seed + base_step * bs + bi,
                        device=device,
                        projector=matcher.projector,
                        rich_hdr=tcfg.rich_hdr_data,
                        frame_indices=[f_idx],
                    )
                    samples.append(seq_one[0])
                return collate_frame_batch(samples)
            seqs = [
                make_synthetic_sequence(
                    tcfg.seq_frames,
                    tcfg.height,
                    tcfg.width,
                    seed=rank_data_seed + base_step * bs + bi,
                    device=device,
                    projector=matcher.projector,
                    rich_hdr=tcfg.rich_hdr_data,
                )
                for bi in range(bs)
            ]
            if len(seqs) == 1:
                return seqs[0]
            return [collate_frame_batch([sq[t] for sq in seqs]) for t in range(len(seqs[0]))]

        val_cache: dict[str, Any] = {}
        taught_cache: dict[str, Any] = {}
        scoring_sec = 0.0
        history: list[dict[str, float]] = []
        val_history: list[dict[str, float]] = []
        best_val_mse = float("inf")
        best_val_step = 0
        best_val_metrics: dict[str, float] | None = None
        best_ema_state: dict[str, torch.Tensor] | None = None
        global_step = 0
        skipped_nonfinite = 0
        t_start = time.perf_counter()
        total_data_sec = 0.0
        total_gpu_sec = 0.0
        total_samples_seen = 0
        win_data_sec = 0.0
        win_gpu_sec = 0.0
        win_steps = 0
        win_samples = 0
        defer_sync = nb_cuda
        prefetch_workers = 1 if ddp_active else 2

        def _record_best_val(step_id: int, vm: dict[str, float]) -> None:
            nonlocal best_val_mse, best_val_step, best_val_metrics, best_ema_state
            mse_v = float(vm.get("val_log_mse_pred", float("inf")))
            if math.isfinite(mse_v) and mse_v < best_val_mse:
                best_val_mse = mse_v
                best_val_step = int(step_id)
                best_val_metrics = dict(vm)
                best_ema_state = {
                    k: v.detach().cpu().clone()
                    for k, v in _unwrap_module(ema_matcher.net).state_dict().items()
                }

        def _score(
            seqs: list[list[dict[str, Any]]],
            cache: dict[str, Any],
            normal: torch.Tensor | None = None,
        ) -> dict[str, float]:
            return evaluate_matcher(
                ema_matcher,
                seqs,
                device,
                nfe_steps=mcfg.nfe_steps,
                use_amp=amp_active,
                prepared_cache=cache,
                shared=ddp_active,
                normal=normal,
            )

        def _curve_point(began: float, held: dict[str, float]) -> None:
            """How far off the net is now, of what it is taught and of what it never sees."""
            nonlocal scoring_sec
            if draws_curve:
                taught = _score(taught_seqs, taught_cache)
            if draws_curve and is_main:
                assert curve_out is not None
                point = {
                    "step": global_step,
                    "sec": round(began - t_start - scoring_sec, 2),  # Of training alone.
                    "taught_pct": round(taught["val_model_err_pct"], 4),
                    "taught_engine_pct": round(taught["val_engine_err_pct"], 4),
                    "held_pct": round(held["val_model_err_pct"], 4),
                    "held_engine_pct": round(held["val_engine_err_pct"], 4),
                }
                curve_out.parent.mkdir(parents=True, exist_ok=True)
                with open(curve_out, "a" if global_step else "w", encoding="utf-8") as out:
                    out.write(json.dumps(point) + "\n")
            scoring_sec += time.perf_counter() - began

        def _unpack_metrics(m_vec: torch.Tensor | None, m_host: dict[str, float] | None) -> dict[str, float]:
            if m_host is not None:
                return m_host
            assert m_vec is not None
            lv, vv, gv, wv = m_vec.tolist()
            return {"loss": float(lv), "vel_loss": float(vv), "grad_loss": float(gv), "wavelet_loss": float(wv)}

        def _data_ms_by_gpu() -> list[float]:
            """How long a step has waited for its data on each GPU: the slowest holds up the rest."""
            mine = torch.tensor([1000.0 * total_data_sec / max(1, len(history))], device=device)
            if not ddp_active:
                return [round(float(mine.item()), 1)]
            each = [torch.zeros_like(mine) for _ in range(world_size)]
            torch.distributed.all_gather(each, mine)
            return [round(float(ms.item()), 1) for ms in each]

        last_said = time.perf_counter()

        def maybe_log_and_val(stage: int, local_step: int, loss_val: float) -> None:
            nonlocal win_data_sec, win_gpu_sec, win_steps, win_samples, last_said
            if is_main and tcfg.log_every > 0 and (
                global_step == 1
                or global_step % tcfg.log_every == 0
                or global_step == total_steps
                or time.perf_counter() - last_said >= LOG_AT_LEAST_EVERY_SEC
            ):
                last_said = time.perf_counter()
                lr_now = optimizer.param_groups[0]["lr"]
                elapsed = time.perf_counter() - t_start
                w_steps = max(1, win_steps)
                w_tot = max(1e-6, win_data_sec + win_gpu_sec)
                step_ms = 1000.0 * w_tot / w_steps
                data_ms = 1000.0 * win_data_sec / w_steps
                gpu_ms = 1000.0 * win_gpu_sec / w_steps
                ips = (win_samples * world_size) / w_tot
                vram_s = (
                    f" | vram={torch.cuda.max_memory_allocated(device) / (1024**3):.2f}GB"
                    if nb_cuda
                    else ""
                )
                print(
                    f"[GLINT {GLINT_MODEL_VERSION} {tcfg.preset} | S{stage} step {local_step + 1} "
                    f"({global_step}/{total_steps})] loss={loss_val:.5f} lr={lr_now:.2e} | "
                    f"{ips:.1f} img/s | step={step_ms:.1f}ms (data={data_ms:.1f}ms gpu={gpu_ms:.1f}ms)"
                    f"{vram_s} | t={elapsed:.1f}s",
                    flush=True,
                )
                win_data_sec = 0.0
                win_gpu_sec = 0.0
                win_steps = 0
                win_samples = 0
            if tcfg.val_every > 0 and global_step % tcfg.val_every == 0:
                began = time.perf_counter()
                vm = _score(val_seqs, val_cache)
                val_history.append({"global_step": float(global_step), **vm})
                _record_best_val(global_step, vm)
                _curve_point(began, vm)
                matcher.train()
                if ddp_active:
                    by_gpu = ", ".join(f"{ms:.1f}ms" for ms in _data_ms_by_gpu())
                    _say(f"Scored in {time.perf_counter() - began:.1f}s; a step's wait for data, by GPU: {by_gpu}")

        if draws_curve:
            _say("Scoring the untrained model; the first step comes after...")
            began = time.perf_counter()
            _curve_point(began, _score(val_seqs, val_cache))
            _say(f"Scored in {time.perf_counter() - began:.1f}s; training {total_steps} steps...")
            last_said = time.perf_counter()

        # Stage 1: Single-frame sub-Nyquist & micro-texture residual flow matching (batched + async prefetch).
        matcher.train()
        if tcfg.stage1_steps > 0:
            s1_jobs = _build_single_frame_jobs(tcfg.stage1_steps, base_offset=0)
            s1_prefetcher = _AsyncStagePrefetcher(
                s1_jobs,
                _cpu_worker,
                _finalize_payload,
                device=device,
                prefetch_batches=tcfg.prefetch_batches,
                max_workers=prefetch_workers,
            )
            try:
                for step in range(tcfg.stage1_steps):
                    optimizer.zero_grad(set_to_none=True)
                    metrics_accum: torch.Tensor | None = None
                    metrics_host: dict[str, float] | None = None
                    step_finite_host = True
                    step_samples = 0

                    for acc_i in range(grad_accum):
                        is_last_acc = acc_i == (grad_accum - 1)
                        t_d0 = time.perf_counter()
                        sample = s1_prefetcher.next()
                        dt_d = time.perf_counter() - t_d0
                        total_data_sec += dt_d
                        win_data_sec += dt_d

                        t_g0 = time.perf_counter()
                        l_init, target, cond_phys, gates = _prepare_step_inputs(
                            matcher, sample, device, non_blocking=nb_cuda, allow_sync=not nb_cuda
                        )
                        step_samples += int(l_init.shape[0])
                        mode_dev = sample["mode_id"].to(device, non_blocking=nb_cuda)
                        canon_dev = (
                            sample["canonical_xyz"].to(device, non_blocking=nb_cuda)
                            if sample.get("canonical_xyz") is not None
                            else None
                        )
                        ent_dev = (
                            sample["entity_id"].to(device, non_blocking=nb_cuda)
                            if sample.get("entity_id") is not None
                            else None
                        )
                        refs_dev = _transfer_paired_refs(
                            sample.get("paired_refs"), device, non_blocking=nb_cuda
                        )

                        sync_ctx = (
                            ddp_net.no_sync()
                            if (ddp_net is not None and not is_last_acc)
                            else contextlib.nullcontext()
                        )
                        with sync_ctx:
                            loss, metrics = matcher.compute_training_loss(
                                l_init,
                                target,
                                cond_phys,
                                gates,
                                mode_dev,
                                canonical_xyz=canon_dev,
                                entity_id=ent_dev,
                                paired_refs=refs_dev,
                                use_amp=amp_active,
                                defer_metrics_sync=defer_sync,
                                allow_sync=not nb_cuda,
                            )
                            scaled_loss = loss / float(grad_accum) if grad_accum > 1 else loss
                            if defer_sync or ddp_active:
                                if scaler is not None:
                                    scaler.scale(scaled_loss).backward()
                                else:
                                    scaled_loss.backward()
                                if defer_sync:
                                    mv = metrics["_tensor"] / float(grad_accum)
                                    metrics_accum = mv if metrics_accum is None else (metrics_accum + mv)
                                else:
                                    if metrics_host is None:
                                        metrics_host = {k: v / float(grad_accum) for k, v in metrics.items()}
                                    else:
                                        for k, v in metrics.items():
                                            metrics_host[k] += v / float(grad_accum)
                            else:
                                if math.isfinite(metrics["loss"]):
                                    if scaler is not None:
                                        scaler.scale(scaled_loss).backward()
                                    else:
                                        scaled_loss.backward()
                                else:
                                    step_finite_host = False
                                if metrics_host is None:
                                    metrics_host = {k: v / float(grad_accum) for k, v in metrics.items()}
                                else:
                                    for k, v in metrics.items():
                                        metrics_host[k] += v / float(grad_accum)
                        dt_g = time.perf_counter() - t_g0
                        total_gpu_sec += dt_g
                        win_gpu_sec += dt_g

                    t_opt0 = time.perf_counter()
                    if defer_sync or ddp_active or step_finite_host:
                        if _safe_optimizer_step(
                            raw_net.parameters(), optimizer, scheduler, tcfg.grad_clip, scaler=scaler
                        ):
                            _update_ema(ema_matcher.net, raw_net, tcfg.ema_decay, global_step)
                        else:
                            skipped_nonfinite += 1
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        skipped_nonfinite += 1
                    dt_opt = time.perf_counter() - t_opt0
                    total_gpu_sec += dt_opt
                    win_gpu_sec += dt_opt

                    global_step += 1
                    total_samples_seen += step_samples
                    win_samples += step_samples
                    win_steps += 1
                    step_metrics = _unpack_metrics(metrics_accum, metrics_host)
                    history.append({"stage": 1.0, "step": float(global_step), **step_metrics})
                    maybe_log_and_val(1, step, step_metrics["loss"])
            finally:
                s1_prefetcher.close()

        # Stage 2: Causal multi-frame rollout with motion-warped 4D memory & cuts (batched + gate cache).
        # Because `prev_mem` is detached between frames, backpropagating `step_loss / (n_frames * grad_accum)`
        # per frame produces bit-identical gradients while cutting peak VRAM by `seq_frames`x and
        # syncing DDP gradients ONCE on the final frame of the final accumulation microstep.
        if tcfg.stage2_steps > 0:
            s2_jobs = _build_seq_jobs(tcfg.stage2_steps, base_offset=100_000)
            s2_prefetcher = _AsyncStagePrefetcher(
                s2_jobs,
                _cpu_worker,
                _finalize_payload,
                device=device,
                prefetch_batches=tcfg.prefetch_batches,
                max_workers=prefetch_workers,
            )
            try:
                for step in range(tcfg.stage2_steps):
                    optimizer.zero_grad(set_to_none=True)
                    seq_loss_t: torch.Tensor | None = None
                    seq_loss_host = 0.0
                    seq_finite = True
                    step_samples = 0

                    for acc_i in range(grad_accum):
                        is_last_acc = acc_i == (grad_accum - 1)
                        t_d0 = time.perf_counter()
                        seq = s2_prefetcher.next()
                        dt_d = time.perf_counter() - t_d0
                        total_data_sec += dt_d
                        win_data_sec += dt_d

                        t_g0 = time.perf_counter()
                        prev_u0: torch.Tensor | None = None
                        n_seq = max(1, len(seq))
                        denom = float(n_seq * grad_accum)
                        last_prec = None
                        last_aniso = None
                        last_gates = None

                        for f_i, sample in enumerate(seq):
                            is_last_frame = f_i == (n_seq - 1)
                            keep_mask: torch.Tensor | None = None
                            cont_list = sample.get("continuities")
                            if cont_list is not None:
                                if all(c in ("cut", "seek") for c in cont_list):
                                    prev_u0 = None
                                elif prev_u0 is not None and any(c in ("cut", "seek") for c in cont_list):
                                    keep_mask = torch.tensor(
                                        [0.0 if c in ("cut", "seek") else 1.0 for c in cont_list],
                                        device=device,
                                        dtype=prev_u0.dtype,
                                    ).view(-1, 1, 1, 1)
                            elif sample.get("continuity") in ("cut", "seek"):
                                prev_u0 = None

                            prec_t = sample.get("precision")
                            aniso_t = sample.get("anisotropy")
                            cached_g = (
                                last_gates
                                if (last_gates is not None and prec_t is last_prec and aniso_t is last_aniso)
                                else None
                            )
                            l_init, target, cond_phys, gates = _prepare_step_inputs(
                                matcher,
                                sample,
                                device,
                                cached_gates=cached_g,
                                non_blocking=nb_cuda,
                                allow_sync=not nb_cuda,
                            )
                            last_prec, last_aniso, last_gates = prec_t, aniso_t, gates
                            step_samples += int(l_init.shape[0])

                            if prev_u0 is not None and (
                                prev_u0.shape[0] != l_init.shape[0]
                                or tuple(prev_u0.shape[-2:]) != tuple(l_init.shape[-2:])
                            ):
                                prev_u0 = None
                                keep_mask = None

                            motion_bwd = sample.get("motion_bwd")
                            disocc = sample.get("disocclusion")
                            motion_dev = (
                                None
                                if (prev_u0 is None or motion_bwd is None)
                                else (
                                    motion_bwd
                                    if motion_bwd.device == device
                                    else motion_bwd.to(device, non_blocking=nb_cuda)
                                )
                            )
                            disocc_dev = (
                                None
                                if (prev_u0 is None or disocc is None)
                                else (
                                    disocc
                                    if disocc.device == device
                                    else disocc.to(device, non_blocking=nb_cuda)
                                )
                            )

                            mode_dev = sample["mode_id"].to(device, non_blocking=nb_cuda)
                            canon_dev = (
                                sample["canonical_xyz"].to(device, non_blocking=nb_cuda)
                                if sample.get("canonical_xyz") is not None
                                else None
                            )
                            ent_dev = (
                                sample["entity_id"].to(device, non_blocking=nb_cuda)
                                if sample.get("entity_id") is not None
                                else None
                            )
                            refs_dev = _transfer_paired_refs(
                                sample.get("paired_refs"), device, non_blocking=nb_cuda
                            )

                            sync_ctx = (
                                ddp_net.no_sync()
                                if (ddp_net is not None and not (is_last_acc and is_last_frame))
                                else contextlib.nullcontext()
                            )
                            with sync_ctx:
                                step_loss, _, next_u0 = matcher.compute_training_loss(
                                    l_init,
                                    target,
                                    cond_phys,
                                    gates,
                                    mode_dev,
                                    prev_u0=prev_u0,
                                    prev_motion_bwd=motion_dev,
                                    prev_disocc=disocc_dev,
                                    prev_keep_mask=keep_mask,
                                    canonical_xyz=canon_dev,
                                    entity_id=ent_dev,
                                    paired_refs=refs_dev,
                                    return_u0=True,
                                    use_amp=amp_active,
                                    defer_metrics_sync=True,
                                    allow_sync=not nb_cuda,
                                )
                                scaled_step = step_loss / denom
                                if defer_sync or ddp_active:
                                    if scaler is not None:
                                        scaler.scale(scaled_step).backward()
                                    else:
                                        scaled_step.backward()
                                    sl_d = step_loss.detach() / denom
                                    seq_loss_t = sl_d if seq_loss_t is None else (seq_loss_t + sl_d)
                                else:
                                    step_lv = float(step_loss.detach().item())
                                    if not math.isfinite(step_lv):
                                        seq_finite = False
                                        seq_loss_host = step_lv
                                        break
                                    if scaler is not None:
                                        scaler.scale(scaled_step).backward()
                                    else:
                                        scaled_step.backward()
                                    seq_loss_host += step_lv / denom
                            prev_u0 = next_u0
                        dt_g = time.perf_counter() - t_g0
                        total_gpu_sec += dt_g
                        win_gpu_sec += dt_g
                        if not seq_finite:
                            break

                    t_opt0 = time.perf_counter()
                    if defer_sync or ddp_active or (seq_finite and math.isfinite(seq_loss_host)):
                        if _safe_optimizer_step(
                            raw_net.parameters(), optimizer, scheduler, tcfg.grad_clip, scaler=scaler
                        ):
                            _update_ema(ema_matcher.net, raw_net, tcfg.ema_decay, global_step)
                        else:
                            skipped_nonfinite += 1
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        skipped_nonfinite += 1
                    dt_opt = time.perf_counter() - t_opt0
                    total_gpu_sec += dt_opt
                    win_gpu_sec += dt_opt

                    seq_loss_val = float(seq_loss_t.item()) if seq_loss_t is not None else seq_loss_host
                    global_step += 1
                    total_samples_seen += step_samples
                    win_samples += step_samples
                    win_steps += 1
                    history.append({"stage": 2.0, "step": float(global_step), "loss": seq_loss_val})
                    maybe_log_and_val(2, step, seq_loss_val)
            finally:
                s2_prefetcher.close()

        # Stage 3: Multi-step teacher -> 1-2 NFE ReFlow straight-trajectory distillation from frozen EMA teacher.
        if tcfg.stage3_steps > 0:
            teacher = copy.deepcopy(ema_matcher).eval()
            if compiled_active and tcfg.stage3_steps >= 80:
                try:
                    _unwrap_module(teacher.net).compile_subgraphs(mode="default")
                except Exception:
                    pass
            s3_teacher_steps = max(6, mcfg.nfe_steps * 2)
            s3_jobs = _build_stage3_jobs(tcfg.stage3_steps, base_offset=200_000)
            s3_prefetcher = _AsyncStagePrefetcher(
                s3_jobs,
                _cpu_worker,
                _finalize_payload,
                device=device,
                prefetch_batches=tcfg.prefetch_batches,
                max_workers=prefetch_workers,
            )
            try:
                for step in range(tcfg.stage3_steps):
                    optimizer.zero_grad(set_to_none=True)
                    metrics_accum = None
                    metrics_host = None
                    step_finite_host = True
                    step_samples = 0

                    for acc_i in range(grad_accum):
                        is_last_acc = acc_i == (grad_accum - 1)
                        t_d0 = time.perf_counter()
                        raw_item = s3_prefetcher.next()
                        dt_d = time.perf_counter() - t_d0
                        total_data_sec += dt_d
                        win_data_sec += dt_d

                        prev_sample: dict[str, Any] | None = None
                        if isinstance(raw_item, list):
                            if len(raw_item) >= 2:
                                prev_sample, sample = raw_item[-2], raw_item[-1]
                            else:
                                sample = raw_item[0]
                        else:
                            sample = raw_item

                        t_g0 = time.perf_counter()
                        prev_mem_s3: torch.Tensor | None = None
                        if prev_sample is not None:
                            cont_list = sample.get("continuities")
                            all_cut = (
                                all(c in ("cut", "seek") for c in cont_list)
                                if cont_list is not None
                                else (sample.get("continuity") in ("cut", "seek"))
                            )
                            if not all_cut:
                                with torch.no_grad():
                                    p_init, _, p_cond, p_gates = _prepare_step_inputs(
                                        matcher, prev_sample, device, non_blocking=nb_cuda, allow_sync=not nb_cuda
                                    )
                                    p_foot = _observation_held(
                                        matcher, prev_sample, device, p_gates, non_blocking=nb_cuda
                                    )
                                    p_mode = prev_sample["mode_id"].to(device, non_blocking=nb_cuda)
                                    p_canon = (
                                        prev_sample["canonical_xyz"].to(device, non_blocking=nb_cuda)
                                        if prev_sample.get("canonical_xyz") is not None
                                        else None
                                    )
                                    p_ent = (
                                        prev_sample["entity_id"].to(device, non_blocking=nb_cuda)
                                        if prev_sample.get("entity_id") is not None
                                        else None
                                    )
                                    p_refs = _transfer_paired_refs(
                                        prev_sample.get("paired_refs"), device, non_blocking=nb_cuda
                                    )
                                    _, prev_mem_raw = teacher.sample_ode(
                                        p_init,
                                        p_cond,
                                        p_gates,
                                        p_mode,
                                        canonical_xyz=p_canon,
                                        entity_id=p_ent,
                                        paired_refs=p_refs,
                                        steps=max(2, mcfg.nfe_steps),
                                        y_obs_linear=p_foot,
                                        y_obs_already_filtered=bool(prev_sample.get("y_obs_already_filtered", False)),
                                        use_amp=amp_active,
                                        allow_sync=not nb_cuda,
                                    )
                                    motion_bwd = sample.get("motion_bwd")
                                    disocc = sample.get("disocclusion")
                                    motion_dev = (
                                        None
                                        if motion_bwd is None
                                        else (
                                            motion_bwd
                                            if motion_bwd.device == device
                                            else motion_bwd.to(device, non_blocking=nb_cuda)
                                        )
                                    )
                                    disocc_dev = (
                                        None
                                        if disocc is None
                                        else (
                                            disocc
                                            if disocc.device == device
                                            else disocc.to(device, non_blocking=nb_cuda)
                                        )
                                    )
                                    prev_mem_s3 = warp_feature_backward(prev_mem_raw, motion_dev, disocc_dev)
                                    if cont_list is not None and any(c in ("cut", "seek") for c in cont_list):
                                        keep_m = torch.tensor(
                                            [0.0 if c in ("cut", "seek") else 1.0 for c in cont_list],
                                            device=device,
                                            dtype=prev_mem_s3.dtype,
                                        ).view(-1, 1, 1, 1)
                                        prev_mem_s3 = prev_mem_s3 * keep_m

                        l_init, _, cond_phys, gates = _prepare_step_inputs(
                            matcher, sample, device, non_blocking=nb_cuda, allow_sync=not nb_cuda
                        )
                        if prev_mem_s3 is not None and (
                            prev_mem_s3.shape[0] != l_init.shape[0]
                            or tuple(prev_mem_s3.shape[-2:]) != tuple(l_init.shape[-2:])
                        ):
                            prev_mem_s3 = None
                        step_samples += int(l_init.shape[0])
                        footage_dev = _observation_held(
                            matcher, sample, device, gates, non_blocking=nb_cuda
                        )
                        obs_filtered = bool(sample.get("y_obs_already_filtered", False))
                        mode_dev = sample["mode_id"].to(device, non_blocking=nb_cuda)
                        canon_dev = (
                            sample["canonical_xyz"].to(device, non_blocking=nb_cuda)
                            if sample.get("canonical_xyz") is not None
                            else None
                        )
                        ent_dev = (
                            sample["entity_id"].to(device, non_blocking=nb_cuda)
                            if sample.get("entity_id") is not None
                            else None
                        )
                        refs_dev = _transfer_paired_refs(
                            sample.get("paired_refs"), device, non_blocking=nb_cuda
                        )

                        sync_ctx = (
                            ddp_net.no_sync()
                            if (ddp_net is not None and not is_last_acc)
                            else contextlib.nullcontext()
                        )
                        with sync_ctx:
                            loss, metrics = matcher.compute_reflow_distill_loss(
                                teacher,
                                l_init,
                                cond_phys,
                                gates,
                                mode_dev,
                                teacher_steps=s3_teacher_steps,
                                prev_mem=prev_mem_s3,
                                canonical_xyz=canon_dev,
                                entity_id=ent_dev,
                                paired_refs=refs_dev,
                                y_obs_linear=footage_dev,
                                y_obs_already_filtered=obs_filtered,
                                use_amp=amp_active,
                                defer_metrics_sync=defer_sync,
                                allow_sync=not nb_cuda,
                            )
                            scaled_loss = loss / float(grad_accum) if grad_accum > 1 else loss
                            if defer_sync or ddp_active:
                                if scaler is not None:
                                    scaler.scale(scaled_loss).backward()
                                else:
                                    scaled_loss.backward()
                                if defer_sync:
                                    mv = metrics["_tensor"] / float(grad_accum)
                                    metrics_accum = mv if metrics_accum is None else (metrics_accum + mv)
                                else:
                                    if metrics_host is None:
                                        metrics_host = {k: v / float(grad_accum) for k, v in metrics.items()}
                                    else:
                                        for k, v in metrics.items():
                                            metrics_host[k] += v / float(grad_accum)
                            else:
                                if math.isfinite(metrics["loss"]):
                                    if scaler is not None:
                                        scaler.scale(scaled_loss).backward()
                                    else:
                                        scaled_loss.backward()
                                else:
                                    step_finite_host = False
                                if metrics_host is None:
                                    metrics_host = {k: v / float(grad_accum) for k, v in metrics.items()}
                                else:
                                    for k, v in metrics.items():
                                        metrics_host[k] += v / float(grad_accum)
                        dt_g = time.perf_counter() - t_g0
                        total_gpu_sec += dt_g
                        win_gpu_sec += dt_g

                    t_opt0 = time.perf_counter()
                    if defer_sync or ddp_active or step_finite_host:
                        if _safe_optimizer_step(
                            raw_net.parameters(), optimizer, scheduler, tcfg.grad_clip, scaler=scaler
                        ):
                            _update_ema(ema_matcher.net, raw_net, tcfg.ema_decay, global_step)
                        else:
                            skipped_nonfinite += 1
                    else:
                        optimizer.zero_grad(set_to_none=True)
                        skipped_nonfinite += 1
                    dt_opt = time.perf_counter() - t_opt0
                    total_gpu_sec += dt_opt
                    win_gpu_sec += dt_opt

                    global_step += 1
                    total_samples_seen += step_samples
                    win_samples += step_samples
                    win_steps += 1
                    step_metrics = _unpack_metrics(metrics_accum, metrics_host)
                    history.append({"stage": 3.0, "step": float(global_step), **step_metrics})
                    maybe_log_and_val(3, step, step_metrics["loss"])
            finally:
                s3_prefetcher.close()

        if ddp_active:
            torch.distributed.barrier()

        raw_ema_net = _unwrap_module(ema_matcher.net)
        val_metrics: dict[str, float] = {}
        final_val_metrics: dict[str, float] | None = None
        if val_history and val_history[-1].get("global_step") == float(global_step):
            val_metrics = {k: v for k, v in val_history[-1].items() if k != "global_step"}
        else:
            began = time.perf_counter()
            val_metrics = _score(val_seqs, val_cache)
            val_history.append({"global_step": float(global_step), **val_metrics})
            _record_best_val(global_step, val_metrics)
            _curve_point(began, val_metrics)

        # Restore best validation EMA checkpoint if an earlier step outperformed the final step.
        final_mse = float(val_metrics.get("val_log_mse_pred", float("inf")))
        if (
            best_ema_state is not None
            and best_val_metrics is not None
            and best_val_step != global_step
            and best_val_mse < final_mse
        ):
            raw_ema_net.load_state_dict(
                {k: v.to(device=device) for k, v in best_ema_state.items()}, strict=True
            )
            if use_channels_last:
                apply_channels_last_4d(raw_ema_net)
            final_val_metrics = dict(val_metrics)
            val_metrics = dict(best_val_metrics)

        # How far to trust the net where it was not trained: kept only if what is served is nearer.
        normal = torch.zeros((2, 3), dtype=torch.float64)
        _score(val_seqs, val_cache, normal)
        trust = trust_in(normal)
        if min(trust) < 0.99:
            as_made, mcfg = mcfg, replace(mcfg, trust=trust)
            ema_matcher.cfg = mcfg
            trusted = _score(val_seqs, val_cache)
            if trusted["val_model_err_pct"] < val_metrics["val_model_err_pct"]:
                val_metrics = trusted
            else:
                ema_matcher.cfg = mcfg = as_made

        data_ms_by_gpu = _data_ms_by_gpu()
        wall_sec = time.perf_counter() - t_start
        steps_run = len(history)
        denom_steps = max(1, steps_run)
        total_step_sec = max(1e-6, total_data_sec + total_gpu_sec)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if nb_cuda else 0.0
        )
        report: dict[str, Any] = {
            "version": GLINT_MODEL_VERSION,
            "preset": tcfg.preset,
            "params": raw_ema_net.num_parameters(),
            "fp16_mb": round(raw_ema_net.footprint_bytes_fp16() / (1024 * 1024), 3),
            "init_checkpoint": init_info,
            "trust": list(mcfg.trust),
            "data": {
                "source": data_source,
                "kpb2_train_files": len(kpb2_dataset) if kpb2_dataset is not None else 0,
                "image_train_hdr_files": img_stats["train_hdr"],
                "image_train_sdr_files": img_stats["train_sdr"],
                "image_val_files": img_stats["val_files"],
            },
            "perf": {
                "world_size": world_size,
                "batch_size_per_gpu": bs,
                "grad_accum_steps": grad_accum,
                "effective_batch_size": bs * grad_accum * world_size,
                "channels_last": use_channels_last,
                "compiled": compiled_active,
                "triton_ewa": bool(triton_available() and getattr(matcher.projector, "use_triton_ewa", False) and nb_cuda),
                "gpu_data_synth": bool(use_gpu_synth),
                "prefetch_batches": int(tcfg.prefetch_batches),
                "image_cache_gb": float(tcfg.image_cache_gb),
                "avg_step_ms": round(1000.0 * total_step_sec / denom_steps, 2),
                "avg_data_ms": round(1000.0 * total_data_sec / denom_steps, 2),
                "data_ms_by_gpu": data_ms_by_gpu,
                "avg_gpu_ms": round(1000.0 * total_gpu_sec / denom_steps, 2),
                "samples_per_sec": round((total_samples_seen * world_size) / total_step_sec, 2),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "cache_warmup_sec": round(cache_warmup_sec, 2),
            },
            "fno_active_modes": [active_fno_y, active_fno_x],
            "fno_total_modes": mcfg.fno_modes,
            "warnings": warnings_list,
            "val": val_metrics,
            "best_val_step": best_val_step,
            "steps_run": steps_run,
            "skipped_nonfinite_steps": skipped_nonfinite,
            "wall_sec": round(wall_sec, 2),
            "last_loss": history[-1]["loss"] if history else 0.0,
            "history": history,
            "val_history": val_history,
        }
        if final_val_metrics is not None:
            report["final_val"] = final_val_metrics
        if is_main and tcfg.out_kmdl:
            export_info = export_glint_to_kmdl(
                raw_ema_net,
                mcfg,
                tcfg.out_kmdl,
                dtype=tcfg.kmdl_dtype,
                extra_metadata={"preset": tcfg.preset},
            )
            report["kmdl"] = {
                "path": export_info["path"],
                "sha256": export_info["sha256"],
                "bytes": export_info["bytes"],
            }
        return ema_matcher, report
    finally:
        if ddp_net is not None:
            # Its reducer is not to be what holds the process group last: freed by it, the group
            # waits for its thread with the interpreter locked, and the thread waits for that lock.
            ddp_net.logger = ddp_net.reducer = None
        if owns_pg and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
