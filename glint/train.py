"""GLINT 0002 3-Stage Curriculum Trainer (Stage 1 Single-Frame, Stage 2 Causal Rollout, Stage 3 ReFlow).

Includes:
- Kaggle GPU (`T4 x2`) runtime thread pinning & cuDNN/TF32 tuning (`configure_kaggle_runtime`),
- Batched Stage 1/3 GPU training + Cosine Annealing LR + Exponential Moving Average (EMA),
- Fixed validation evaluation (`log-MSE` on sub-Nyquist + unobserved pixels, `E_obs == 0` audit,
  and post-ODE Gauss-Newton linear-HDR drift),
- Automatic `.kmdl` v2 capsule export (`f16` or `f32`) for the trained EMA checkpoint.
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from glint.baseline import compute_metric_nyquist_base
from glint.data import (
    Kpb2SequenceDataset,
    RealHdrSelfSupervisedDataset,
    collate_frame_batch,
    discover_image_files,
    make_synthetic_sequence,
)
from glint.flow import GlintFlowMatcher
from glint.kmdl import export_glint_to_kmdl, load_glint_from_kmdl
from glint.model import pack_conditioning_tensors, warp_feature_backward, warp_unit_noise_backward
from glint.projector import LogRadianceCodec, MetricNyquistOrthogonalProjector
from glint.spec import GLINT_MODEL_VERSION, GlintConfig


def configure_kaggle_runtime(*, num_workers: int = 1) -> dict[str, Any]:
    """Configure CPU threads and CUDA/cuDNN settings cleanly for single- or dual-GPU Kaggle runs."""
    cpu_cnt = os.cpu_count() or 4
    threads = max(1, cpu_cnt // max(1, int(num_workers)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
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
    }


@dataclass
class TrainConfig:
    preset: str = "nano"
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
    out_kmdl: str | None = None
    init_checkpoint: str | None = None


def _prepare_step_inputs(
    matcher: GlintFlowMatcher,
    sample: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    if sample.get("direct_radiance") is None:
        raise ValueError("training sample is missing required `direct_radiance` tensor")
    if sample.get("target_rgb") is None:
        raise ValueError(
            "training sample is missing required `target_rgb` supervision tensor "
            "(export held-out `.kpb2` bundles with `kerf posterior pack --holdout`)"
        )
    direct = sample["direct_radiance"].to(device)
    target = sample["target_rgb"].to(device)
    _, _, h, w = direct.shape

    def opt(key: str) -> torch.Tensor | None:
        v = sample.get(key)
        return v.to(device) if v is not None else None

    gates = matcher.projector.build_gates(
        opt("precision"),
        opt("anisotropy"),
        (h, w),
        direct.shape[0],
        device,
        direct.dtype,
        preserve_threshold=sample.get("preserve_threshold"),
        use_nyquist=True,
    )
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
        compute_telemetry=False,
    )
    cond_phys = pack_conditioning_tensors(
        LogRadianceCodec.encode(l_init),
        indirect_diffuse=opt("indirect_diffuse"),
        indirect_specular=opt("indirect_specular"),
        volume_radiance=opt("volume_radiance"),
        sss_radiance=opt("sss_radiance"),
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
    ema_model: GlintFlowMatcher, model: GlintFlowMatcher, decay: float, step: int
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


@torch.no_grad()
def evaluate_matcher(
    matcher: GlintFlowMatcher,
    val_sequences: list[list[dict[str, Any]]],
    device: torch.device,
    *,
    nfe_steps: int = 2,
    eval_seed: int = 12345,
) -> dict[str, float]:
    """Evaluate `matcher` on a fixed validation suite against `L_init` baseline.

    Uses deterministic seeded Lagrangian noise transport across continuous frames so
    validation metrics are reproducible and match streaming inference behavior.
    """
    matcher.eval()
    mse_init = 0.0
    mse_pred = 0.0
    max_obs_err = 0.0
    rel_hdr_ewa_err = 0.0
    count = 0
    for seq_idx, seq in enumerate(val_sequences):
        prev_mem = None
        prev_raw_noise: tuple[torch.Tensor, torch.Tensor] | None = None
        gen = torch.Generator(device=device).manual_seed(int(eval_seed) + seq_idx)
        for sample in seq:
            if sample.get("continuity") in ("cut", "seek"):
                prev_mem = None
                prev_raw_noise = None
            l_init, target, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
            motion_bwd = sample.get("motion_bwd")
            disocc = sample.get("disocclusion")
            motion_dev = motion_bwd.to(device) if motion_bwd is not None else None
            disocc_dev = disocc.to(device) if disocc is not None else None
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
            footage_dev = sample["footage_rgb"].to(device) if sample.get("footage_rgb") is not None else None
            obs_filtered = bool(sample.get("y_obs_already_filtered", False))
            pred, next_mem, next_raw_noise = matcher.sample_ode(
                l_init,
                cond_phys,
                gates,
                sample["mode_id"].to(device),
                prev_mem=prev_mem,
                canonical_xyz=(
                    sample["canonical_xyz"].to(device)
                    if sample.get("canonical_xyz") is not None
                    else None
                ),
                entity_id=(
                    sample["entity_id"].to(device) if sample.get("entity_id") is not None else None
                ),
                paired_refs=sample.get("paired_refs"),
                steps=nfe_steps,
                y_obs_linear=footage_dev,
                y_obs_already_filtered=obs_filtered,
                raw_noise_pair=warped_noise,
                generator=gen,
                return_raw_noise=True,
            )
            prev_mem = next_mem
            prev_raw_noise = next_raw_noise
            if str(sample.get("role") or "target").lower() == "anchor":
                continue
            u_tgt = LogRadianceCodec.encode(target)
            u_init = LogRadianceCodec.encode(l_init)
            u_pred = LogRadianceCodec.encode(pred)
            active = (gates["m_obs"] + gates["w_hi_free"]) > 0.05
            if bool(active.any()):
                active3 = active.expand_as(u_tgt)
                mse_init += float(((u_init - u_tgt)[active3] ** 2).mean().item())
                mse_pred += float(((u_pred - u_tgt)[active3] ** 2).mean().item())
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
    denom = max(1, count)
    avg_init = mse_init / denom
    avg_pred = mse_pred / denom
    gain_pct = 100.0 * (avg_init - avg_pred) / max(avg_init, 1e-12)
    return {
        "val_log_mse_init": avg_init,
        "val_log_mse_pred": avg_pred,
        "val_improvement_pct": gain_pct,
        "val_max_obs_err": max_obs_err,
        "val_subnyquist_rel_hdr_err": rel_hdr_ewa_err / denom,
    }


def _split_kpb2_train_val(
    kpb2_paths: list[str | Path],
    val_kpb2_paths: list[str | Path] | None,
) -> tuple[Kpb2SequenceDataset, list[list[dict[str, Any]]], list[int] | None, list[str]]:
    """Build strictly disjoint train/val `.kpb2` sets (zero file or frame leakage)."""
    warnings_out: list[str] = []
    paths = [Path(p) for p in kpb2_paths]
    if val_kpb2_paths:
        train_ds = Kpb2SequenceDataset(paths)
        val_ds = Kpb2SequenceDataset(list(val_kpb2_paths))
        val_seqs = [val_ds[i] for i in range(min(3, len(val_ds)))]
        return train_ds, val_seqs, None, warnings_out

    if len(paths) >= 2:
        n_val = max(1, min(3, len(paths) // 5))
        train_ds = Kpb2SequenceDataset(paths[:-n_val])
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
) -> tuple[RealHdrSelfSupervisedDataset | None, list[list[dict[str, Any]]], dict[str, int], list[str]]:
    """Build strictly disjoint stratified HDR/SDR train & val sets for RealHdrSelfSupervisedDataset."""
    warnings_out: list[str] = []
    hdr_files, sdr_files = discover_image_files(list(image_paths), filter_decodable=True)
    if not hdr_files and not sdr_files:
        warnings_out.append(
            "No decodable HDR/SDR images found under supplied `image_paths`; falling back to synthetic/other data."
        )
        return None, [], {"train_hdr": 0, "train_sdr": 0, "val_files": 0}, warnings_out

    if val_image_paths:
        val_hdr, val_sdr = discover_image_files(list(val_image_paths), filter_decodable=True)
        train_files = hdr_files + sdr_files
        val_files = val_hdr + val_sdr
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
        val_files = val_hdr_split + val_sdr_split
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
        seed=seed,
        deterministic=False,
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
    )
    val_count = max(1, min(int(n_val_seqs), max(len(val_ds), 2)))
    val_seqs = [val_ds.sample_sequence(i) for i in range(val_count)]
    stats = {
        "train_hdr": train_ds.num_hdr_files,
        "train_sdr": train_ds.num_sdr_files,
        "val_files": len(val_ds),
    }
    return train_ds, val_seqs, stats, warnings_out


_ARCH_COMPAT_FIELDS: tuple[str, ...] = (
    "base_dim",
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
    and fallback to procedural HDR sequences when neither is supplied.
    """
    torch.manual_seed(tcfg.seed)
    device = torch.device(tcfg.device)
    mcfg = GlintConfig.preset(tcfg.preset)
    matcher = GlintFlowMatcher(mcfg).to(device)
    init_info: dict[str, Any] | None = None
    if tcfg.init_checkpoint:
        init_info = _load_init_checkpoint(matcher, tcfg.init_checkpoint, device)
    ema_matcher = copy.deepcopy(matcher).to(device)
    optimizer: torch.optim.Optimizer | None = None
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(
                matcher.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay, fused=True
            )
        except (RuntimeError, TypeError):
            optimizer = None
    if optimizer is None:
        try:
            optimizer = torch.optim.AdamW(
                matcher.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay, foreach=True
            )
        except (RuntimeError, TypeError):
            optimizer = torch.optim.AdamW(
                matcher.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
            )
    amp_active = bool(tcfg.use_amp) and (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active) if amp_active else None

    total_steps = max(1, tcfg.stage1_steps + tcfg.stage2_steps + tcfg.stage3_steps)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=tcfg.lr * 0.05)
        if tcfg.cosine_lr
        else None
    )

    warnings_list: list[str] = []
    train_frame_slice: list[int] | None = None
    kpb2_dataset: Kpb2SequenceDataset | None = None
    img_dataset: RealHdrSelfSupervisedDataset | None = None
    val_seqs: list[list[dict[str, Any]]] = []
    img_stats = {"train_hdr": 0, "train_sdr": 0, "val_files": 0}

    if kpb2_paths:
        kpb2_dataset, kpb2_val_seqs, train_frame_slice, split_warns = _split_kpb2_train_val(
            kpb2_paths, val_kpb2_paths
        )
        warnings_list.extend(split_warns)
        val_seqs.extend(kpb2_val_seqs)

    if image_paths:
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
            n_val_seqs=4 if device.type == "cuda" else 2,
        )
        warnings_list.extend(img_warns)
        val_seqs.extend(img_val_seqs)

    if not val_seqs:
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
            for i in range(3 if tcfg.rich_hdr_data else 2)
        ]

    if kpb2_dataset is not None and img_dataset is not None:
        data_source = "kpb2+real_hdr"
    elif kpb2_dataset is not None:
        data_source = "kpb2"
    elif img_dataset is not None:
        data_source = "real_hdr"
    else:
        data_source = "synthetic"

    # Measure FNO spectral mode coverage at the effective training resolution.
    if val_seqs and val_seqs[0] and val_seqs[0][0].get("direct_radiance") is not None:
        eff_h, eff_w = val_seqs[0][0]["direct_radiance"].shape[-2:]
    else:
        eff_h, eff_w = int(tcfg.height), int(tcfg.width)
    active_fno_y = min(mcfg.fno_modes, max(1, (eff_h // 8) // 2 + 1))
    active_fno_x = min(mcfg.fno_modes, max(1, (eff_w // 8) // 2 + 1))
    if mcfg.use_fno_bottleneck and (active_fno_y < mcfg.fno_modes or active_fno_x < mcfg.fno_modes):
        min_side = 16 * max(1, mcfg.fno_modes - 1)
        warnings_list.append(
            f"Resolution {eff_h}x{eff_w} activates only ({active_fno_y}, {active_fno_x})/{mcfg.fno_modes} "
            f"SpectralFnoBlock2d modes at 1/8 scale (use >= {min_side}x{min_side} for full FNO coverage)."
        )

    data_gen = torch.Generator().manual_seed(int(tcfg.seed) + 101)

    def _pick_use_kpb2() -> bool:
        if kpb2_dataset is not None and img_dataset is not None:
            return float(torch.rand((), generator=data_gen).item()) < float(kpb2_mix_ratio)
        return kpb2_dataset is not None

    def fetch_seq(
        step: int,
        *,
        frame_indices: list[int] | None = None,
        use_kpb2: bool | None = None,
    ) -> list[dict[str, Any]]:
        pick_kpb2 = _pick_use_kpb2() if use_kpb2 is None else use_kpb2
        if pick_kpb2 and kpb2_dataset is not None and len(kpb2_dataset) > 0:
            file_idx = int(torch.randint(0, len(kpb2_dataset), (1,), generator=data_gen).item())
            if train_frame_slice is not None:
                allowed = train_frame_slice
                if frame_indices is not None:
                    return [kpb2_dataset.get_frame(file_idx, allowed[i % len(allowed)]) for i in frame_indices]
                return [kpb2_dataset.get_frame(file_idx, t) for t in allowed]
            if frame_indices is not None:
                n_f = kpb2_dataset.num_frames(file_idx)
                return [kpb2_dataset.get_frame(file_idx, i % n_f) for i in frame_indices]
            return kpb2_dataset[file_idx]
        if img_dataset is not None and len(img_dataset) > 0:
            return img_dataset.sample_sequence(step, frame_indices=frame_indices, device="cpu")
        return make_synthetic_sequence(
            tcfg.seq_frames,
            tcfg.height,
            tcfg.width,
            seed=tcfg.seed + step,
            device=device,
            projector=matcher.projector,
            rich_hdr=tcfg.rich_hdr_data,
            frame_indices=frame_indices,
        )

    def fetch_batch(base_step: int) -> dict[str, Any]:
        bs = max(1, int(tcfg.batch_size))
        samples = []
        pick_kpb2 = _pick_use_kpb2()
        if pick_kpb2 and kpb2_dataset is not None and len(kpb2_dataset) > 0:
            for _ in range(bs):
                file_idx = int(torch.randint(0, len(kpb2_dataset), (1,), generator=data_gen).item())
                t_cands = kpb2_dataset.target_frame_indices(file_idx)
                if train_frame_slice is not None:
                    allowed_set = set(train_frame_slice)
                    t_cands = [t for t in t_cands if t in allowed_set] or list(train_frame_slice)
                pick = int(torch.randint(0, len(t_cands), (1,), generator=data_gen).item())
                samples.append(kpb2_dataset.get_frame(file_idx, t_cands[pick]))
            return collate_frame_batch(samples)
        for bi in range(bs):
            f_idx = (base_step + bi) % max(1, int(tcfg.seq_frames))
            seq = fetch_seq(base_step * bs + bi, frame_indices=[f_idx], use_kpb2=False)
            samples.append(seq[0])
        return collate_frame_batch(samples)

    def fetch_seq_batch(base_step: int) -> list[dict[str, Any]]:
        """Fetch and collate up to `batch_size` compatible sequences for batched Stage-2 rollout."""
        bs = max(1, int(tcfg.batch_size))
        pick_kpb2 = _pick_use_kpb2()
        if bs == 1:
            return fetch_seq(base_step, use_kpb2=pick_kpb2)
        seqs = [fetch_seq(base_step * bs + bi, use_kpb2=pick_kpb2) for bi in range(bs)]
        n_frames = len(seqs[0])
        ref_hw = seqs[0][0]["direct_radiance"].shape[-2:]
        if all(
            len(sq) == n_frames
            and sq[0]["direct_radiance"].shape[-2:] == ref_hw
            for sq in seqs
        ):
            return [collate_frame_batch([sq[t] for sq in seqs]) for t in range(n_frames)]
        return seqs[0]

    history: list[dict[str, float]] = []
    val_history: list[dict[str, float]] = []
    global_step = 0
    skipped_nonfinite = 0
    t_start = time.perf_counter()

    def maybe_log_and_val(stage: int, local_step: int, loss_val: float) -> None:
        if tcfg.log_every > 0 and (global_step % tcfg.log_every == 0 or global_step == total_steps):
            lr_now = optimizer.param_groups[0]["lr"]
            elapsed = time.perf_counter() - t_start
            print(
                f"[GLINT {GLINT_MODEL_VERSION} {tcfg.preset} | S{stage} step {local_step + 1} "
                f"({global_step}/{total_steps})] loss={loss_val:.5f} lr={lr_now:.2e} t={elapsed:.1f}s",
                flush=True,
            )
        if tcfg.val_every > 0 and global_step % tcfg.val_every == 0:
            vm = evaluate_matcher(ema_matcher, val_seqs, device, nfe_steps=mcfg.nfe_steps)
            val_history.append({"global_step": float(global_step), **vm})
            matcher.train()

    # Stage 1: Single-frame sub-Nyquist & micro-texture residual flow matching (batched).
    matcher.train()
    for step in range(tcfg.stage1_steps):
        sample = fetch_batch(step)
        l_init, target, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = matcher.compute_training_loss(
            l_init,
            target,
            cond_phys,
            gates,
            sample["mode_id"].to(device),
            canonical_xyz=(
                sample["canonical_xyz"].to(device)
                if sample.get("canonical_xyz") is not None
                else None
            ),
            entity_id=(
                sample["entity_id"].to(device) if sample.get("entity_id") is not None else None
            ),
            paired_refs=sample.get("paired_refs"),
            use_amp=amp_active,
        )
        if math.isfinite(metrics["loss"]):
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if _safe_optimizer_step(
                matcher.parameters(), optimizer, scheduler, tcfg.grad_clip, scaler=scaler
            ):
                _update_ema(ema_matcher, matcher, tcfg.ema_decay, global_step)
            else:
                skipped_nonfinite += 1
        else:
            skipped_nonfinite += 1
        global_step += 1
        history.append({"stage": 1.0, "step": float(global_step), **metrics})
        maybe_log_and_val(1, step, metrics["loss"])

    # Stage 2: Causal multi-frame rollout with motion-warped 4D memory & cuts (batched).
    # Because `prev_mem` is detached between frames, backpropagating `step_loss / n_frames`
    # per frame produces bit-identical gradients while cutting peak VRAM by `seq_frames`x.
    for step in range(tcfg.stage2_steps):
        seq = fetch_seq_batch(100_000 + step)
        optimizer.zero_grad(set_to_none=True)
        prev_mem = None
        n_seq = max(1, len(seq))
        seq_loss_val = 0.0
        seq_finite = True
        for sample in seq:
            cont_list = sample.get("continuities")
            if cont_list is not None:
                if all(c in ("cut", "seek") for c in cont_list):
                    prev_mem = None
                elif prev_mem is not None and any(c in ("cut", "seek") for c in cont_list):
                    keep_m = torch.tensor(
                        [0.0 if c in ("cut", "seek") else 1.0 for c in cont_list],
                        device=device,
                        dtype=prev_mem.dtype,
                    ).view(-1, 1, 1, 1)
                    prev_mem = prev_mem * keep_m
            elif sample.get("continuity") in ("cut", "seek"):
                prev_mem = None
            l_init, target, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
            motion_bwd = sample.get("motion_bwd")
            disocc = sample.get("disocclusion")
            if prev_mem is not None:
                prev_mem = warp_feature_backward(
                    prev_mem.detach(),
                    motion_bwd.to(device) if motion_bwd is not None else None,
                    disocc.to(device) if disocc is not None else None,
                )
            step_loss, metrics, next_mem = matcher.compute_training_loss(
                l_init,
                target,
                cond_phys,
                gates,
                sample["mode_id"].to(device),
                prev_mem=prev_mem,
                canonical_xyz=(
                    sample["canonical_xyz"].to(device)
                    if sample.get("canonical_xyz") is not None
                    else None
                ),
                entity_id=(
                    sample["entity_id"].to(device) if sample.get("entity_id") is not None else None
                ),
                paired_refs=sample.get("paired_refs"),
                return_next_mem=True,
                use_amp=amp_active,
            )
            step_lv = float(step_loss.detach().item())
            if not math.isfinite(step_lv):
                seq_finite = False
                seq_loss_val = step_lv
                break
            scaled_step = step_loss / float(n_seq)
            if scaler is not None:
                scaler.scale(scaled_step).backward()
            else:
                scaled_step.backward()
            seq_loss_val += step_lv / float(n_seq)
            prev_mem = next_mem
        if seq_finite and math.isfinite(seq_loss_val):
            if _safe_optimizer_step(
                matcher.parameters(), optimizer, scheduler, tcfg.grad_clip, scaler=scaler
            ):
                _update_ema(ema_matcher, matcher, tcfg.ema_decay, global_step)
            else:
                skipped_nonfinite += 1
        else:
            optimizer.zero_grad(set_to_none=True)
            skipped_nonfinite += 1
        global_step += 1
        history.append({"stage": 2.0, "step": float(global_step), "loss": seq_loss_val})
        maybe_log_and_val(2, step, seq_loss_val)

    # Stage 3: 1-2 NFE ReFlow straight-trajectory distillation from frozen EMA teacher.
    if tcfg.stage3_steps > 0:
        teacher = copy.deepcopy(ema_matcher).eval()
        for step in range(tcfg.stage3_steps):
            sample = fetch_batch(200_000 + step)
            l_init, _, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
            footage_dev = sample["footage_rgb"].to(device) if sample.get("footage_rgb") is not None else None
            obs_filtered = bool(sample.get("y_obs_already_filtered", False))
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = matcher.compute_reflow_distill_loss(
                teacher,
                l_init,
                cond_phys,
                gates,
                sample["mode_id"].to(device),
                teacher_steps=max(2, mcfg.nfe_steps),
                canonical_xyz=(
                    sample["canonical_xyz"].to(device)
                    if sample.get("canonical_xyz") is not None
                    else None
                ),
                entity_id=(
                    sample["entity_id"].to(device) if sample.get("entity_id") is not None else None
                ),
                paired_refs=sample.get("paired_refs"),
                y_obs_linear=footage_dev,
                y_obs_already_filtered=obs_filtered,
                use_amp=amp_active,
            )
            if math.isfinite(metrics["loss"]):
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if _safe_optimizer_step(
                    matcher.parameters(), optimizer, scheduler, tcfg.grad_clip, scaler=scaler
                ):
                    _update_ema(ema_matcher, matcher, tcfg.ema_decay, global_step)
                else:
                    skipped_nonfinite += 1
            else:
                skipped_nonfinite += 1
            global_step += 1
            history.append({"stage": 3.0, "step": float(global_step), **metrics})
            maybe_log_and_val(3, step, metrics["loss"])

    if val_history and val_history[-1].get("global_step") == float(global_step):
        val_metrics = {k: v for k, v in val_history[-1].items() if k != "global_step"}
    else:
        val_metrics = evaluate_matcher(ema_matcher, val_seqs, device, nfe_steps=mcfg.nfe_steps)
        val_history.append({"global_step": float(global_step), **val_metrics})
    report: dict[str, Any] = {
        "version": GLINT_MODEL_VERSION,
        "preset": tcfg.preset,
        "params": ema_matcher.net.num_parameters(),
        "fp16_mb": round(ema_matcher.net.footprint_bytes_fp16() / (1024 * 1024), 3),
        "init_checkpoint": init_info,
        "data": {
            "source": data_source,
            "kpb2_train_files": len(kpb2_dataset) if kpb2_dataset is not None else 0,
            "image_train_hdr_files": img_stats["train_hdr"],
            "image_train_sdr_files": img_stats["train_sdr"],
            "image_val_files": img_stats["val_files"],
        },
        "fno_active_modes": [active_fno_y, active_fno_x],
        "fno_total_modes": mcfg.fno_modes,
        "warnings": warnings_list,
        "val": val_metrics,
        "steps_run": len(history),
        "skipped_nonfinite_steps": skipped_nonfinite,
        "wall_sec": round(time.perf_counter() - t_start, 2),
        "last_loss": history[-1]["loss"] if history else 0.0,
        "history": history,
        "val_history": val_history,
    }
    if tcfg.out_kmdl:
        export_info = export_glint_to_kmdl(
            ema_matcher.net,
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
