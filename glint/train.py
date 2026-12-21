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
from glint.data import Kpb2SequenceDataset, collate_frame_batch, make_synthetic_sequence
from glint.flow import GlintFlowMatcher
from glint.kmdl import export_glint_to_kmdl
from glint.model import pack_conditioning_tensors, warp_feature_backward
from glint.projector import LogRadianceCodec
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


def _prepare_step_inputs(
    matcher: GlintFlowMatcher,
    sample: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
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
) -> dict[str, float]:
    """Evaluate `matcher` on a fixed validation suite against `L_init` baseline."""
    matcher.eval()
    mse_init = 0.0
    mse_pred = 0.0
    max_obs_err = 0.0
    rel_hdr_ewa_err = 0.0
    count = 0
    for seq in val_sequences:
        prev_mem = None
        for sample in seq:
            if sample.get("continuity") in ("cut", "seek"):
                prev_mem = None
            l_init, target, cond_phys, gates = _prepare_step_inputs(matcher, sample, device)
            motion_bwd = sample.get("motion_bwd")
            disocc = sample.get("disocclusion")
            if prev_mem is not None:
                prev_mem = warp_feature_backward(
                    prev_mem,
                    motion_bwd.to(device) if motion_bwd is not None else None,
                    disocc.to(device) if disocc is not None else None,
                )
            footage_dev = sample["footage_rgb"].to(device) if sample.get("footage_rgb") is not None else None
            obs_filtered = bool(sample.get("y_obs_already_filtered", False))
            pred, next_mem = matcher.sample_ode(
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
            )
            prev_mem = next_mem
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


def train_glint(
    tcfg: TrainConfig,
    *,
    kpb2_paths: list[str | Path] | None = None,
) -> tuple[GlintFlowMatcher, dict[str, Any]]:
    """Run the full 3-stage GLINT 0002 curriculum (Stage 1 -> Stage 2 -> Stage 3 ReFlow)."""
    torch.manual_seed(tcfg.seed)
    device = torch.device(tcfg.device)
    mcfg = GlintConfig.preset(tcfg.preset)
    matcher = GlintFlowMatcher(mcfg).to(device)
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

    dataset = Kpb2SequenceDataset(kpb2_paths) if kpb2_paths else None
    val_seqs = (
        [dataset[i] for i in range(min(3, len(dataset)))]
        if dataset is not None and len(dataset) > 0
        else [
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
    )

    def fetch_seq(step: int, *, frame_indices: list[int] | None = None) -> list[dict[str, Any]]:
        if dataset is not None and len(dataset) > 0:
            seq = dataset[step % len(dataset)]
            if frame_indices is not None:
                return [seq[i % len(seq)] for i in frame_indices]
            return seq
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
        for bi in range(bs):
            f_idx = (base_step + bi) % max(1, int(tcfg.seq_frames))
            seq = fetch_seq(base_step * bs + bi, frame_indices=[f_idx])
            samples.append(seq[0])
        return collate_frame_batch(samples)

    def fetch_seq_batch(base_step: int) -> list[dict[str, Any]]:
        """Fetch and collate up to `batch_size` compatible sequences for batched Stage-2 rollout."""
        bs = max(1, int(tcfg.batch_size))
        if bs == 1:
            return fetch_seq(base_step)
        seqs = [fetch_seq(base_step * bs + bi) for bi in range(bs)]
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
    for step in range(tcfg.stage2_steps):
        seq = fetch_seq_batch(100_000 + step)
        optimizer.zero_grad(set_to_none=True)
        prev_mem = None
        total_loss = torch.zeros((), device=device)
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
            total_loss = total_loss + step_loss / max(1, len(seq))
            prev_mem = next_mem
        lv = float(total_loss.detach().item())
        if math.isfinite(lv):
            if scaler is not None:
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()
            if _safe_optimizer_step(
                matcher.parameters(), optimizer, scheduler, tcfg.grad_clip, scaler=scaler
            ):
                _update_ema(ema_matcher, matcher, tcfg.ema_decay, global_step)
            else:
                skipped_nonfinite += 1
        else:
            skipped_nonfinite += 1
        global_step += 1
        history.append({"stage": 2.0, "step": float(global_step), "loss": lv})
        maybe_log_and_val(2, step, lv)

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
