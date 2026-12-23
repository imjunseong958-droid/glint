"""Posterior v2 (`/v2`) HTTP Server, GLINT Adapter, and CLI for Industrial Kerf.

Speaks the exact Industrial Kerf Posterior v2 wire protocol (`X-Kerf-Posterior-Version: 2`)
defined in `industrial-kerf/crates/core/kerf-generate-api/src/posterior.rs`:
  - `GET  /v2/capabilities`
  - `HEAD / GET / PUT /v2/slabs/{sha256}`
  - `POST /v2/sessions`
  - `POST /v2/sessions/{id}/stream`  (chunked KPRS response frames, 1-frame latency)
  - `DELETE /v2/sessions/{id}`
  - `POST /v2/posterior`             (batch `.kpb2` file -> `.kpb2` file)
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.server
import json
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from glint import kpb2
from glint.baseline import compute_metric_nyquist_base, nothing_drawn, observed_with_light, open_share
from glint.canonical_ref import PairedRefTensor
from glint.data import effective_policy, is_precision_weighted_anisotropy, normalize_anisotropy_by_precision
from glint.flow import GlintFlowMatcher
from glint.kmdl import export_glint_to_kmdl, extract_physics_config, load_glint_from_kmdl
from glint.model import pack_conditioning_tensors, warp_feature_backward, warp_unit_noise_backward
from glint.projector import LogRadianceCodec
from glint.spec import (
    GLINT_MODES,
    GLINT_MODEL_VERSION,
    GLINT_OPTIONAL_TENSORS,
    GLINT_OUTPUT_TENSORS,
    GLINT_PHYSICS_MODES,
    GLINT_PHYSICS_OPTIONAL_TENSORS,
    GLINT_PHYSICS_OUTPUT_TENSORS,
    GLINT_PHYSICS_REQUIRED_TENSORS,
    GLINT_POSTERIOR_PROTOCOL_VERSION,
    GLINT_REQUIRED_TENSORS,
    GLINT_SENSOR_MODALITIES,
    MODE_TO_ID,
    GlintConfig,
    GlintPhysicsConfig,
)

VERSION_HEADER = "X-Kerf-Posterior-Version"
FRAMES_CONTENT_TYPE = "application/x-kerf-posterior-frames"
KPB2_CONTENT_TYPE = "application/x-kerf-kpb2"
MAX_REQUEST_BYTES = 512 << 20
SLAB_PATH = re.compile(r"^/v2/slabs/([^/]+)$")
SESSION_PATH = re.compile(r"^/v2/sessions/([A-Za-z0-9_-]{1,64})$")
STREAM_PATH = re.compile(r"^/v2/sessions/([A-Za-z0-9_-]{1,64})/stream$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class Refused(Exception):
    """Protocol or frame refusal returned as HTTP 400 / response error."""


def merge_patch(target: Any, patch: Any) -> Any:
    """RFC 7386 JSON Merge Patch for incremental Stream C session updates."""
    if not isinstance(patch, dict):
        return patch
    merged = dict(target) if isinstance(target, dict) else {}
    for key, val in patch.items():
        if val is None:
            merged.pop(key, None)
        else:
            merged[key] = merge_patch(merged.get(key), val)
    return merged


class GlintPosteriorAdapter:
    """Posterior v2 render model adapter running GLINT 0002 on CPU or CUDA."""

    NAME = "glint"

    def __init__(
        self,
        cfg: GlintConfig | None = None,
        *,
        kmdl_path: str | Path | None = None,
        device: str | torch.device | None = None,
        amp: bool = False,
    ) -> None:
        self.amp = bool(amp)  # The net in half precision, on CUDA.
        dev_str = str(device) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev_str)
        self.checkpoint_loaded = False
        self.physics_cfg: GlintPhysicsConfig | None = None

        if kmdl_path is not None and str(kmdl_path).strip() != "":
            k_path = Path(kmdl_path)
            if not k_path.is_file():
                raise FileNotFoundError(f"GLINT .kmdl checkpoint not found: {k_path}")
            loaded_cfg, state_dict, manifest = load_glint_from_kmdl(k_path, device=self.device)
            self.cfg = loaded_cfg
            self.physics_cfg = extract_physics_config(manifest)
            self.matcher = GlintFlowMatcher(self.cfg).to(self.device)
            missing, _ = self.matcher.net.load_state_dict(state_dict, strict=False)
            if missing:
                raise ValueError(
                    f"incompatible GLINT .kmdl checkpoint `{k_path}` missing {len(missing)} keys (e.g. {missing[:3]})"
                )
            self.checkpoint_loaded = True
        else:
            preset = os.environ.get("GLINT_PRESET", "research")
            self.cfg = cfg or GlintConfig.preset(preset)
            self.matcher = GlintFlowMatcher(self.cfg).to(self.device)
        self.matcher.eval()

    @property
    def capabilities(self) -> dict[str, Any]:
        return {
            "name": self.NAME,
            "about": (
                f"GLINT {GLINT_MODEL_VERSION}: Geometric Log-radiance Invariant Nyquist Transport "
                "(exact SPD Metric-Nyquist null-space projector, FNO-2D bottleneck, canonical_xyz "
                "paired_refs cross-attention, 1-4 NFE ODE, bit-exact observed-pixel lock)"
            ),
            "modes": list(GLINT_MODES),
            "supported_chunk_frames": [1, 4, 8],
            "supports_two_stage_switch": False,
            "max_size": [4096, 4096],
            "required": list(GLINT_REQUIRED_TENSORS),
            "optional": list(GLINT_OPTIONAL_TENSORS),
            "outputs": list(GLINT_OUTPUT_TENSORS),
            "extra": {
                "version": GLINT_MODEL_VERSION,
                "params": self.matcher.net.num_parameters(),
                "default_nfe": self.cfg.nfe_steps,
                "device": str(self.device),
                "checkpoint_loaded": self.checkpoint_loaded,
                "linear_hdr_tangent": self.cfg.linear_hdr_tangent,
                "strang_fix_ewa": self.cfg.strang_fix_ewa,
                "fisher_exposure_norm": self.cfg.fisher_exposure_norm,
                "dual_woodbury_proj": self.cfg.dual_woodbury_proj,
                "frozen_tangent_bridge": self.cfg.frozen_tangent_bridge,
                "gn_retract_steps": self.cfg.gn_retract_steps,
                "trust": list(self.cfg.trust),
            },
        }

    def new_state(self) -> dict[str, Any]:
        return {"mem": None, "raw_noise": None, "frames": 0, "bank": {}}

    def _decode_tensor(
        self,
        tensors: dict[str, tuple[dict[str, Any], bytes]],
        name: str,
        height: int,
        width: int,
        channels: int,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor | None:
        if name not in tensors:
            return None
        entry, data = tensors[name]
        if entry["shape"] != [1, height, width, channels]:
            raise Refused(f"`{name}` is not one frame of {width}x{height}x{channels}")
        arr = kpb2.unpack_array(entry["dtype"], data, [1, height, width, channels])
        if dtype.is_floating_point:
            ten = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))
        else:
            ten = torch.from_numpy(np.array(arr, dtype=np.int64, copy=True))
        return ten.permute(0, 3, 1, 2).contiguous().to(device=self.device, dtype=dtype)

    def _resolve_paired_refs(
        self,
        stream_c: dict[str, Any],
        slab_reader: Any | None,
    ) -> list[PairedRefTensor]:
        if slab_reader is None:
            return []
        out: list[PairedRefTensor] = []
        for pref in stream_c.get("paired_refs") or []:
            size = pref.get("size")
            if not size or len(size) != 2:
                continue
            rw, rh = int(size[0]), int(size[1])
            rgb_raw = slab_reader(pref.get("ref_rgb"))
            xyz_raw = slab_reader(pref.get("ref_canonical_xyz"))
            if rgb_raw is None or xyz_raw is None:
                continue
            rgb_arr = kpb2.unpack_array("f16", rgb_raw, [1, rh, rw, 3]).astype(np.float32)
            xyz_arr = kpb2.unpack_array("f32", xyz_raw, [1, rh, rw, 3]).astype(np.float32)
            mask_t = None
            mask_sha = pref.get("ref_mask")
            if mask_sha:
                m_raw = slab_reader(mask_sha)
                if m_raw is not None:
                    m_arr = kpb2.unpack_array("u8", m_raw, [1, rh, rw, 1]).astype(np.float32) / 255.0
                    mask_t = torch.from_numpy(m_arr).permute(0, 3, 1, 2).contiguous().to(self.device)
            out.append(
                PairedRefTensor(
                    entity_id=int(pref.get("entity_id", 0)),
                    ref_rgb=torch.from_numpy(rgb_arr).permute(0, 3, 1, 2).contiguous().to(self.device),
                    ref_canonical_xyz=torch.from_numpy(xyz_arr).permute(0, 3, 1, 2).contiguous().to(self.device),
                    ref_mask=mask_t,
                )
            )
        return out

    def step(
        self,
        state: dict[str, Any],
        stream_c: dict[str, Any],
        continuity: str,
        size: tuple[int, int],
        tensors: dict[str, tuple[dict[str, Any], bytes]],
        *,
        slab_reader: Any | None = None,
    ) -> tuple[list[dict[str, Any]], float | None, dict[str, Any]]:
        width, height = int(size[0]), int(size[1])
        if "direct_radiance" not in tensors:
            raise Refused("frame is missing required `direct_radiance` tensor")

        flushed = continuity in ("cut", "seek")
        if flushed:
            state["mem"] = None
            state["raw_noise"] = None
            state["frames"] = 0

        direct_t = self._decode_tensor(tensors, "direct_radiance", height, width, 3)
        ind_diff_t = self._decode_tensor(tensors, "indirect_diffuse", height, width, 3)
        ind_spec_t = self._decode_tensor(tensors, "indirect_specular", height, width, 3)
        vol_t = self._decode_tensor(tensors, "volume_radiance", height, width, 3)
        sss_t = self._decode_tensor(tensors, "sss_radiance", height, width, 3)
        albedo_t = self._decode_tensor(tensors, "albedo", height, width, 3)
        footage_t = self._decode_tensor(tensors, "footage_rgb", height, width, 3)
        alpha_t = self._decode_tensor(tensors, "footage_alpha", height, width, 1)
        normals_t = self._decode_tensor(tensors, "normals_cam", height, width, 3)
        depth_t = self._decode_tensor(tensors, "depth", height, width, 1)
        pbr_t = self._decode_tensor(tensors, "pbr", height, width, 4)
        precision_t = self._decode_tensor(tensors, "precision", height, width, 1)
        anisotropy_t = self._decode_tensor(tensors, "anisotropy", height, width, 3)
        motion_bwd_t = self._decode_tensor(tensors, "motion_bwd", height, width, 2)
        # Of what is remembered, which a cut leaves nothing of: 0 there, as in training.
        disocc_t = None if flushed else self._decode_tensor(tensors, "disocclusion", height, width, 1)
        canon_t = self._decode_tensor(tensors, "canonical_xyz", height, width, 3)
        entity_t = self._decode_tensor(tensors, "entity_id", height, width, 1, dtype=torch.long)

        policy = effective_policy(stream_c)
        mode = str(policy.get("mode", "forward"))
        mode_idx = MODE_TO_ID.get(mode, 0)
        threshold = policy.get("preserve_observed_min_precision")
        use_nyquist = bool(policy.get("use_metric_nyquist_gating", True))
        direct_is_beauty = bool(policy.get("direct_radiance_is_beauty", False))
        harmonize_obs = bool(policy.get("harmonize_delta_on_observed", False))
        if bool(policy.get("anisotropy_is_precision_weighted", False)):
            anisotropy_t = normalize_anisotropy_by_precision(anisotropy_t, precision_t)
        nfe = int(policy.get("glint_nfe", policy.get("bridge_nfe", self.cfg.nfe_steps)))
        noise_scale_raw = policy.get("glint_noise_scale")
        noise_scale = float(noise_scale_raw) if noise_scale_raw is not None else None

        gates = self.matcher.projector.build_gates(
            precision_t,
            anisotropy_t,
            (height, width),
            1,
            self.device,
            torch.float32,
            preserve_threshold=threshold,
            use_nyquist=use_nyquist,
        )

        obs_filtered = bool(policy.get("y_obs_already_filtered", False))
        l_init_t, conf_t, base_info = compute_metric_nyquist_base(
            direct_t,
            indirect_diffuse=ind_diff_t,
            indirect_specular=ind_spec_t,
            volume_radiance=vol_t,
            sss_radiance=sss_t,
            footage_rgb=footage_t,
            footage_alpha=alpha_t,
            gates=gates,
            projector=self.matcher.projector,
            mode=mode,
            direct_is_beauty=direct_is_beauty,
            harmonize_delta_on_observed=harmonize_obs,
            y_obs_already_filtered=obs_filtered,
        )
        gates["open"] = open_share(depth_t)
        gates["nothing"] = nothing_drawn(
            l_init_t,
            depth_t,
            gates=gates,
            mode=mode,
            footage_rgb=footage_t,
            footage_alpha=alpha_t,
        )

        cond_phys = pack_conditioning_tensors(
            LogRadianceCodec.encode(l_init_t),
            indirect_diffuse=ind_diff_t,
            indirect_specular=ind_spec_t,
            volume_radiance=vol_t,
            sss_radiance=sss_t,
            albedo=albedo_t,
            normals_cam=normals_t,
            depth=depth_t,
            pbr=pbr_t,
            disocclusion=disocc_t,
            gates=gates,
        )

        prev_mem = state["mem"]
        if prev_mem is not None and tuple(prev_mem.shape[-2:]) == (height, width):
            prev_mem = warp_feature_backward(prev_mem, motion_bwd_t, disocc_t)
        else:
            prev_mem = None

        prev_raw_noise = state.get("raw_noise")
        warped_noise = None
        if prev_raw_noise is not None and tuple(prev_raw_noise[0].shape[-2:]) == (height, width):
            warped_noise = (
                warp_unit_noise_backward(prev_raw_noise[0], motion_bwd_t, disocc_t),
                warp_unit_noise_backward(prev_raw_noise[1], motion_bwd_t, disocc_t),
            )

        paired_refs = self._resolve_paired_refs(stream_c, slab_reader)
        retract_obs = None
        if footage_t is not None and not (mode == "harmonize" and harmonize_obs):
            retract_obs = observed_with_light(
                footage_t,
                [ind_diff_t, ind_spec_t, vol_t, sss_t],
                mode=mode,
                gates=gates,
                projector=self.matcher.projector,
                y_obs_already_filtered=obs_filtered,
            )
        out_rgb_t, next_mem, next_raw_noise = self.matcher.sample_ode(
            l_init_t,
            cond_phys,
            gates,
            torch.tensor([mode_idx], device=self.device, dtype=torch.long),
            prev_mem=prev_mem,
            canonical_xyz=canon_t,
            entity_id=entity_t,
            paired_refs=paired_refs,
            steps=nfe,
            y_obs_linear=retract_obs,
            y_obs_already_filtered=obs_filtered,
            noise_scale=noise_scale,
            raw_noise_pair=warped_noise,
            return_raw_noise=True,
            use_amp=self.amp,
        )

        if continuity not in ("drag_preview", "edit_delta"):
            state["mem"] = next_mem
            state["raw_noise"] = next_raw_noise
            state["frames"] += 1

        # Zero-copy NumPy f16 packing + bit-exact observed-pixel copy on hard-locked mask.
        out_np = out_rgb_t.detach().cpu().permute(0, 2, 3, 1).numpy().astype(np.float16)
        conf_np = conf_t.detach().cpu().permute(0, 2, 3, 1).numpy().astype(np.float16)

        hard_lock_np = gates["hard_lock"].detach().cpu().numpy()[0, 0]  # [H, W] bool
        apply_hard_copy = (
            "footage_rgb" in tensors
            and threshold is not None
            and precision_t is not None
            and not (mode == "harmonize" and harmonize_obs)
        )
        preserved_count = 0
        rms: float | None = None
        if apply_hard_copy:
            foot_entry, foot_raw = tensors["footage_rgb"]
            foot_dt = str(foot_entry.get("dtype", "f16")).lower()
            foot_arr = kpb2.unpack_array(foot_dt, foot_raw, [1, height, width, 3])
            footage_f16 = foot_arr if foot_dt == "f16" else foot_arr.astype(np.float16)
            out_u16 = out_np.view(np.uint16).copy()
            foot_u16 = np.ascontiguousarray(footage_f16).view(np.uint16)
            out_u16[0, hard_lock_np, :] = foot_u16[0, hard_lock_np, :]
            rgb_bytes = np.ascontiguousarray(out_u16).tobytes()
            preserved_count = int(hard_lock_np.sum())
            rms = 0.0
        else:
            rgb_bytes = np.ascontiguousarray(out_np).tobytes()
            if threshold is not None and footage_t is not None and precision_t is not None:
                obs_mask = (precision_t >= float(threshold)).expand_as(out_rgb_t)
                if bool(obs_mask.any()):
                    diff = (out_rgb_t - footage_t)[obs_mask]
                    finite = diff[torch.isfinite(diff)]
                    rms = float(math.sqrt(float((finite * finite).mean().item()))) if finite.numel() else 0.0
                else:
                    rms = 0.0

        for entity in stream_c.get("entities") or []:
            if isinstance(entity, dict) and "inst_id" in entity:
                state["bank"].setdefault(f"inst:{entity['inst_id']}", {"seen": 0})["seen"] += 1
        for ref in stream_c.get("paired_refs") or []:
            if isinstance(ref, dict) and "ref_rgb" in ref:
                state["bank"].setdefault(f"ref:{ref['ref_rgb']}", {"seen": 0})["seen"] += 1

        outputs = [
            {
                "name": "hdr_linear_rgb",
                "dtype": "f16",
                "shape": [1, height, width, 3],
                "data": rgb_bytes,
            },
            {
                "name": "confidence",
                "dtype": "f16",
                "shape": [1, height, width, 1],
                "data": np.ascontiguousarray(conf_np).tobytes(),
            },
        ]
        said = {
            "glint": {
                "version": GLINT_MODEL_VERSION,
                "flushed": flushed,
                "short_term_frames": state["frames"],
                "long_term_entries": len(state["bank"]),
                "preserved_pixels": preserved_count,
                "paired_refs_used": len(paired_refs),
                "nfe": nfe,
                "checkpoint_loaded": self.checkpoint_loaded,
                "base": base_info,
            }
        }
        return outputs, rms, said


class GlintPhysicsAdapter:
    """Posterior v2 adapter hosting `GLINT-Physics` (`glint-physics`) Real2Sim inverse solver.

    Accepts physical sensor packets (`ir_temperature`, `obs_values`, `tactile_normal`, `tactile_shear`,
    `lidar_range`, `force_torque`, `acoustic_pressure`) alongside optional `pde_state_nom`,
    `obs_variance`, `obs_mask`, and `source_prior_var`, fuses multiple sensor tensors in the same
    packet via `CompositeSensorOperator`, solves the Physics-Metric Dual Woodbury inverse PDE system
    (`A = L_obs K^{-1}`), and emits PDE-certified `pde_state_posterior`, `pde_source_posterior`,
    `pde_uncertainty` (state variance, `"state units squared"`), `pde_residual` (normalized per-node
    relative L2 residual contribution), and `confidence`.
    """

    NAME = "glint-physics"
    _SENSOR_TENSORS: tuple[tuple[str, str, int], ...] = (
        ("ir_temperature", "ir_thermography", 1),
        ("obs_values", "ir_thermography", 1),
        ("tactile_normal", "tactile_array", 1),
        ("tactile_shear", "tactile_array", 2),
        ("lidar_range", "lidar", 1),
        ("force_torque", "force_torque", 6),
        ("acoustic_pressure", "acoustic_mic", 1),
    )

    def __init__(
        self,
        cfg: GlintPhysicsConfig | None = None,
        *,
        kmdl_path: str | Path | None = None,
        device: str | torch.device | None = None,
        max_model_cache: int = 8,
    ) -> None:
        loaded_phys: GlintPhysicsConfig | None = None
        if cfg is None and kmdl_path is not None and str(kmdl_path).strip() != "":
            k_path = Path(kmdl_path)
            if not k_path.is_file():
                raise FileNotFoundError(f"GLINT .kmdl checkpoint not found: {k_path}")
            _, _, manifest = load_glint_from_kmdl(k_path, device="cpu")
            loaded_phys = extract_physics_config(manifest)
        self.cfg = cfg or loaded_phys or GlintPhysicsConfig()
        dev_str = str(device) if device is not None else "cpu"
        self.device = torch.device(dev_str)
        self._model_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._max_model_cache = max(1, int(max_model_cache))

    @property
    def capabilities(self) -> dict[str, Any]:
        return {
            "name": self.NAME,
            "about": (
                f"GLINT-Physics {GLINT_MODEL_VERSION}: Universal Observation-Space Posterior & "
                "Real2Sim Bridge (Physics-Metric Dual Woodbury A = L_obs K^{-1}, exact PDE "
                "conservation < 1e-10, active-set physical passivity, multi-modal sensors)"
            ),
            "modes": list(GLINT_PHYSICS_MODES),
            "supported_chunk_frames": [1, 4, 8],
            "supports_two_stage_switch": False,
            "max_size": [4096, 4096],
            "required": list(GLINT_PHYSICS_REQUIRED_TENSORS),
            "optional": list(GLINT_PHYSICS_OPTIONAL_TENSORS),
            "outputs": list(GLINT_PHYSICS_OUTPUT_TENSORS),
            "extra": {
                "version": GLINT_MODEL_VERSION,
                "modalities": list(GLINT_SENSOR_MODALITIES),
                "physics_config": self.cfg.to_dict(),
            },
        }

    def new_state(self) -> dict[str, Any]:
        return {"frames": 0, "prev_state": None, "bank": {}}

    @staticmethod
    def _unpack_f32(
        tensors: dict[str, tuple[dict[str, Any], bytes]],
        name: str,
    ) -> np.ndarray | None:
        if name not in tensors:
            return None
        entry, data = tensors[name]
        arr = kpb2.unpack_array(entry["dtype"], data, entry["shape"])
        return np.array(arr, dtype=np.float32, copy=True)

    def _get_or_build_model(
        self,
        height: int,
        width: int,
        k_node: np.ndarray | float,
        robin_h: np.ndarray | float,
        dx: float,
    ) -> tuple[Any, bool]:
        """Cache `ExteriorDiffusionOperator` (and its sparse LU factorization) across frames."""
        from glint.physics_posterior import ExteriorDiffusionOperator

        if isinstance(k_node, np.ndarray):
            k_arr = np.ascontiguousarray(k_node, dtype=np.float64).reshape(height, width)
            k_key: tuple[Any, ...] = ("arr", hashlib.blake2b(k_arr.tobytes(), digest_size=16).digest())
            k_arg: np.ndarray | float = k_arr
        else:
            k_f = float(k_node)
            k_key = ("scalar", k_f)
            k_arg = k_f

        if isinstance(robin_h, np.ndarray):
            h_arr = np.ascontiguousarray(robin_h, dtype=np.float64).reshape(-1)
            h_key: tuple[Any, ...] = ("arr", hashlib.blake2b(h_arr.tobytes(), digest_size=16).digest())
            h_arg: np.ndarray | float = h_arr
        else:
            h_f = float(robin_h)
            h_key = ("scalar", h_f)
            h_arg = h_f

        cache_key = (int(height), int(width), k_key, h_key, float(dx))
        with self._cache_lock:
            cached = self._model_cache.get(cache_key)
            if cached is not None:
                self._model_cache.move_to_end(cache_key)
                return cached, True

        model = ExteriorDiffusionOperator((height, width), k_arg, robin_h=h_arg, dx=float(dx))
        with self._cache_lock:
            self._model_cache[cache_key] = model
            self._model_cache.move_to_end(cache_key)
            while len(self._model_cache) > self._max_model_cache:
                self._model_cache.popitem(last=False)
        return model, False

    @staticmethod
    def _add_fd_x(row_mat: np.ndarray, row_idx: int, y: int, x: int, width: int, scale: float) -> None:
        if width <= 1:
            return
        xp = min(x + 1, width - 1)
        xm = max(x - 1, 0)
        denom = float(xp - xm)
        if denom <= 0.0:
            return
        w_val = scale / denom
        row_mat[row_idx, y * width + xp] += w_val
        row_mat[row_idx, y * width + xm] -= w_val

    @staticmethod
    def _add_fd_y(row_mat: np.ndarray, row_idx: int, y: int, x: int, height: int, width: int, scale: float) -> None:
        if height <= 1:
            return
        yp = min(y + 1, height - 1)
        ym = max(y - 1, 0)
        denom = float(yp - ym)
        if denom <= 0.0:
            return
        w_val = scale / denom
        row_mat[row_idx, yp * width + x] += w_val
        row_mat[row_idx, ym * width + x] -= w_val

    @classmethod
    def _build_tactile_shear_operator(
        cls,
        height: int,
        width: int,
        y_arr: np.ndarray,
        *,
        dx: float,
        mask_arr: np.ndarray | None,
        sig_vec: float | torch.Tensor,
    ) -> tuple[Any, torch.Tensor]:
        """Build exact 2-channel tangential gradient/shear operator `(du/dx, du/dy)` for `tactile_shear`."""
        from glint.operators import LinearMatrixOperator

        _, oh, ow, _ = y_arr.shape
        n = height * width
        inv_dx = 1.0 / max(float(dx), 1e-12)
        if mask_arr is not None and mask_arr.shape[1:3] == (oh, ow) and (oh, ow) == (height, width):
            valid_2d = mask_arr[0, :, :, 0] > 0
            ys_idx, xs_idx = np.nonzero(valid_2d)
            if ys_idx.size == 0:
                raise Refused("`obs_mask` contains zero observed elements for `tactile_shear`")
            m_taxels = int(ys_idx.size)
            mat = np.zeros((2 * m_taxels, n), dtype=np.float64)
            for k, (yi, xi) in enumerate(zip(ys_idx.tolist(), xs_idx.tolist())):
                cls._add_fd_x(mat, 2 * k, yi, xi, width, inv_dx)
                cls._add_fd_y(mat, 2 * k + 1, yi, xi, height, width, inv_dx)
            y_vec = torch.from_numpy(y_arr[0, ys_idx, xs_idx, :].reshape(-1).astype(np.float64))
            if isinstance(sig_vec, torch.Tensor) and sig_vec.numel() == 2 * height * width:
                sig_2d = sig_vec.reshape(height, width, 2)
                sig_eff: float | torch.Tensor = sig_2d[
                    torch.from_numpy(ys_idx), torch.from_numpy(xs_idx), :
                ].reshape(-1)
            else:
                sig_eff = sig_vec
            return LinearMatrixOperator(torch.from_numpy(mat), sigma_obs=sig_eff, modality="tactile_array"), y_vec

        if height % oh != 0 or width % ow != 0:
            raise Refused(
                f"sensor `tactile_shear` shape {ow}x{oh} does not evenly divide state size {width}x{height}"
            )
        sy, sx = height // oh, width // ow
        inv_area = 1.0 / float(sy * sx)
        mat = np.zeros((2 * oh * ow, n), dtype=np.float64)
        for by in range(oh):
            for bx in range(ow):
                base = (by * ow + bx) * 2
                for y in range(by * sy, (by + 1) * sy):
                    for x in range(bx * sx, (bx + 1) * sx):
                        cls._add_fd_x(mat, base, y, x, width, inv_area * inv_dx)
                        cls._add_fd_y(mat, base + 1, y, x, height, width, inv_area * inv_dx)
        y_vec = torch.from_numpy(y_arr.reshape(-1).astype(np.float64))
        return LinearMatrixOperator(torch.from_numpy(mat), sigma_obs=sig_vec, modality="tactile_array"), y_vec

    @classmethod
    def _build_force_torque_operator(
        cls,
        height: int,
        width: int,
        y_arr: np.ndarray,
        *,
        dx: float,
        sig_vec: float | torch.Tensor,
    ) -> tuple[Any, torch.Tensor]:
        """Build exact 6-axis wrench moment projection `(fx, fy, fz, tx, ty, tz)` for `force_torque`."""
        from glint.operators import LinearMatrixOperator

        _, oh, ow, _ = y_arr.shape
        if height % oh != 0 or width % ow != 0:
            raise Refused(
                f"sensor `force_torque` shape {ow}x{oh} does not evenly divide state size {width}x{height}"
            )
        sy, sx = height // oh, width // ow
        n = height * width
        inv_area = 1.0 / float(sy * sx)
        inv_dx = 1.0 / max(float(dx), 1e-12)
        mat = np.zeros((6 * oh * ow, n), dtype=np.float64)
        for by in range(oh):
            y0, y1 = by * sy, (by + 1) * sy
            cy = 0.5 * float(y0 + y1 - 1)
            for bx in range(ow):
                x0, x1 = bx * sx, (bx + 1) * sx
                cx = 0.5 * float(x0 + x1 - 1)
                base = (by * ow + bx) * 6
                for y in range(y0, y1):
                    ry = (float(y) - cy) * float(dx)
                    for x in range(x0, x1):
                        rx = (float(x) - cx) * float(dx)
                        idx = y * width + x
                        # fx, fy: tangential gradient resultants
                        cls._add_fd_x(mat, base + 0, y, x, width, inv_area * inv_dx)
                        cls._add_fd_y(mat, base + 1, y, x, height, width, inv_area * inv_dx)
                        # fz: normal force resultant; tx, ty: roll/pitch moments r x (0, 0, fz)
                        mat[base + 2, idx] += inv_area
                        mat[base + 3, idx] += inv_area * ry
                        mat[base + 4, idx] += -inv_area * rx
                        # tz: yaw torsional moment (rx * fy - ry * fx)
                        cls._add_fd_y(mat, base + 5, y, x, height, width, inv_area * rx * inv_dx)
                        cls._add_fd_x(mat, base + 5, y, x, width, -inv_area * ry * inv_dx)
        y_vec = torch.from_numpy(y_arr.reshape(-1).astype(np.float64))
        return LinearMatrixOperator(torch.from_numpy(mat), sigma_obs=sig_vec, modality="force_torque"), y_vec

    def step(
        self,
        state: dict[str, Any],
        stream_c: dict[str, Any],
        continuity: str,
        size: tuple[int, int],
        tensors: dict[str, tuple[dict[str, Any], bytes]],
        *,
        slab_reader: Any | None = None,
    ) -> tuple[list[dict[str, Any]], float | None, dict[str, Any]]:
        from glint.operators import (
            BlockAverageSensorOperator,
            CompositeSensorOperator,
            LinearMatrixOperator,
            PointProbeOperator,
        )
        from glint.physics_posterior import PhysicsPosteriorEngine

        _ = slab_reader
        width, height = int(size[0]), int(size[1])
        flushed = continuity in ("cut", "seek")
        if flushed:
            state["prev_state"] = None
            state["frames"] = 0

        present_sensors: list[tuple[str, str, int]] = [
            (cand_name, cand_mod, exp_c)
            for cand_name, cand_mod, exp_c in self._SENSOR_TENSORS
            if cand_name in tensors
        ]
        if not present_sensors:
            raise Refused(
                "glint-physics frame requires at least one physical sensor tensor "
                "(e.g. `ir_temperature`, `obs_values`, `tactile_normal`, `tactile_shear`, "
                "`lidar_range`, `force_torque`, `acoustic_pressure`)"
            )

        policy = effective_policy(stream_c)
        phys_extra: dict[str, Any] = {}
        if isinstance(stream_c.get("extra"), dict):
            phys_extra.update(stream_c["extra"])
        if isinstance(policy.get("extra"), dict):
            phys_extra.update(policy["extra"])
        if isinstance(phys_extra.get("physics"), dict):
            phys_extra = {**phys_extra, **phys_extra["physics"]}

        var_arr = self._unpack_f32(tensors, "obs_variance")
        mask_entry = tensors.get("obs_mask")
        mask_arr = (
            kpb2.unpack_array(mask_entry[0]["dtype"], mask_entry[1], mask_entry[0]["shape"])
            if mask_entry is not None
            else None
        )
        nom_arr = self._unpack_f32(tensors, "pde_state_nom")
        prior_var_arr = self._unpack_f32(tensors, "source_prior_var")

        default_mod = "composite" if len(present_sensors) > 1 else present_sensors[0][1]
        sigma_obs_cfg = float(phys_extra.get("sigma_obs", self.cfg.sigma_obs))
        step_cfg = GlintPhysicsConfig.from_dict(
            {
                **self.cfg.to_dict(),
                **{k: v for k, v in phys_extra.items() if k in self.cfg.to_dict()},
                "modality": str(phys_extra.get("modality", default_mod)),
                "sigma_obs": sigma_obs_cfg,
            }
        )

        # Build or reuse cached Exterior-GENERIC diffusion operator `K = d0^T star1(k) d0 + star0(h)`.
        k_val = phys_extra.get("conductivity", 1.0)
        k_node = np.asarray(k_val, dtype=np.float64) if isinstance(k_val, (list, tuple)) else float(k_val)
        robin_val = phys_extra.get("robin_h", 0.08)
        robin_h: np.ndarray | float = (
            np.asarray(robin_val, dtype=np.float64) if isinstance(robin_val, (list, tuple)) else float(robin_val)
        )
        dx = float(phys_extra.get("dx", 1.0))
        model, cache_hit = self._get_or_build_model(height, width, k_node, robin_h, dx)

        sensor_sigmas = phys_extra.get("sensor_sigma") if isinstance(phys_extra.get("sensor_sigma"), dict) else {}
        sensor_matrices = (
            phys_extra.get("sensor_matrices") if isinstance(phys_extra.get("sensor_matrices"), dict) else {}
        )
        sensor_probe_coords = (
            phys_extra.get("probe_coords") if isinstance(phys_extra.get("probe_coords"), dict) else {}
        )
        sensor_probe_indices = (
            phys_extra.get("probe_indices") if isinstance(phys_extra.get("probe_indices"), dict) else {}
        )

        ops: list[Any] = []
        ys: list[torch.Tensor] = []
        sensor_names: list[str] = []
        for sensor_name, sensor_mod, expected_c in present_sensors:
            y_arr = self._unpack_f32(tensors, sensor_name)
            assert y_arr is not None
            if y_arr.ndim != 4:
                raise Refused(f"`{sensor_name}` must be 4D [1, H, W, C], got shape {list(y_arr.shape)}")
            _, oh, ow, oc = y_arr.shape
            if sensor_name != "obs_values" and oc != expected_c:
                raise Refused(f"`{sensor_name}` expected {expected_c} channel(s), got {oc}")

            # Resolve per-sensor observation std: explicit sensor_sigma -> shape-matched obs_variance -> step_cfg.sigma_obs.
            sig_vec: float | torch.Tensor
            if sensor_name in sensor_sigmas:
                raw_s = sensor_sigmas[sensor_name]
                sig_vec = (
                    torch.tensor(raw_s, dtype=torch.float64)
                    if isinstance(raw_s, (list, tuple))
                    else float(raw_s)
                )
            elif var_arr is not None and var_arr.shape == y_arr.shape:
                sig_vec = torch.sqrt(torch.clamp(torch.from_numpy(var_arr.reshape(-1).astype(np.float64)), min=1e-12))
            elif var_arr is not None and var_arr.shape == (1, oh, ow, 1) and oc > 1:
                v_rep = np.repeat(var_arr, oc, axis=-1)
                sig_vec = torch.sqrt(torch.clamp(torch.from_numpy(v_rep.reshape(-1).astype(np.float64)), min=1e-12))
            else:
                sig_vec = step_cfg.sigma_obs

            if sensor_name in sensor_matrices:
                l_mat = torch.tensor(sensor_matrices[sensor_name], dtype=torch.float64)
                y_i = torch.from_numpy(y_arr.reshape(-1).astype(np.float64))
                if l_mat.ndim != 2 or l_mat.shape != (y_i.numel(), height * width):
                    raise Refused(
                        f"`sensor_matrices[{sensor_name!r}]` must have shape [{y_i.numel()}, {height * width}]"
                    )
                op_i: Any = LinearMatrixOperator(l_mat, sigma_obs=sig_vec, modality=sensor_mod)
            elif sensor_name == "tactile_shear":
                op_i, y_i = self._build_tactile_shear_operator(
                    height, width, y_arr, dx=dx, mask_arr=mask_arr, sig_vec=sig_vec
                )
            elif sensor_name == "force_torque":
                op_i, y_i = self._build_force_torque_operator(
                    height, width, y_arr, dx=dx, sig_vec=sig_vec
                )
            elif oc != 1:
                raise Refused(f"`{sensor_name}` expected 1 channel (or explicit `sensor_matrices`), got {oc}")
            elif mask_arr is not None and mask_arr.shape[1:3] == (oh, ow) and (oh, ow) == (height, width):
                valid = mask_arr.reshape(-1) > 0
                idx_np = np.flatnonzero(valid)
                if idx_np.size == 0:
                    raise Refused(f"`obs_mask` contains zero observed elements for `{sensor_name}`")
                y_i = torch.from_numpy(y_arr.reshape(-1)[idx_np].astype(np.float64))
                if isinstance(sig_vec, torch.Tensor) and sig_vec.numel() == height * width:
                    sig_masked: float | torch.Tensor = sig_vec[torch.from_numpy(idx_np)]
                else:
                    sig_masked = sig_vec
                op_i = PointProbeOperator(
                    height * width,
                    torch.from_numpy(idx_np),
                    sigma_obs=sig_masked,
                    modality=sensor_mod,
                )
            elif sensor_name in sensor_probe_coords:
                coords_t = torch.tensor(sensor_probe_coords[sensor_name], dtype=torch.float64)
                y_i = torch.from_numpy(y_arr.reshape(-1).astype(np.float64))
                op_i = PointProbeOperator.from_grid_coords(
                    (height, width), coords_t, sigma_obs=sig_vec, modality=sensor_mod
                )
            elif sensor_name in sensor_probe_indices:
                idx_t = torch.tensor(sensor_probe_indices[sensor_name], dtype=torch.long)
                y_i = torch.from_numpy(y_arr.reshape(-1).astype(np.float64))
                op_i = PointProbeOperator(height * width, idx_t, sigma_obs=sig_vec, modality=sensor_mod)
            else:
                if height % oh != 0 or width % ow != 0:
                    raise Refused(
                        f"sensor `{sensor_name}` shape {ow}x{oh} does not evenly divide state size {width}x{height}"
                    )
                y_i = torch.from_numpy(y_arr.reshape(-1).astype(np.float64))
                op_i = BlockAverageSensorOperator(
                    (height, width),
                    stride_hw=(height // oh, width // ow),
                    sigma_obs=sig_vec,
                    modality=sensor_mod,
                )

            ops.append(op_i)
            ys.append(y_i)
            sensor_names.append(sensor_name)

        if len(ops) == 1:
            obs_op: Any = ops[0]
            y_vec = ys[0]
        else:
            obs_op = CompositeSensorOperator(ops)
            y_vec = torch.cat(ys, dim=0)

        if nom_arr is not None:
            if nom_arr.shape != (1, height, width, 1):
                raise Refused(f"`pde_state_nom` must have shape [1, {height}, {width}, 1]")
            u_nom = torch.from_numpy(nom_arr.reshape(-1).astype(np.float64))
            if "f_nom" in phys_extra:
                f_nom = torch.tensor(phys_extra["f_nom"], dtype=torch.float64).reshape(-1)
            else:
                f_nom = model.apply_k(u_nom)
        elif "f_nom" in phys_extra:
            f_nom = torch.tensor(phys_extra["f_nom"], dtype=torch.float64).reshape(-1)
            u_nom = None
        else:
            t_amb = float(phys_extra.get("t_ambient", 0.0))
            if isinstance(robin_h, np.ndarray):
                f_nom = torch.from_numpy((robin_h.reshape(-1) * t_amb).astype(np.float64))
            else:
                f_nom = torch.full((height * width,), float(robin_h) * t_amb, dtype=torch.float64)
            u_nom = None

        prior_var_t = (
            torch.from_numpy(prior_var_arr.reshape(-1).astype(np.float64))
            if prior_var_arr is not None
            else None
        )

        engine = PhysicsPosteriorEngine(step_cfg)
        res = engine.invert_source(model, obs_op, y_vec, f_nom, u_nom=u_nom, prior_var=prior_var_t, cfg=step_cfg)

        if continuity not in ("drag_preview", "edit_delta"):
            state["prev_state"] = res.u_posterior.detach().cpu()
            state["frames"] += 1

        u_post_np = res.u_posterior.detach().cpu().numpy().astype(np.float32).reshape(1, height, width, 1)
        q_post_np = res.q_posterior.detach().cpu().numpy().astype(np.float32).reshape(1, height, width, 1)
        # Posterior state variance diagonal in "state units squared" (matches `catalog.rs::PHYSICS_CATALOG`).
        unc_np = res.u_uncertainty.detach().cpu().numpy().astype(np.float32).reshape(1, height, width, 1)
        # Per-node relative L2 residual contribution: (K u_hat - (f_nom + q_hat)) / max(||f_nom + q_hat||_2, 1e-12),
        # so ||pde_residual||_2 == res.pde_residual (matches `catalog.rs::PHYSICS_CATALOG` "relative l2 residual").
        rhs_post = f_nom + res.q_posterior.to(torch.float64)
        rhs_norm = max(float(torch.linalg.vector_norm(rhs_post).item()), 1e-12)
        res_field = (model.apply_k(res.u_posterior.to(torch.float64)) - rhs_post) / rhs_norm
        res_np = res_field.detach().cpu().numpy().astype(np.float32).reshape(1, height, width, 1)
        conf_np = res.confidence.detach().cpu().numpy().astype(np.float16).reshape(1, height, width, 1)

        outputs = [
            {"name": "pde_state_posterior", "dtype": "f32", "shape": [1, height, width, 1], "data": np.ascontiguousarray(u_post_np).tobytes()},
            {"name": "pde_source_posterior", "dtype": "f32", "shape": [1, height, width, 1], "data": np.ascontiguousarray(q_post_np).tobytes()},
            {"name": "pde_uncertainty", "dtype": "f32", "shape": [1, height, width, 1], "data": np.ascontiguousarray(unc_np).tobytes()},
            {"name": "pde_residual", "dtype": "f32", "shape": [1, height, width, 1], "data": np.ascontiguousarray(res_np).tobytes()},
            {"name": "confidence", "dtype": "f16", "shape": [1, height, width, 1], "data": np.ascontiguousarray(conf_np).tobytes()},
        ]
        said = {
            "glint_physics": {
                "version": GLINT_MODEL_VERSION,
                "modality": step_cfg.modality,
                "sensors": sensor_names,
                "operator_cache_hit": cache_hit,
                "flushed": flushed,
                "short_term_frames": state["frames"],
                "pde_residual": res.pde_residual,
                "obs_residual": res.obs_residual,
                "schur_dim": res.schur_dim,
                "active_set_iters": res.active_set_iters,
                "solver_mode": res.solver_mode,
                "min_source": float(res.q_posterior.min().item()),
            }
        }
        return outputs, res.obs_residual, said


class _Session:
    def __init__(self, adapter: Any, opened: dict[str, Any]) -> None:
        self.adapter = adapter
        self.opened = opened
        self.state = adapter.new_state()
        self.stream_c: dict[str, Any] | None = None
        self.frames = 0
        self.lock = threading.Lock()


class PosteriorService:
    """Standalone Posterior v2 service hosting optical GLINT (`glint`) and `GLINT-Physics` (`glint-physics`)."""

    def __init__(
        self,
        data_dir: str | Path,
        adapter: GlintPosteriorAdapter,
        *,
        physics_adapter: GlintPhysicsAdapter | None = None,
    ) -> None:
        self.root = Path(data_dir)
        self.slabs = self.root / "slabs"
        self.work = self.root / "work"
        self.slabs.mkdir(parents=True, exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        phys = (
            physics_adapter
            if physics_adapter is not None
            else GlintPhysicsAdapter(cfg=getattr(adapter, "physics_cfg", None))
        )
        # Keep optical `glint` as models[0] and `glint-physics` as models[1].
        self.adapters: dict[str, Any] = {adapter.NAME: adapter, phys.NAME: phys}
        self.sessions: dict[str, _Session] = {}
        self.lock = threading.Lock()

    def slab_path(self, sha256: str) -> Path:
        return self.slabs / sha256

    def has_slab(self, sha256: str) -> bool:
        return bool(SHA256_RE.match(sha256)) and self.slab_path(sha256).is_file()

    def read_slab(self, sha256: str | None) -> bytes | None:
        if not sha256 or not self.has_slab(sha256):
            return None
        return self.slab_path(sha256).read_bytes()

    def capabilities(self) -> dict[str, Any]:
        return {
            "posterior": GLINT_POSTERIOR_PROTOCOL_VERSION,
            "models": [m.capabilities for m in self.adapters.values()],
            "tensors": list(kpb2.ALL_CATALOG),
            "dtypes": list(kpb2.DTYPES),
            "transports": ["http_slab", "http_frames", "http_bundle"],
            "output_formats": ["kpb2_tensor"],
            "max_request_bytes": MAX_REQUEST_BYTES,
        }

    def open_session(self, asked: Any) -> dict[str, Any]:
        if not isinstance(asked, dict):
            raise Refused("a session is asked as a JSON object")
        adapter = self.adapters.get(str(asked.get("model", "")))
        if adapter is None:
            raise Refused(f"no model `{asked.get('model')}` here (available: {', '.join(self.adapters)})")
        size = asked.get("size")
        if not (isinstance(size, list) and len(size) == 2 and all(isinstance(s, int) and s > 0 for s in size)):
            raise Refused("`size` must be `[width, height]`")
        max_w, max_h = adapter.capabilities["max_size"]
        if size[0] > max_w or size[1] > max_h:
            raise Refused(f"`{adapter.NAME}` supports at most {max_w}x{max_h}")
        chunk = asked.get("chunk_frames")
        if chunk not in adapter.capabilities["supported_chunk_frames"]:
            raise Refused(f"`chunk_frames` must be one of {adapter.capabilities['supported_chunk_frames']}")
        for ref in asked.get("paired_refs") or []:
            self._check_reference(ref)
        session_id = uuid.uuid4().hex
        session = _Session(adapter, asked)
        for ref in asked.get("paired_refs") or []:
            session.state["bank"].setdefault(f"ref:{ref['ref_rgb']}", {"seen": 0})
        with self.lock:
            self.sessions[session_id] = session
        return {"session_id": session_id, "chunk_frames": chunk}

    def _check_reference(self, ref: Any) -> None:
        if not isinstance(ref, dict):
            raise Refused("each entry in `paired_refs` must be a JSON object")
        size = ref.get("size")
        if not (isinstance(size, list) and len(size) == 2 and all(isinstance(s, int) and s > 0 for s in size)):
            raise Refused("paired reference `size` must be `[width, height]` of positive ints")
        rw, rh = size[0], size[1]
        for key, dt, ch in (("ref_rgb", "f16", 3), ("ref_canonical_xyz", "f32", 3), ("ref_mask", "u8", 1)):
            sha = ref.get(key)
            if sha is None and key == "ref_mask":
                continue
            if not isinstance(sha, str) or not self.has_slab(sha):
                raise Refused(f"missing slab `{sha}` for `{key}`: PUT /v2/slabs/{sha} first")
            if self.slab_path(sha).stat().st_size != kpb2.byte_length(dt, [1, rh, rw, ch]):
                raise Refused(f"slab `{sha}` size does not match `{key}` {rw}x{rh}")

    def close_session(self, session_id: str) -> dict[str, Any] | None:
        with self.lock:
            session = self.sessions.pop(session_id, None)
        if session is None:
            return None
        return {"closed": session_id, "frames": session.frames}

    def _frame_tensors(
        self, container: kpb2.Container, size: list[int]
    ) -> dict[str, tuple[dict[str, Any], bytes]]:
        tensors: dict[str, tuple[dict[str, Any], bytes]] = {}
        for entry in container.entries:
            is_phys = kpb2.SPEC.get(entry["name"], {}).get("stream") == "physical_sensor"
            if entry["shape"][0] != 1 or (not is_phys and entry["shape"][1:3] != [size[1], size[0]]):
                raise Refused(f"`{entry['name']}` is not one frame of {size[0]}x{size[1]}")
            if "slab" in entry:
                data = self.read_slab(entry["slab"])
                if data is None:
                    raise Refused(f"missing slab `{entry['slab']}` for `{entry['name']}`")
                if len(data) != entry["length"]:
                    raise Refused(f"slab `{entry['slab']}` byte length mismatch")
            else:
                data = container.data(entry["name"])
            tensors[entry["name"]] = (entry, data)
        return tensors

    def stream_answers(self, session_id: str, body: bytes) -> tuple[_Session, list[bytes]] | None:
        with self.lock:
            session = self.sessions.get(session_id)
        if session is None:
            return None
        frames = kpb2.split(body, expected_kind="request")
        if not frames or len(frames) > session.opened["chunk_frames"]:
            raise Refused(f"stream must carry 1..{session.opened['chunk_frames']} frames")
        with session.lock:
            stream_cs: list[Any] = []
            for container in frames:
                session.stream_c = merge_patch(session.stream_c, container.manifest.get("stream_c"))
                stream_cs.append(session.stream_c)
            responses: list[bytes] = []
            for container, sc in zip(frames, stream_cs):
                started = time.perf_counter()
                manifest: dict[str, Any] = {}
                outputs: list[dict[str, Any]] = []
                try:
                    if not isinstance(sc, dict) or "camera" not in sc or "clock" not in sc:
                        raise Refused("Stream C requires `camera` and `clock`")
                    if sc["clock"].get("continuity") != container.continuity:
                        raise Refused("header and clock continuities disagree")
                    default_mode = session.adapter.capabilities["modes"][0]
                    mode = (sc.get("policy") or {}).get("mode", default_mode)
                    if mode not in session.adapter.capabilities["modes"]:
                        raise Refused(f"unsupported mode `{mode}`")
                    tensors = self._frame_tensors(container, session.opened["size"])
                    outputs, rms, said = session.adapter.step(
                        session.state,
                        sc,
                        container.continuity,
                        tuple(session.opened["size"]),
                        tensors,
                        slab_reader=self.read_slab,
                    )
                    if rms is not None:
                        manifest["observed_consistency_rms"] = rms
                    manifest["extra"] = said
                    session.frames += 1
                except Refused as err:
                    manifest["error"] = str(err)
                    outputs = []
                manifest["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
                responses.append(kpb2.encode("response", manifest, outputs, seq_id=container.seq_id))
        return session, responses

    def run_batch(self, body: bytes, model_name: str | None = None) -> bytes:
        name = model_name or GlintPosteriorAdapter.NAME
        adapter = self.adapters.get(name)
        if adapter is None:
            raise Refused(f"no model `{name}`")
        container = kpb2.parse(body, expected_kind="file")
        container.verify_hashes()
        manifest = container.manifest
        n_frames_raw = manifest.get("frames")
        size_raw = manifest.get("size")
        if not isinstance(n_frames_raw, int) or n_frames_raw <= 0:
            raise Refused("file manifest `frames` must be a positive integer")
        if not (
            isinstance(size_raw, list)
            and len(size_raw) == 2
            and all(isinstance(s, int) and s > 0 for s in size_raw)
        ):
            raise Refused("file manifest `size` must be `[width, height]` of positive ints")
        n_frames = n_frames_raw
        width, height = size_raw[0], size_raw[1]
        stream_cs = manifest.get("stream_c")
        if not isinstance(stream_cs, list) or len(stream_cs) != n_frames:
            raise Refused("file must contain one Stream C per frame")

        held_refs = {
            kpb2.sha256_hex(data): data
            for ref_row in container.references()
            for data in ref_row.values()
        }

        def reader(sha: str | None) -> bytes | None:
            if not sha:
                return None
            return held_refs.get(sha) or self.read_slab(sha)

        state = adapter.new_state()
        aniso_weighted = is_precision_weighted_anisotropy(manifest)
        out_specs: list[tuple[str, str, list[int]]] = []
        out_chunks: dict[str, list[bytes]] = {}
        frame_meta: list[dict[str, Any]] = []
        for t in range(n_frames):
            sc = stream_cs[t]
            if not isinstance(sc, dict) or not isinstance(sc.get("clock"), dict):
                raise Refused(f"frame {t} Stream C missing `clock` object")
            cont = sc["clock"].get("continuity")
            if cont not in kpb2.CONTINUITY_CODE:
                raise Refused(f"frame {t} invalid clock continuity `{cont}`")
            sc_eff = sc
            if aniso_weighted:
                pol = dict(sc.get("policy") or {})
                pol.setdefault("anisotropy_is_precision_weighted", True)
                sc_eff = {**sc, "policy": pol}
            tensors: dict[str, tuple[dict[str, Any], bytes]] = {}
            for entry in container.entries:
                if kpb2.SPEC.get(entry["name"], {}).get("stream") == "reference":
                    continue
                one = dict(entry, shape=[1] + list(entry["shape"][1:]))
                one_len = kpb2.byte_length(entry["dtype"], one["shape"])
                raw = container.data(entry["name"])
                tensors[entry["name"]] = (one, raw[t * one_len : (t + 1) * one_len])
            started = time.perf_counter()
            outputs, rms, extra = adapter.step(
                state,
                sc_eff,
                cont,
                (width, height),
                tensors,
                slab_reader=reader,
            )
            for out_t in outputs:
                tname = str(out_t["name"])
                if tname not in out_chunks:
                    out_specs.append((tname, str(out_t["dtype"]), list(out_t["shape"][1:])))
                    out_chunks[tname] = []
                out_chunks[tname].append(out_t["data"])
            frame_meta.append(
                {
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    "observed_consistency_rms": rms,
                    "extra": extra,
                }
            )
        out_manifest = {
            "frames": n_frames,
            "size": [width, height],
            "stream_c": stream_cs,
            "extra": {"model": adapter.NAME, "frames": frame_meta},
        }
        return kpb2.encode(
            "file",
            out_manifest,
            [
                {
                    "name": tname,
                    "dtype": dt,
                    "shape": [n_frames, *tail_shape],
                    "data": b"".join(out_chunks[tname]),
                }
                for tname, dt, tail_shape in out_specs
            ],
        )


def make_http_server(
    data_dir: str | Path,
    listen: str,
    adapter: GlintPosteriorAdapter,
    *,
    api_key: str | None = None,
    physics_adapter: GlintPhysicsAdapter | None = None,
) -> http.server.ThreadingHTTPServer:
    """Create a multi-threaded HTTP/1.1 Posterior v2 server for optical GLINT + GLINT-Physics."""
    service = PosteriorService(data_dir, adapter, physics_adapter=physics_adapter)
    expected_key = api_key if api_key is not None else os.environ.get("GLINT_API_KEY", "").strip()

    class GlintHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"glint/{GLINT_MODEL_VERSION}"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"{self.address_string()} {fmt % args}", file=sys.stderr, flush=True)

        def _send(self, status: int, body: bytes = b"", content_type: str | None = None) -> None:
            self.send_response(status)
            self.send_header(VERSION_HEADER, str(GLINT_POSTERIOR_PROTOCOL_VERSION))
            if content_type:
                self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, payload: Any) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

        def _refuse(self, status: int, why: str) -> None:
            self._json(status, {"error": why})

        def _read_body(self, limit: int) -> bytes:
            raw = self.headers.get("Content-Length")
            try:
                length = int(raw) if raw is not None else 0
            except ValueError:
                raise Refused("invalid Content-Length") from None
            if length < 0 or length > limit:
                raise Refused(f"body length exceeds {limit} bytes")
            data = self.rfile.read(length) if length > 0 else b""
            if len(data) != length:
                raise Refused("body truncated")
            return data

        def _check_headers(self) -> bool:
            if expected_key:
                auth = self.headers.get("Authorization", "")
                if not hmac.compare_digest(auth, f"Bearer {expected_key}"):
                    self._refuse(401, "missing or invalid Bearer key")
                    return False
            ver = self.headers.get(VERSION_HEADER)
            if ver != str(GLINT_POSTERIOR_PROTOCOL_VERSION):
                self._refuse(
                    400,
                    f"this server speaks Posterior v{GLINT_POSTERIOR_PROTOCOL_VERSION}: send {VERSION_HEADER}: {GLINT_POSTERIOR_PROTOCOL_VERSION}",
                )
                return False
            return True

        def _dispatch(self) -> None:
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            if not self._check_headers():
                return
            parsed = urllib.parse.urlsplit(self.path)
            path, method = parsed.path, self.command
            try:
                if path == "/v2/capabilities" and method == "GET":
                    return self._json(200, service.capabilities())
                m = SLAB_PATH.match(path)
                if m:
                    sha = m.group(1)
                    if not SHA256_RE.match(sha):
                        return self._refuse(404, "slab name must be lowercase 64-hex SHA-256")
                    if method == "HEAD":
                        return self._send(200 if service.has_slab(sha) else 404)
                    if method == "GET":
                        data = service.read_slab(sha)
                        return self._send(200, data, "application/octet-stream") if data is not None else self._refuse(404, "no such slab")
                    if method == "PUT":
                        data = self._read_body(MAX_REQUEST_BYTES)
                        if hashlib.sha256(data).hexdigest() != sha:
                            return self._refuse(400, "slab SHA-256 mismatch")
                        tmp = service.work / f"slab-{uuid.uuid4().hex}"
                        tmp.write_bytes(data)
                        os.replace(tmp, service.slab_path(sha))
                        return self._json(201, {"sha256": sha})
                if path == "/v2/sessions" and method == "POST":
                    asked = json.loads(self._read_body(kpb2.MAX_MANIFEST_LEN) or b"null")
                    return self._json(201, service.open_session(asked))
                m = SESSION_PATH.match(path)
                if m and method == "DELETE":
                    closed = service.close_session(m.group(1))
                    return self._json(200, closed) if closed is not None else self._refuse(404, "no such session")
                m = STREAM_PATH.match(path)
                if m and method == "POST":
                    body = self._read_body(MAX_REQUEST_BYTES)
                    res = service.stream_answers(m.group(1), body)
                    if res is None:
                        return self._refuse(404, "no such session")
                    _, responses = res
                    self.send_response(200)
                    self.send_header(VERSION_HEADER, str(GLINT_POSTERIOR_PROTOCOL_VERSION))
                    self.send_header("Content-Type", FRAMES_CONTENT_TYPE)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for chunk in responses:
                        self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return
                if path == "/v2/posterior" and method == "POST":
                    body = self._read_body(MAX_REQUEST_BYTES)
                    model = urllib.parse.parse_qs(parsed.query).get("model", [None])[0]
                    out_bytes = service.run_batch(body, model_name=model)
                    return self._send(200, out_bytes, KPB2_CONTENT_TYPE)
                return self._refuse(404, "no such path in Posterior v2")
            except (Refused, kpb2.Kpb2Error, ValueError, KeyError, TypeError) as err:
                return self._refuse(400, str(err))

        do_GET = _dispatch
        do_HEAD = _dispatch
        do_PUT = _dispatch
        do_POST = _dispatch
        do_DELETE = _dispatch

    host, port_s = listen.rsplit(":", 1)
    return http.server.ThreadingHTTPServer((host, int(port_s)), GlintHandler)


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="glint", description=f"GLINT {GLINT_MODEL_VERSION} Posterior v2 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    srv = sub.add_parser("serve", help="Run the GLINT Posterior v2 HTTP server")
    srv.add_argument("--data", required=True, help="Server slab/work directory")
    srv.add_argument("--listen", default="127.0.0.1:8191", help="host:port (port 0 for ephemeral)")
    sizes = "`research`, `scaled` or `<width>x<depth>`"
    srv.add_argument("--preset", default="research", help=f"The size of an untrained model: {sizes}")
    srv.add_argument("--kmdl", default=None, help="Optional trained .kmdl capsule path")
    srv.add_argument("--device", default=None, help="cpu or cuda")
    srv.add_argument("--amp", action="store_true", help="The net in half precision, on CUDA")
    srv.add_argument("--key", default=None, help="Optional Bearer API key")
    srv.add_argument("--physics-modality", default=None, help="Default GLINT-Physics observation modality")
    srv.add_argument(
        "--physics-prior",
        default=None,
        choices=["isotropic", "diagonal", "spde_matern", "irls_sparse"],
        help="Default GLINT-Physics source prior family",
    )
    srv.add_argument("--physics-sigma-obs", type=float, default=None, help="Default GLINT-Physics sensor noise std")
    srv.add_argument("--physics-sigma-prior", type=float, default=None, help="Default GLINT-Physics source prior std")
    srv.add_argument(
        "--physics-passivity-lower",
        type=float,
        default=None,
        help="Default GLINT-Physics lower passivity bound on q_hat",
    )
    srv.add_argument(
        "--no-physics-passivity",
        action="store_true",
        help="Disable default GLINT-Physics lower passivity bound (passivity_lower=None)",
    )

    tr = sub.add_parser("train", help="Run 3-stage GLINT curriculum training")
    tr.add_argument(
        "--preset", default=None, help=f"Its size: {sizes}; when absent, the checkpoint's, else `research`"
    )
    tr.add_argument("--stage1", type=int, default=50)
    tr.add_argument("--stage2", type=int, default=20)
    tr.add_argument("--stage3", type=int, default=20)
    tr.add_argument("--batch-size", type=int, default=1)
    tr.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation microsteps per optimizer step")
    tr.add_argument("--seq-frames", type=int, default=4, help="Frames per Stage-2 rollout sequence")
    tr.add_argument("--height", type=int, default=32)
    tr.add_argument("--width", type=int, default=32)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--warmup-steps", type=int, default=0, help="Linear LR warmup optimizer steps")
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--image-dir", action="append", default=None, help="HDR/EXR/PNG/JPG image folder or file (repeatable)")
    tr.add_argument("--kpb2-dir", action="append", default=None, help=".kpb2 bundle folder or file (repeatable)")
    tr.add_argument("--kpb2-mix", type=float, default=0.5, help="Fraction of batches drawn from .kpb2 when co-training with --image-dir")
    tr.add_argument("--hdr-weight", type=float, default=3.0, help="Relative sampling weight for true linear HDR over SDR")
    tr.add_argument("--init-checkpoint", default=None, help="Optional pretrained .kmdl or .pt checkpoint to fine-tune from")
    tr.add_argument("--rich-hdr", action="store_true", help="Use rich sunlit HDR procedural generator if no data attached")
    tr.add_argument("--compile", action="store_true", help="Enable torch.compile on U-Net + wavelet loss (CUDA)")
    tr.add_argument("--no-channels-last", action="store_true", help="Disable NHWC channels_last Tensor Core layout on CUDA")
    tr.add_argument("--no-gpu-data-synth", action="store_true", help="Disable batched GPU physics data synthesis")
    tr.add_argument("--no-amp", action="store_true", help="Disable FP16 AMP autocast on CUDA")
    tr.add_argument("--prefetch-batches", type=int, default=2, help="Async CPU+CUDA stream prefetch depth")
    tr.add_argument("--image-cache-gb", type=float, default=4.0, help="In-RAM FP16 image cache size in GiB")
    tr.add_argument("--log-every", type=int, default=0, help="Print training telemetry every N optimizer steps")
    tr.add_argument("--val-every", type=int, default=0, help="Score the net every N optimizer steps, and write its errors beside --out as .curve.jsonl")
    tr.add_argument("--ddp", action="store_true", help="Enable multi-GPU NCCL DDP (launch via torchrun)")
    tr.add_argument("--out", default="glint_research.kmdl")
    tr.add_argument("--out-pt", default=None, help="Optional FP32 EMA PyTorch checkpoint output path (.pt)")
    tr.add_argument("--report-json", default=None, help="Optional JSON training report output path")
    tr.add_argument("--device", default="cpu")

    bm = sub.add_parser("benchmark", help="Run GLINT mathematical invariant & projector benchmarks")
    bm.add_argument("--size", type=int, default=64)

    be = sub.add_parser(
        "bench", help="Score trained models by the measures papers report, time them, and draw it as a page"
    )
    be.add_argument("--kmdl", action="append", required=True, help="A trained model (repeatable)")
    be.add_argument(
        "--held-dir", action="append", default=[], help=".kpb2 files to score on, called by the folder (repeatable)"
    )
    be.add_argument(
        "--traced-dir",
        action="append",
        default=[],
        help="The same scenes with targets of a few paths, to score beside the models, by the folder's name",
    )
    be.add_argument(
        "--resolutions", default="720p,1080p,1440p,4K", help="Comma-separated, also <W>x<H>; empty for no timing"
    )
    be.add_argument("--seconds", type=float, default=2.0, help="How long each is timed for at the least")
    be.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    be.add_argument("--out", default="./bench", help="The folder of report.html and bench.json")

    exp = sub.add_parser("export", help="Export a fresh preset .kmdl v2 capsule")
    exp.add_argument("--preset", default="research", help=f"Its size: {sizes}")
    exp.add_argument("--dtype", default="f16", choices=["f16", "f32"])
    exp.add_argument("--out", required=True)

    fd = sub.add_parser(
        "fetch-data",
        help="Download CC0 HDRIs and PBR albedo textures via keyless public APIs (Poly Haven, ambientCG, HF open-hdri-1k, Openverse)",
    )
    fd.add_argument("--out-dir", default="./open_hdr_data", help="Destination cache directory")
    fd.add_argument(
        "--sources",
        default="polyhaven_hdris,ambientcg_hdris,polyhaven_textures",
        help="Comma-separated sources: polyhaven_hdris,polyhaven_textures,ambientcg_hdris,ambientcg_materials,hf_open_hdri,openverse_cc0",
    )
    fd.add_argument(
        "--counts",
        default=None,
        help="Optional per-source limits as source=N,source2=M (e.g. polyhaven_hdris=48,ambientcg_hdris=16)",
    )
    fd.add_argument("--hdri-res", default="2k", choices=["1k", "2k", "4k"], help="Preferred HDRI resolution")
    fd.add_argument("--tex-res", default="1k", choices=["1k", "2k", "4k"], help="Preferred PBR texture resolution")
    fd.add_argument("--hdri-format", default="hdr", choices=["hdr", "exr"], help="Preferred HDRI file format")
    fd.add_argument("--workers", type=int, default=8, help="Concurrent download workers")
    fd.add_argument("--seed", type=int, default=42, help="Deterministic stratified sampling seed")

    mr = sub.add_parser(
        "make-rooms", help="Write random rooms for `kerf posterior dataset` to make training files of"
    )
    mr.add_argument("--out-dir", default="./rooms", help="A folder a room, each with its project.kerf")
    mr.add_argument("--count", type=int, default=400)
    mr.add_argument("--seed", type=int, default=0, help="The first room's seed; the next has the next")
    mr.add_argument("--frames", type=int, default=1, help="How many frames each is long")
    mr.add_argument("--width", type=int, default=256)
    mr.add_argument("--height", type=int, default=144)
    mr.add_argument("--open-share", type=float, default=0.25, help="The share without walls, under a sun")

    st = sub.add_parser(
        "study", help="Train sizes of the model on the same files for as long, and score each alike"
    )
    st.add_argument("--sizes", default="research", help=f"Comma-separated, each {sizes}")
    st.add_argument("--kpb2-dir", action="append", required=True, help="Folder to train on (repeatable)")
    st.add_argument(
        "--held-dir", action="append", required=True, help="Folder to score on, by its name (repeatable)"
    )
    st.add_argument("--seeds", default="1,2", help="Each size is trained from each; one run says little")
    st.add_argument("--stage1", type=int, default=800)
    st.add_argument("--stage2", type=int, default=0)
    st.add_argument("--stage3", type=int, default=0)
    st.add_argument("--batch-size", type=int, default=4)
    st.add_argument("--lr", type=float, default=6e-4)
    st.add_argument("--device", default="cpu")
    st.add_argument("--out", default=None, help="Where the whole study is written, as JSON")

    args = parser.parse_args(argv)
    if args.cmd == "study":
        from glint.study import study
        from glint.train import TrainConfig

        said = study(
            [size for size in args.sizes.split(",") if size],
            TrainConfig(
                stage1_steps=args.stage1,
                stage2_steps=args.stage2,
                stage3_steps=args.stage3,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
            ),
            sorted({p for folder in args.kpb2_dir for p in Path(folder).rglob("*.kpb2")}),
            {Path(folder).name: sorted(Path(folder).rglob("*.kpb2")) for folder in args.held_dir},
            seeds=[int(seed) for seed in args.seeds.split(",")],
            told=lambda run: print(json.dumps(run), flush=True),
        )
        if args.out:
            Path(args.out).write_text(json.dumps(said, indent=2), encoding="utf-8")
        for row in said["sizes"]:
            print(json.dumps(row), flush=True)
        return 0
    if args.cmd == "bench":
        from glint.bench import bench
        from glint.report import page

        said, looks = bench(
            args.kmdl,
            {Path(folder).name: sorted(Path(folder).rglob("*.kpb2")) for folder in args.held_dir},
            traced={
                Path(folder).name.replace("_", " "): {p.name: p for p in Path(folder).rglob("*.kpb2")}
                for folder in args.traced_dir
            },
            resolutions=[name for name in args.resolutions.split(",") if name],
            device=args.device,
            seconds=args.seconds,
            told=lambda row: print(json.dumps(row), flush=True),
        )
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "bench.json").write_text(json.dumps(said, indent=2), encoding="utf-8")
        (out / "report.html").write_text(page(said, looks), encoding="utf-8")
        print(f"{out / 'report.html'}", flush=True)
        return 0
    if args.cmd == "serve":
        adapter = GlintPosteriorAdapter(
            cfg=GlintConfig.preset(args.preset), kmdl_path=args.kmdl, device=args.device, amp=args.amp
        )
        phys_dict = (adapter.physics_cfg or GlintPhysicsConfig()).to_dict()
        if args.physics_modality is not None:
            phys_dict["modality"] = str(args.physics_modality)
        if args.physics_prior is not None:
            phys_dict["prior_kind"] = str(args.physics_prior)
        if args.physics_sigma_obs is not None:
            phys_dict["sigma_obs"] = float(args.physics_sigma_obs)
        if args.physics_sigma_prior is not None:
            phys_dict["sigma_prior"] = float(args.physics_sigma_prior)
        if args.no_physics_passivity:
            phys_dict["passivity_lower"] = None
        elif args.physics_passivity_lower is not None:
            phys_dict["passivity_lower"] = float(args.physics_passivity_lower)
        phys_adapter = GlintPhysicsAdapter(cfg=GlintPhysicsConfig.from_dict(phys_dict), device=args.device)
        httpd = make_http_server(
            args.data, args.listen, adapter, api_key=args.key, physics_adapter=phys_adapter
        )
        host, port = httpd.server_address[:2]
        print(f"listening on http://{host}:{port}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.server_close()
        return 0
    if args.cmd == "train":
        from glint.train import TrainConfig, configure_kaggle_runtime, train_glint

        world_sz = int(os.environ.get("WORLD_SIZE", "1")) if args.ddp else 1
        rank = int(os.environ.get("RANK", "0")) if args.ddp else 0
        if args.ddp or str(args.device).startswith("cuda"):
            configure_kaggle_runtime(num_workers=max(1, world_sz))

        kpb2_files: list[Path] | None = None
        if args.kpb2_dir:
            found_kpb2: list[Path] = []
            for entry in args.kpb2_dir:
                p = Path(entry)
                if p.is_file():
                    found_kpb2.append(p)
                elif p.is_dir():
                    found_kpb2.extend(sorted(p.rglob("*.kpb2")))
            kpb2_files = sorted(set(found_kpb2)) or None

        ema_matcher, report = train_glint(
            TrainConfig(
                preset=args.preset,
                stage1_steps=args.stage1,
                stage2_steps=args.stage2,
                stage3_steps=args.stage3,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum,
                seq_frames=args.seq_frames,
                height=args.height,
                width=args.width,
                lr=args.lr,
                warmup_steps=args.warmup_steps,
                seed=args.seed,
                rich_hdr_data=bool(args.rich_hdr),
                use_amp=not bool(args.no_amp),
                channels_last=not bool(args.no_channels_last),
                use_compile=bool(args.compile),
                gpu_data_synth=not bool(args.no_gpu_data_synth),
                prefetch_batches=args.prefetch_batches,
                image_cache_gb=args.image_cache_gb,
                log_every=args.log_every,
                val_every=args.val_every,
                ddp=bool(args.ddp),
                device=args.device,
                out_kmdl=args.out,
                init_checkpoint=args.init_checkpoint,
            ),
            kpb2_paths=kpb2_files,
            image_paths=args.image_dir,
            hdr_sampling_weight=args.hdr_weight,
            kpb2_mix_ratio=args.kpb2_mix,
        )
        if rank == 0:
            if args.out_pt:
                pt_path = Path(args.out_pt)
                pt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "preset": report["preset"],
                        "version": report["version"],
                        "config": ema_matcher.cfg.to_dict(),
                        "state_dict": {
                            k: v.detach().cpu().contiguous()
                            for k, v in ema_matcher.net.state_dict().items()
                        },
                    },
                    pt_path,
                )
            if args.report_json:
                rep_path = Path(args.report_json)
                rep_path.parent.mkdir(parents=True, exist_ok=True)
                rep_path.write_text(json.dumps(report), encoding="utf-8")
            if not args.report_json:
                print(json.dumps(report, indent=2))
        return 0
    if args.cmd == "benchmark":
        from glint.benchmarks import run_all_benchmarks

        print(json.dumps(run_all_benchmarks(size=args.size), indent=2))
        return 0
    if args.cmd == "export":
        cfg = GlintConfig.preset(args.preset)
        matcher = GlintFlowMatcher(cfg)
        info = export_glint_to_kmdl(matcher.net, cfg, args.out, dtype=args.dtype)
        print(json.dumps({"path": info["path"], "sha256": info["sha256"], "bytes": info["bytes"]}, indent=2))
        return 0
    if args.cmd == "make-rooms":
        from glint.rooms import write_rooms

        rooms = write_rooms(
            args.out_dir,
            args.count,
            seed=args.seed,
            frames=args.frames,
            size=(args.width, args.height),
            open_share=args.open_share,
        )
        print(json.dumps({"rooms": len(rooms), "out_dir": str(args.out_dir)}, indent=2))
        return 0
    if args.cmd == "fetch-data":
        from glint.open_datasets import OpenFetchConfig, fetch_open_training_data

        sources = tuple(s.strip() for s in str(args.sources).split(",") if s.strip())
        counts: dict[str, int] = {}
        if args.counts:
            for pair in str(args.counts).split(","):
                pair = pair.strip()
                if not pair:
                    continue
                if "=" not in pair:
                    raise SystemExit(f"Invalid --counts entry {pair!r}; expected source=N")
                k, v = pair.split("=", 1)
                counts[k.strip()] = int(v.strip())
        summary = fetch_open_training_data(
            OpenFetchConfig(
                cache_dir=args.out_dir,
                sources=sources,
                counts=counts or None,
                hdri_resolution=args.hdri_res,
                texture_resolution=args.tex_res,
                hdri_format=args.hdri_format,
                max_workers=args.workers,
                seed=args.seed,
                verbose=True,
            )
        )
        print(json.dumps({k: v for k, v in summary.items() if k not in ("hdr_files", "sdr_files")}, indent=2))
        return 0
    return 1


def _main_entry() -> int:
    return cli_main()


try:
    from torch.distributed.elastic.multiprocessing.errors import record as _elastic_record
except Exception:  # pragma: no cover - optional elastic helper
    _main_entry_recorded = _main_entry
else:
    _main_entry_recorded = _elastic_record(_main_entry)


if __name__ == "__main__":
    raise SystemExit(_main_entry_recorded())
