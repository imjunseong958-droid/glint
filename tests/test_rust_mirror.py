"""Pure-Python (zero-torch) Rust mirror tests & Rank-M DCT-II numerical parity for GLINT."""

from __future__ import annotations

import cmath
import importlib.util
import math
import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from glint.export_rust_mirror import (
    KERF_SCHEMA_REL_DIR,
    check_rust_mirror,
    default_out_dir,
    export_rust_mirror,
    main,
    render_rust_schema,
)
from glint.spec import (
    GLINT_COND_BEFORE_SURFACES,
    GLINT_COND_PHYS_CHANNELS,
    GLINT_IN_PHYS_CHANNELS,
    GLINT_MODEL_FAMILY,
    GLINT_MODEL_GENERATION,
    GLINT_MODEL_VERSION,
    GLINT_MODES,
    GLINT_NONCOMMERCIAL_LICENSE,
    GLINT_POSTERIOR_PROTOCOL_VERSION,
    GlintConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_spec_constants_modes_and_presets() -> None:
    assert GLINT_MODEL_FAMILY == "glint"
    assert GLINT_MODEL_GENERATION == 3
    assert GLINT_MODEL_VERSION == "0003"
    assert GLINT_POSTERIOR_PROTOCOL_VERSION == 2
    assert GLINT_NONCOMMERCIAL_LICENSE == "PolyForm-Noncommercial-1.0.0"
    assert GLINT_MODES == ("forward", "inverse", "relight", "harmonize", "complete", "compose_4d")
    assert GLINT_COND_PHYS_CHANNELS == 35
    assert GLINT_COND_BEFORE_SURFACES == 29
    assert GLINT_IN_PHYS_CHANNELS == 38

    default_cfg = GlintConfig()
    assert default_cfg.base_dim == 32
    assert default_cfg.fno_modes == 12
    assert default_cfg.project_once is False
    assert default_cfg.mean_light_loss is False
    assert default_cfg.surface_light is False
    assert default_cfg.trust == (1.0, 1.0)
    assert default_cfg.sampler_method == "heun"

    res_cfg = GlintConfig.research()
    scl_cfg = GlintConfig.scaled()
    assert res_cfg.base_dim == 24 and res_cfg.depth == 1
    assert scl_cfg.base_dim == 96 and scl_cfg.depth == 2
    assert res_cfg.fno_modes == 8 and scl_cfg.fno_modes == 8
    assert res_cfg.project_once is True and res_cfg.surface_light is True and res_cfg.mean_light_loss is True
    assert GlintConfig.from_dict(res_cfg.to_dict()) == res_cfg
    assert GlintConfig.from_dict(scl_cfg.to_dict()) == scl_cfg


def test_rust_schema_mirror_consistency_and_check_flag(tmp_path: Path) -> None:
    schema_path = export_rust_mirror(tmp_path)
    assert schema_path == tmp_path / "schema.rs"

    schema = schema_path.read_text(encoding="utf-8")
    assert schema == render_rust_schema()
    assert f'GLINT_MODEL_FAMILY: &str = "{GLINT_MODEL_FAMILY}";' in schema
    assert f"GLINT_MODEL_GENERATION: u32 = {GLINT_MODEL_GENERATION};" in schema
    assert f'GLINT_MODEL_VERSION: &str = "{GLINT_MODEL_VERSION}";' in schema
    assert f"GLINT_POSTERIOR_PROTOCOL_VERSION: u32 = {GLINT_POSTERIOR_PROTOCOL_VERSION};" in schema
    assert f"GLINT_COND_PHYS_CHANNELS: usize = {GLINT_COND_PHYS_CHANNELS};" in schema
    assert f"GLINT_COND_BEFORE_SURFACES: usize = {GLINT_COND_BEFORE_SURFACES};" in schema
    assert f"GLINT_IN_PHYS_CHANNELS: usize = {GLINT_IN_PHYS_CHANNELS};" in schema
    assert f"pub const GLINT_MODES: [&str; {len(GLINT_MODES)}] = [" in schema
    for mode in GLINT_MODES:
        assert f'"{mode}"' in schema

    # GlintConfig struct, Default == GlintConfig() (legacy 0001/0002 compatible), and presets
    assert "pub struct GlintConfig {" in schema
    assert "pub trust: [f32; 2]," in schema
    assert "pub sampler_method: String," in schema
    assert "pub fn sized(width: usize, depth: usize) -> Self {" in schema
    assert "pub fn research() -> Self {" in schema
    assert "pub fn scaled() -> Self {" in schema
    assert "project_once: false," in schema
    assert "surface_light: false," in schema

    # --check flag: exits 0 on exact match, 1 with unified diff on drift or missing file
    ok, diff = check_rust_mirror(tmp_path)
    assert ok and diff == ""
    assert main(["--check", "--out-dir", str(tmp_path)]) == 0

    proc_ok = subprocess.run(
        [sys.executable, "-m", "glint.export_rust_mirror", "--check", "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0

    schema_path.write_text(schema + "\n// drifted\n", encoding="utf-8")
    ok_bad, diff_bad = check_rust_mirror(tmp_path)
    assert not ok_bad and "drifted" in diff_bad
    assert main(["--check", "--out-dir", str(tmp_path)]) == 1

    missing_dir = tmp_path / "does_not_exist"
    ok_miss, diff_miss = check_rust_mirror(missing_dir)
    assert not ok_miss and "Missing" in diff_miss
    assert main(["--check", "--out-dir", str(missing_dir)]) == 1

    # Verify torch was never imported when running in a zero-torch environment
    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules


def _read_pyproject_license(pyproject_path: Path) -> str:
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10 fallback without extra dependencies
        match = re.search(
            r'^\s*license\s*=\s*(?:\{\s*text\s*=\s*"([^"]+)"\s*\}|"([^"]+)")',
            text,
            re.MULTILINE,
        )
        assert match is not None, f"Could not find [project].license in {pyproject_path}"
        return match.group(1) or match.group(2)
    data = tomllib.loads(text)
    license_entry = data["project"]["license"]
    if isinstance(license_entry, dict):
        return str(license_entry["text"])
    return str(license_entry)


def test_pyproject_license_matches_spec() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert _read_pyproject_license(pyproject_path) == GLINT_NONCOMMERCIAL_LICENSE
    assert "Apache-2.0" not in pyproject_path.read_text(encoding="utf-8")
    license_file = REPO_ROOT / "LICENSE"
    assert license_file.is_file(), "root PolyForm-Noncommercial-1.0.0 LICENSE file missing"
    assert "PolyForm Noncommercial License 1.0.0" in license_file.read_text(encoding="utf-8")


def test_kerf_repo_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KERF_REPO_DIR", str(tmp_path))
    expected_dir = tmp_path / KERF_SCHEMA_REL_DIR
    assert default_out_dir() == expected_dir

    # Missing schema under KERF_REPO_DIR must fail --check
    assert main(["--check"]) == 1

    # Export and --check without --out-dir must honor KERF_REPO_DIR
    assert main([]) == 0
    schema_path = expected_dir / "schema.rs"
    assert schema_path.is_file()
    assert main(["--check"]) == 0

    # Drift must fail --check
    schema_path.write_text(schema_path.read_text(encoding="utf-8") + "\n// drifted\n", encoding="utf-8")
    assert main(["--check"]) == 1


def test_sibling_industrial_kerf_rust_mirror_if_present() -> None:
    kerf_repo = os.environ.get("KERF_REPO_DIR", "").strip()
    if kerf_repo:
        out_dir = Path(kerf_repo) / KERF_SCHEMA_REL_DIR
        ok, diff = check_rust_mirror(out_dir)
        assert ok, diff
        assert main(["--check"]) == 0
        return

    sibling_dir = REPO_ROOT.parent / "industrial-kerf" / KERF_SCHEMA_REL_DIR
    if not (sibling_dir / "schema.rs").is_file():
        pytest.skip("sibling industrial-kerf checkout not present; set KERF_REPO_DIR to enforce")
    ok, diff = check_rust_mirror(sibling_dir)
    assert ok, diff
    assert main(["--check", "--out-dir", str(sibling_dir)]) == 0


def test_rank_m_dct2_equivalence_pure_python() -> None:
    """Verify exact algebraic identity between Neumann-mirror rfft/irfft (norm='ortho') and
    pure-real Rank-M DCT-II analysis -> complex weight mix -> (cos, -sin) synthesis.

    Checks edge cases: non-power-of-two lengths, M > N (F_N = 0), and discarded DC imag weight wi[..., 0].
    """
    rng = random.Random(42)
    for n_len in (1, 2, 5, 7, 8, 12, 13, 17):
        for modes in (2, 8, 12):
            cg = 3
            x = [[rng.gauss(0.0, 1.0) for _ in range(n_len)] for _ in range(cg)]
            wr = [[[rng.gauss(0.0, 1.0) for _ in range(modes)] for _ in range(cg)] for _ in range(cg)]
            wi = [[[rng.gauss(0.0, 1.0) for _ in range(modes)] for _ in range(cg)] for _ in range(cg)]

            # Reference: [x, flip(x)] -> rfft(norm="ortho") -> keep mx -> cmul -> irfft(n=2N, norm="ortho")[:N]
            n2 = 2 * n_len
            inv_s = 1.0 / math.sqrt(n2)
            freq = []
            for c in range(cg):
                x_ext = x[c] + list(reversed(x[c]))
                freq.append(
                    [
                        sum(x_ext[m] * cmath.exp(-2j * math.pi * k * m / n2) for m in range(n2)) * inv_s
                        for k in range(n_len + 1)
                    ]
                )
            mx = min(modes, n_len + 1)
            y_ft = [[0j] * (n_len + 1) for _ in range(cg)]
            for o in range(cg):
                for k in range(mx):
                    y_ft[o][k] = sum(freq[c][k] * complex(wr[c][o][k], wi[c][o][k]) for c in range(cg))
            y_ref = [[0.0] * n_len for _ in range(cg)]
            for o in range(cg):
                for n in range(n_len):
                    acc = y_ft[o][0].real + y_ft[o][n_len].real * ((-1.0) ** n)
                    for k in range(1, n_len):
                        acc += 2.0 * (y_ft[o][k] * cmath.exp(2j * math.pi * k * n / n2)).real
                    y_ref[o][n] = acc * inv_s

            # Pure-real Rank-M DCT-II analysis + (cos, -sin) synthesis (no complex FFT, no 2x buffer)
            m_eff = min(modes, n_len)
            c_dct = [
                [
                    sum(x[c][n] * math.cos(math.pi * k * (n + 0.5) / n_len) for n in range(n_len))
                    for k in range(m_eff)
                ]
                for c in range(cg)
            ]
            y_dct = [[0.0] * n_len for _ in range(cg)]
            for o in range(cg):
                ar = [sum(c_dct[c][k] * wr[c][o][k] for c in range(cg)) for k in range(m_eff)]
                ai = [sum(c_dct[c][k] * wi[c][o][k] for c in range(cg)) for k in range(m_eff)]
                for n in range(n_len):
                    acc = ar[0] / n_len
                    for k in range(1, m_eff):
                        ang = math.pi * k * (n + 0.5) / n_len
                        acc += (2.0 / n_len) * (ar[k] * math.cos(ang) - ai[k] * math.sin(ang))
                    y_dct[o][n] = acc

            max_err = max(abs(y_ref[o][n] - y_dct[o][n]) for o in range(cg) for n in range(n_len))
            assert max_err < 1e-12, f"Mismatch for N={n_len}, M={modes}: {max_err:.3e}"


@pytest.mark.parametrize(
    ("height", "width", "modes"),
    [
        (135, 240, 8),
        (7, 5, 8),
        (13, 17, 12),
        (32, 32, 8),
    ],
)
def test_spectral_fno_block2d_matches_rank_m_dct2_formula(height: int, width: int, modes: int) -> None:
    """Verify PyTorch `SpectralFnoBlock2d._spectral_mix` matches pure-real Rank-M DCT-II/(cos, -sin)
    to `< 1e-5` relative error across non-power-of-two resolutions (including 1080p 1/8 = 135x240)."""
    torch = pytest.importorskip("torch")
    from glint.model import SpectralFnoBlock2d

    torch.manual_seed(1234 + height * 31 + width * 7 + modes)
    channels = 32
    block = SpectralFnoBlock2d(channels=channels, modes=modes, groups=8).eval()
    x_norm = torch.randn(1, channels, height, width, dtype=torch.float32)

    with torch.no_grad():
        ref = block._spectral_mix(x_norm)

        def rank_m_1d(x_seq: torch.Tensor, w_ri: torch.Tensor) -> torch.Tensor:
            # x_seq: [B, G, Cg, S, N], w_ri: [G, Cg_in, Cg_out, M, 2]
            n_len = x_seq.shape[-1]
            m_eff = min(w_ri.shape[3], n_len)
            n_idx = torch.arange(n_len, dtype=torch.float32) + 0.5
            k_idx = torch.arange(m_eff, dtype=torch.float32)
            angles = (math.pi / n_len) * torch.outer(k_idx, n_idx)  # [M_eff, N]
            cos_b = torch.cos(angles)  # [M_eff, N]
            sin_b = torch.sin(angles)  # [M_eff, N]

            # Analysis: C[b, g, c_in, s, k] = sum_n x[b, g, c_in, s, n] * cos(pi*k*(n+0.5)/N)
            c_dct = torch.einsum("bgcsn,kn->bgcsk", x_seq, cos_b)  # [B, G, Cg, S, M_eff]

            wr = w_ri[:, :, :, :m_eff, 0]  # [G, Cg_in, Cg_out, M_eff]
            wi = w_ri[:, :, :, :m_eff, 1]  # [G, Cg_in, Cg_out, M_eff]
            # Mix channels per mode k
            ar = torch.einsum("bgcsk,gcok->bgosk", c_dct, wr)  # [B, G, Cg_out, S, M_eff]
            ai = torch.einsum("bgcsk,gcok->bgosk", c_dct, wi)  # [B, G, Cg_out, S, M_eff]

            # Synthesis: k=0 uses 1/N * ar[0] (wi[0] discarded by irfft); k>=1 uses 2/N * (ar*cos - ai*sin)
            scale = torch.full((m_eff,), 2.0 / n_len, dtype=torch.float32)
            scale[0] = 1.0 / n_len
            sin_scale = scale.clone()
            sin_scale[0] = 0.0
            cos_syn = cos_b * scale[:, None]
            sin_syn = sin_b * sin_scale[:, None]
            return torch.einsum("bgosk,kn->bgosn", ar, cos_syn) - torch.einsum("bgosk,kn->bgosn", ai, sin_syn)

        b, c, h, w = x_norm.shape
        g = block.groups
        cg = c // g
        xg = x_norm.reshape(b, g, cg, h, w)
        spec_x = rank_m_1d(xg, block.w_x)
        spec_y = rank_m_1d(xg.transpose(-2, -1), block.w_y).transpose(-2, -1)
        got = (spec_x + spec_y).reshape(b, c, h, w)

        rel_l2 = float(torch.linalg.norm(got - ref) / torch.linalg.norm(ref).clamp(min=1e-12))
        max_abs = float((got - ref).abs().max())
        assert rel_l2 < 1e-5, f"Relative L2 error {rel_l2:.3e} >= 1e-5 for ({height}x{width}, M={modes})"
        assert max_abs < 1e-4, f"Max abs error {max_abs:.3e} >= 1e-4 for ({height}x{width}, M={modes})"
