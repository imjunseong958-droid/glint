#!/usr/bin/env python3
"""Zero-dependency Kaggle console bootstrapper for GLINT.

Run directly from a Kaggle Notebook cell, IPython Console, or Bash Terminal without
importing any `.ipynb` file. Clones or fast-syncs the repository using `GITHUB_TOKEN`
(from Kaggle Secrets or environment), editable-installs with `--no-deps` to preserve
Kaggle's CUDA PyTorch, and immediately launches `python -u -m glint.kaggle`.

Examples:
    # Kaggle cell / IPython console (reads Kaggle Secret GITHUB_TOKEN automatically):
    !python3 -c 'import os,urllib.request as u;t=(os.getenv("GITHUB_TOKEN") or __import__("kaggle_secrets").UserSecretsClient().get_secret("GITHUB_TOKEN")).strip();exec(u.urlopen(u.Request("https://raw.githubusercontent.com/imjunseong958-droid/glint/main/kaggle_run.py",headers={"Authorization":f"Bearer {t}"})).read())'

    # Kaggle Bash terminal (with GITHUB_TOKEN exported):
    curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" https://raw.githubusercontent.com/imjunseong958-droid/glint/main/kaggle_run.py | python3 -

    # Pass any runner or bootstrap flags directly at the end:
    ... --branch main --preset kaggle --size 128 --steps 800,200,200
"""

from __future__ import annotations

import argparse
import getpass
import importlib.util
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

REPO_NAME = "glint"
REPO_SLUG = "imjunseong958-droid/glint"
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
DEFAULT_BRANCH_ENV = "GLINT_BRANCH"
REPO_MARKER = ("glint", "__init__.py")
RUNNER_MODULE = "glint.kaggle"
BENCH_OPTIONAL_PACKAGES: tuple[tuple[str, str], ...] = (
    ("flip_evaluator", "flip-evaluator>=1.6"),
    ("pyoidn", "pyoidn>=2.5"),
)
ENV_DEFAULTS: dict[str, str] = {
    "PYTHONUNBUFFERED": "1",
    "OPENCV_IO_ENABLE_OPENEXR": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "NCCL_IB_DISABLE": "1",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
}


def _is_kaggle() -> bool:
    return Path("/kaggle/working").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def _is_kaggle_batch() -> bool:
    return os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch"


def _has_repo(path: Path) -> bool:
    return path.joinpath(*REPO_MARKER).is_file()


def _default_argv(argv: list[str] | None) -> list[str]:
    if argv is not None:
        return list(argv)
    prog = Path(sys.argv[0]).name if sys.argv else ""
    if "ipykernel" in prog or "colab_kernel" in prog:
        return []
    return list(sys.argv[1:])


def _detect_local_checkout() -> Path | None:
    if _is_kaggle():
        return None
    candidates: list[Path] = [Path.cwd().resolve(), Path.cwd().resolve().parent]
    file_attr = globals().get("__file__")
    if isinstance(file_attr, str) and file_attr not in ("<stdin>", "<string>"):
        p = Path(file_attr).resolve()
        if p.is_file():
            candidates.insert(0, p.parent)
    for cand in candidates:
        if _has_repo(cand):
            return cand
    return None


def _get_github_token() -> str:
    tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient

        tok = (UserSecretsClient().get_secret("GITHUB_TOKEN") or "").strip()
        if tok:
            return tok
    except Exception:
        pass
    if _is_kaggle_batch() or not sys.stdin.isatty():
        raise RuntimeError(
            f"GITHUB_TOKEN is required to access private repository {REPO_SLUG}. "
            "Set Add-ons -> Secrets -> GITHUB_TOKEN (and attach it) or export GITHUB_TOKEN."
        )
    return getpass.getpass(f"GitHub PAT (read-only Contents for {REPO_SLUG}): ").strip()


def _run_git(args: list[str], *, cwd: Path | None = None, token: str | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    askpass: str | None = None
    try:
        if token:
            fd, askpass = tempfile.mkstemp(prefix=f"{REPO_NAME}_askpass_", suffix=".sh")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write('#!/bin/sh\nprintf "%s\\n" "$ANTIGRAVITY_KAGGLE_GH_TOKEN"\n')
            os.chmod(askpass, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
            env["GIT_ASKPASS"] = askpass
            env["ANTIGRAVITY_KAGGLE_GH_TOKEN"] = token
        return subprocess.run(["git", *args], cwd=cwd, env=env, check=False)
    finally:
        if askpass and os.path.exists(askpass):
            os.remove(askpass)


def _sync_or_clone(repo_dir: Path, branch: str, *, sync: bool) -> Path:
    if _has_repo(repo_dir):
        if not sync or not (repo_dir / ".git").exists():
            print(f"[{REPO_NAME}] using existing checkout at {repo_dir}", flush=True)
            return repo_dir
        print(f"[{REPO_NAME}] syncing {repo_dir} -> origin/{branch} ...", flush=True)
        res = _run_git(["fetch", "--depth", "1", "origin", branch], cwd=repo_dir)
        if res.returncode != 0:
            token = _get_github_token()
            auth_url = f"https://x-access-token@github.com/{REPO_SLUG}.git"
            res = _run_git(["fetch", "--depth", "1", auth_url, branch], cwd=repo_dir, token=token)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to fetch branch {branch!r} from {REPO_SLUG}")
        chk = _run_git(["checkout", "-B", branch, "FETCH_HEAD"], cwd=repo_dir)
        if chk.returncode != 0:
            raise RuntimeError(f"Failed to checkout FETCH_HEAD for branch {branch!r}")
        return repo_dir

    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{REPO_NAME}] cloning {REPO_SLUG} ({branch}) -> {repo_dir} ...", flush=True)
    cmd = ["clone", "-q", "--depth", "1", "--branch", branch, REPO_URL, str(repo_dir)]
    res = _run_git(cmd)
    if res.returncode != 0:
        token = _get_github_token()
        auth_url = f"https://x-access-token@github.com/{REPO_SLUG}.git"
        cmd_auth = ["clone", "-q", "--depth", "1", "--branch", branch, auth_url, str(repo_dir)]
        res = _run_git(cmd_auth, token=token)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to clone {REPO_SLUG} (branch={branch!r}). "
                "Verify Internet: ON and GITHUB_TOKEN secret/env."
            )
        _run_git(["remote", "set-url", "origin", REPO_URL], cwd=repo_dir)
    return repo_dir


def _install_package(repo_dir: Path, *, want_bench_deps: bool) -> None:
    has_pip = importlib.util.find_spec("pip") is not None
    if has_pip:
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "--no-deps", "-e", str(repo_dir)],
            check=False,
        )
        if res.returncode != 0:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo_dir)],
                check=True,
            )
    elif shutil.which("uv"):
        subprocess.run(
            ["uv", "pip", "install", "--quiet", "--python", sys.executable, "--no-build-isolation", "--no-deps", "-e", str(repo_dir)],
            check=True,
        )
    else:
        print(f"[{REPO_NAME}] pip/uv unavailable; running directly via PYTHONPATH={repo_dir}", flush=True)
    if want_bench_deps:
        missing = [spec for mod, spec in BENCH_OPTIONAL_PACKAGES if importlib.util.find_spec(mod) is None]
        if missing:
            print(f"[{REPO_NAME}] installing optional bench packages: {', '.join(missing)}", flush=True)
            if has_pip:
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=False)
            elif shutil.which("uv"):
                subprocess.run(["uv", "pip", "install", "--quiet", "--python", sys.executable, *missing], check=False)


def build_bootstrap_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"python3 kaggle_run.py ({REPO_NAME})",
        description=f"Zero-dependency Kaggle console bootstrapper for {REPO_SLUG}.",
        add_help=False,
    )
    parser.add_argument(
        "--branch",
        default=os.environ.get(DEFAULT_BRANCH_ENV, "main").strip() or "main",
        help=f"Git branch to clone/sync (default: ${DEFAULT_BRANCH_ENV} or 'main')",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=None,
        help=f"Checkout path (default: local repo if present, else /tmp/{REPO_NAME})",
    )
    parser.add_argument("--no-sync", action="store_true", help="Skip git fetch/reset when repo-dir already exists")
    parser.add_argument("--install-only", action="store_true", help="Clone/install package without launching runner")
    parser.add_argument("--bootstrap-help", action="store_true", help="Show bootstrapper flags and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = _default_argv(argv)
    parser = build_bootstrap_parser()
    boot, passthrough = parser.parse_known_args(raw_argv)

    if boot.bootstrap_help:
        parser.print_help()
        print(f"\nAll other arguments are forwarded directly to `python -u -m {RUNNER_MODULE}`.")
        return 0

    for k, v in ENV_DEFAULTS.items():
        os.environ.setdefault(k, v)

    local_repo = _detect_local_checkout() if boot.repo_dir is None else None
    if local_repo is not None:
        repo_dir = local_repo
        print(f"[{REPO_NAME}] using local checkout at {repo_dir}", flush=True)
    else:
        target = boot.repo_dir if boot.repo_dir is not None else Path(f"/tmp/{REPO_NAME}")
        repo_dir = _sync_or_clone(target, boot.branch, sync=not boot.no_sync)

    want_help = any(arg in ("-h", "--help") for arg in passthrough)
    if want_help:
        parser.print_help()
        print()

    if not want_help or not _has_repo(repo_dir):
        skip_bench = "--skip-bench" in passthrough or "--dry-run" in passthrough
        _install_package(repo_dir, want_bench_deps=not skip_bench)

    if boot.install_only:
        print(f"[{REPO_NAME}] installed from {repo_dir}; run `{REPO_NAME} kaggle` to start.", flush=True)
        return 0

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{existing_pp}" if existing_pp else str(repo_dir)
    cmd = [sys.executable, "-u", "-m", RUNNER_MODULE, *passthrough]
    proc = subprocess.run(cmd, cwd=repo_dir, env=env, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
