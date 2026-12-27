#!/usr/bin/env python3
"""
WSL Colab Orchestrator for Dice-Zero (Safe, Resumable, Zero-Leaked-CU):
  - Auto-selects best available Colab GPU in priority order (H100 -> G4 -> A100 -> L4 -> T4)
  - Syncs latest checkpoint from local D:/DiceZero/<run>/ before launch (zero interactive Drive OAuth needed!)
  - Streams live stdout (keeps Jupyter kernel BUSY so Colab never idle-reaps!)
  - Downloads updated ckpt_latest.pt, ckpt_best.pt, metrics.json, and .dicernn to D:/DiceZero/<run>/
  - ALWAYS stops the Colab session in finally: so 0 Compute Units are ever leaked!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

COLAB_BIN = str(Path.home() / ".local" / "share" / "google-colab-cli-venv" / "bin" / "colab")
REPO_ROOT = Path("/mnt/c/Users/jassm/Desktop/Projects/RNN")


def sh(cmd: list[str], check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, timeout=timeout)


def sh_capture(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def query_usage_rate() -> tuple[float, float]:
    """Return (balance_cu, usage_rate_per_hr) parsed from `colab usage`."""
    r = sh_capture([COLAB_BIN, "usage"], timeout=30)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    bal = 0.0
    rate = 0.0
    m_bal = re.search(r"Current balance:\s*([0-9.]+)", txt)
    m_rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", txt)
    if m_bal:
        bal = float(m_bal.group(1))
    if m_rate:
        rate = float(m_rate.group(1))
    print(f"[Orchestrator] Colab Usage: balance={bal:.2f} CU | rate={rate:.2f} CU/hr", flush=True)
    return bal, rate


def _parse_gpu_spec(spec: str) -> tuple[str, bool, str]:
    """Parse 'A100:highmem' -> ('A100', True, 'a100_highmem'), 'H100' -> ('H100', False, 'h100')."""
    parts = spec.strip().split(":")
    gpu = parts[0].strip().upper()
    high_mem = len(parts) > 1 and parts[1].strip().lower() in ("highmem", "high-mem", "hm")
    # H100/G4 reject --high-mem with HTTP 400; never send it for them!
    if gpu in ("H100", "G4"):
        high_mem = False
    tag = f"{gpu.lower()}_highmem" if high_mem else gpu.lower()
    return gpu, high_mem, tag


def provision_best_gpu(session: str, priority: list[str], probe_timeout: int = 45) -> tuple[str, float]:
    for spec in priority:
        gpu, high_mem, tag = _parse_gpu_spec(spec)
        cmd = [COLAB_BIN, "new", "-s", session, "--gpu", gpu]
        if high_mem:
            cmd.append("--high-mem")
        print(f"[Orchestrator] Trying Colab GPU: {spec} ({' '.join(cmd[-3:])}) ...", flush=True)
        try:
            r = subprocess.run(cmd, timeout=probe_timeout)
            if r.returncode == 0:
                print(f"[Orchestrator] Provisioned {spec} on session '{session}'!", flush=True)
                _, rate = query_usage_rate()
                return tag, rate
        except subprocess.TimeoutExpired:
            print(f"[Orchestrator] {spec} timed out (likely 503 capacity pool); trying next...", flush=True)
        sh([COLAB_BIN, "stop", "-s", session], check=False)
    raise RuntimeError(f"Could not provision any GPU from {priority}")


def _tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(ti.name).parts
    if "__pycache__" in parts or ti.name.endswith(".pyc") or ti.name.endswith(".pyo"):
        return None
    return ti


def pack_source_tarball(out_path: Path) -> None:
    with tarfile.open(out_path, "w:gz") as tf:
        for rel in [
            "training_zero",
            "kernels/gendelta_sram.hip",
            "kernels/dicernn_gpu_common.cuh",
            "results_gpu/smollm2_tokenizer.json",
        ]:
            p = REPO_ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel, filter=_tar_filter)


def pack_val_shards_tarball(val_dir: Path, out_path: Path) -> bool:
    npys = sorted(val_dir.glob("val_*.npy"))
    if not npys:
        return False
    with tarfile.open(out_path, "w:gz") as tf:
        for p in npys:
            tf.add(p, arcname=p.name)
    return True


def main() -> None:
    ap = argparse.ArgumentParser("Dice-Zero Colab Multi-Session Orchestrator")
    ap.add_argument("--session", default="dice-zero")
    ap.add_argument("--gpus", default="H100,G4,A100,A100:highmem,L4", help="Comma-separated GPU preference order")
    ap.add_argument("--mode", choices=["bench", "pretrain", "sft", "rlvr", "eval", "calc"], required=True)
    ap.add_argument("--run-name", default="dice_zero_s1b")
    ap.add_argument("--local-dir", default="/mnt/d/DiceZero")
    ap.add_argument("--timeout", type=int, default=14400, help="Colab exec timeout seconds")
    ap.add_argument("--extra-args", default="", help="Extra CLI args forwarded to remote script")
    ap.add_argument("--init-ckpt", default="", help="Optional local init checkpoint uploaded to /content/init_ckpt.pt")
    ap.add_argument("--reuse-session", default="", help="Reuse already-provisioned session (pass GPU tag e.g. h100/a100/l4)")
    ap.add_argument("--keep-session", action="store_true", help="Do NOT stop session in finally (use with care!)")
    ap.add_argument("--skip-pt-download", action="store_true", help="Skip downloading large *.pt files (smoke tests only)")
    args = ap.parse_args()

    local_root = Path(args.local_dir)
    local_run_dir = local_root / args.run_name
    local_run_dir.mkdir(parents=True, exist_ok=True)
    local_val_dir = local_root / "val_shards"
    local_val_dir.mkdir(parents=True, exist_ok=True)
    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]

    tar_path = Path("/tmp/dice_zero_src.tgz")
    pack_source_tarball(tar_path)

    val_tar_path = Path("/tmp/dice_zero_val_shards.tgz")
    has_local_val = pack_val_shards_tarball(local_val_dir, val_tar_path)

    if args.reuse_session:
        gpu_tag = args.reuse_session.strip().lower()
        _, cu_rate = query_usage_rate()
        print(f"[Orchestrator] Reusing active session '{args.session}' (gpu_tag={gpu_tag}, rate={cu_rate:.2f} CU/hr)", flush=True)
    else:
        gpu_tag, cu_rate = provision_best_gpu(args.session, gpu_list)

    try:
        sh([COLAB_BIN, "upload", "-s", args.session, str(tar_path), "/content/dice_zero_src.tgz"])

        if has_local_val:
            print(f"[Orchestrator] Uploading cached val_shards ({val_tar_path.stat().st_size/1e6:.2f} MB)...", flush=True)
            sh([COLAB_BIN, "upload", "-s", args.session, str(val_tar_path), "/content/val_shards.tgz"])

        # Upload optional --init-ckpt (e.g., Stage 2 -> Stage 3 SFT, Stage 3 -> Stage 4 RLVR, Stage 4 -> Stage 5 Calc)
        if args.init_ckpt:
            init_p = Path(args.init_ckpt)
            if not init_p.exists():
                raise FileNotFoundError(f"--init-ckpt not found: {init_p}")
            print(f"[Orchestrator] Uploading init checkpoint {init_p.name} ({init_p.stat().st_size/1e9:.2f} GB)...", flush=True)
            sh([COLAB_BIN, "upload", "-s", args.session, str(init_p), "/content/init_ckpt.pt"])

        # Upload existing local resume checkpoint for this stage if present
        resume_candidates_map = {
            "pretrain": ["ckpt_latest.pt"],
            "sft": ["ckpt_sft_latest.pt"],
            "rlvr": ["ckpt_rlvr_latest.pt"],
            "calc": ["ckpt_calc_latest.pt"],
            "eval": [
                "ckpt_calc_latest.pt",
                "ckpt_rlvr_latest.pt",
                "ckpt_sft_latest.pt",
                "ckpt_best.pt",
                "ckpt_latest.pt",
            ],
        }
        uploaded_resume_fname = ""
        if not (args.mode == "eval" and args.init_ckpt):
            for cand_name in resume_candidates_map.get(args.mode, []):
                local_ckpt = local_run_dir / cand_name
                if local_ckpt.exists():
                    print(
                        f"[Orchestrator] Uploading resume checkpoint {cand_name} ({local_ckpt.stat().st_size/1e9:.2f} GB)...",
                        flush=True,
                    )
                    sh([COLAB_BIN, "upload", "-s", args.session, str(local_ckpt), "/content/resume_ckpt.pt"])
                    uploaded_resume_fname = cand_name
                    break

        script_map = {
            "bench": "training_zero/bench_colab.py",
            "pretrain": "training_zero/pretrain.py",
            "sft": "training_zero/sft_reasoning.py",
            "rlvr": "training_zero/rlvr_grpo.py",
            "eval": "training_zero/eval_benchmarks.py",
            "calc": "training_zero/calc_attach.py",
        }
        remote_script = script_map[args.mode]

        extra_tokens = shlex.split(args.extra_args)
        if args.mode == "bench" and cu_rate > 0.0 and "--cu-per-hr" not in extra_tokens:
            extra_tokens += ["--cu-per-hr", f"{cu_rate:.4f}"]
        if args.mode in ("pretrain", "sft", "rlvr", "calc") and "--work-dir" not in extra_tokens:
            extra_tokens += ["--work-dir", "/content/work"]
        if args.mode in ("sft", "rlvr", "calc") and "--init-ckpt" not in extra_tokens:
            if args.init_ckpt:
                extra_tokens += ["--init-ckpt", "/content/init_ckpt.pt"]
            elif uploaded_resume_fname:
                # Satisfy required --init-ckpt on pure multi-session resume runs
                extra_tokens += ["--init-ckpt", f"/content/work/{uploaded_resume_fname}"]
        if (
            args.mode in ("sft", "rlvr")
            and uploaded_resume_fname
            and "--resume" not in extra_tokens
            and "--resume-ckpt" not in extra_tokens
        ):
            extra_tokens += ["--resume"]
        if args.mode == "eval" and "--ckpt" not in extra_tokens:
            if args.init_ckpt:
                extra_tokens += ["--ckpt", "/content/init_ckpt.pt"]
            elif uploaded_resume_fname:
                extra_tokens += ["--ckpt", f"/content/work/{uploaded_resume_fname}"]

        runner_code = f"""
import os, shutil, subprocess, sys, tarfile
os.makedirs("/content/RNN", exist_ok=True)
with tarfile.open("/content/dice_zero_src.tgz", "r:gz") as tf:
    tf.extractall("/content/RNN")
os.chdir("/content/RNN")
os.makedirs("/content/work/val_shards", exist_ok=True)
if os.path.exists("/content/val_shards.tgz"):
    with tarfile.open("/content/val_shards.tgz", "r:gz") as tf:
        tf.extractall("/content/work/val_shards")
if os.path.exists("/content/resume_ckpt.pt") and {uploaded_resume_fname!r}:
    shutil.move("/content/resume_ckpt.pt", os.path.join("/content/work", {uploaded_resume_fname!r}))

def run_stream(cmd):
    print(">>> RUN:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Exit {{rc}}: {{' '.join(cmd)}}")

run_stream(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"])
# Use uv if available for 5x faster package installs, otherwise pip
pkgs = ["ninja", "flash-linear-attention", "datasets", "tokenizers", "hf_xet", "sympy"]
if shutil.which("uv"):
    run_stream(["uv", "pip", "install", "--system", "-q"] + pkgs)
    try:
        run_stream(["uv", "pip", "install", "--system", "-q", "liger-kernel"])
    except Exception as exc:
        print(f"[Orchestrator] Optional liger-kernel install skipped: {{exc}}", flush=True)
else:
    run_stream([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
    try:
        run_stream([sys.executable, "-m", "pip", "install", "-q", "liger-kernel"])
    except Exception as exc:
        print(f"[Orchestrator] Optional liger-kernel install skipped: {{exc}}", flush=True)
extra = {extra_tokens!r}
run_stream([sys.executable, "-u", {remote_script!r}] + extra)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(runner_code)
            runner_path = tf.name

        try:
            sh([COLAB_BIN, "exec", "-s", args.session, "--timeout", str(args.timeout), "-f", runner_path])
        finally:
            os.unlink(runner_path)
    finally:
        # ALWAYS rescue checkpoints, metrics, benchmarks, .dicernn exports, and val_shards BEFORE stopping VM!
        try:
            dl_files: list[tuple[str, Path]] = [
                ("/content/phase0_bench.json", local_run_dir / f"phase0_bench_{gpu_tag}.json"),
                ("/content/work/metrics.json", local_run_dir / "metrics.json"),
                ("/content/work/ckpt_latest.pt", local_run_dir / "ckpt_latest.pt"),
                ("/content/work/ckpt_best.pt", local_run_dir / "ckpt_best.pt"),
                ("/content/work/ckpt_sft_latest.pt", local_run_dir / "ckpt_sft_latest.pt"),
                ("/content/work/ckpt_rlvr_latest.pt", local_run_dir / "ckpt_rlvr_latest.pt"),
                ("/content/work/ckpt_calc_latest.pt", local_run_dir / "ckpt_calc_latest.pt"),
                ("/content/eval_benchmarks.json", local_run_dir / "eval_benchmarks.json"),
            ]
            seen_rem = {rem for rem, _ in dl_files}
            # Auto-discover ALL *.pt, *.dicernn, *.json artifacts in /content & /content/work (excluding *.tmp)
            remote_root_existing: set[str] = set()
            remote_work_existing: set[str] = set()
            ls_root = sh_capture([COLAB_BIN, "ls", "-s", args.session, "/content"], timeout=30)
            root_listed = (ls_root.returncode == 0)
            if root_listed and ls_root.stdout:
                for m in re.findall(r"([^\s/]+\.(?:json|pt|dicernn))(?=\s|$)", ls_root.stdout):
                    remote_root_existing.add(f"/content/{m}")
            ls_r = sh_capture([COLAB_BIN, "ls", "-s", args.session, "/content/work"], timeout=30)
            work_listed = (ls_r.returncode == 0)
            if work_listed and ls_r.stdout:
                found = re.findall(r"([^\s/]+\.(?:pt|dicernn|json))(?=\s|$)", ls_r.stdout)
                has_step_dicernn = any(m.endswith(".dicernn") and "_step" in m for m in found)
                for m in found:
                    rem = f"/content/work/{m}"
                    remote_work_existing.add(rem)
                    # Avoid downloading duplicate *_latest_int8.dicernn when *_stepN_int8.dicernn already exists
                    if has_step_dicernn and m.endswith("_latest_int8.dicernn"):
                        continue
                    if rem not in seen_rem:
                        seen_rem.add(rem)
                        dl_files.append((rem, local_run_dir / m))

            # Sync val_shards back locally if we didn't have them cached yet!
            if not has_local_val:
                for dom in ("fineweb_edu", "cosmopedia", "finemath", "code"):
                    dl_files.append((f"/content/work/val_shards/val_{dom}.npy", local_val_dir / f"val_{dom}.npy"))

            for rem, loc in dl_files:
                if args.skip_pt_download and rem.endswith(".pt"):
                    continue
                if rem.startswith("/content/work/val_shards/"):
                    dir_listed = False
                    is_confirmed = False
                elif rem.startswith("/content/work/"):
                    dir_listed = work_listed
                    is_confirmed = rem in remote_work_existing
                else:
                    dir_listed = root_listed
                    is_confirmed = rem in remote_root_existing
                # Skip files confirmed absent only when that specific directory listing succeeded
                if dir_listed and not is_confirmed:
                    continue
                tmp_loc = loc.with_name(loc.name + ".dl.tmp")
                max_attempts = 3 if (is_confirmed or not dir_listed) else 1
                ok_dl = False
                for attempt in range(1, max_attempts + 1):
                    try:
                        tmp_loc.unlink(missing_ok=True)
                        r = sh_capture([COLAB_BIN, "download", "-s", args.session, rem, str(tmp_loc)], timeout=1800)
                        if r.returncode == 0 and tmp_loc.exists() and tmp_loc.stat().st_size > 0:
                            os.replace(tmp_loc, loc)
                            print(f"[Orchestrator] Downloaded {rem} -> {loc} ({loc.stat().st_size/1e6:.1f} MB)", flush=True)
                            ok_dl = True
                            break
                        tmp_loc.unlink(missing_ok=True)
                        if is_confirmed:
                            err_msg = (r.stderr or r.stdout or "").strip()[:300]
                            print(
                                f"[Orchestrator] WARN confirmed remote {rem} download failed "
                                f"(attempt {attempt}/{max_attempts}, rc={r.returncode}): {err_msg}",
                                flush=True,
                            )
                            if attempt < max_attempts:
                                time.sleep(2.0 * attempt)
                    except Exception as dl_exc:
                        tmp_loc.unlink(missing_ok=True)
                        if is_confirmed:
                            print(
                                f"[Orchestrator] WARN confirmed remote {rem} exception "
                                f"(attempt {attempt}/{max_attempts}): {dl_exc}",
                                flush=True,
                            )
                            if attempt < max_attempts:
                                time.sleep(2.0 * attempt)
                if is_confirmed and not ok_dl:
                    print(f"[Orchestrator] ERROR: Failed to rescue confirmed remote artifact {rem}!", flush=True)
        except Exception as rescue_exc:
            print(f"[Orchestrator] WARN artifact rescue pass failed: {rescue_exc}", flush=True)

        if args.keep_session:
            print(f"[Orchestrator] Keeping session '{args.session}' alive (--keep-session set).", flush=True)
            query_usage_rate()
        else:
            print(f"[Orchestrator] Stopping session '{args.session}' to protect Compute Units...", flush=True)
            sh([COLAB_BIN, "stop", "-s", args.session], check=False)
            query_usage_rate()


if __name__ == "__main__":
    main()
