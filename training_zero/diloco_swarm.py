#!/usr/bin/env python3
"""
Dice-Zero Multi-Node DiLoCo Distributed Swarm Orchestrator (Colab T4/L4/A100/H100 + Optional Local ROCm GPU):
  - Supports K persistent Colab GPU workers (reusing live VMs, pip packages, Triton/CUDA caches, local optimizer
    state, and local SSD Parquet cache across DiLoCo rounds!) AND optional local AMD ROCm / CUDA GPU worker!
  - Runs DeepMind DiLoCo Outer Nesterov Momentum in FP32 locally on CPU after every round of H inner steps:
      delta_avg = mean_i(theta_i - theta_t)
      v_{t+1}   = mu * v_t + delta_avg
      theta_{t+1} = theta_t + eta * (mu * v_{t+1} + delta_avg)      (mu=0.9, eta=0.7)
    with simple averaging (no Nesterov overshoot) for router_bias & non-grad floating buffers!
  - Fault-tolerant: rejects non-finite / crashed / timed-out workers, merges surviving workers, respawns failed
    Colab workers cleanly before the next round, and saves atomic checkpoints + INT8 .dicernn exports to D:/DiceZero/.
  - Zero-CU-Leak Guarantee: ALWAYS stops ALL Colab sessions in finally: / signal handlers and logs `colab usage`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COLAB_WSL_BIN = "/home/jassm/.local/share/google-colab-cli-venv/bin/colab"
COLAB_CMD_PREFIX = (
    ["wsl", "--exec", COLAB_WSL_BIN]
    if os.name == "nt"
    else [str(Path.home() / ".local" / "share" / "google-colab-cli-venv" / "bin" / "colab")]
)
DEFAULT_LOCAL_ROCM_PY = (
    sys.executable
    if os.name == "nt"
    else "/mnt/c/Users/jassm/Desktop/Projects/RNN/.venv-rocm/Scripts/python.exe"
)


def _is_wsl() -> bool:
    return os.name != "nt" and Path("/mnt/c").exists()


def _to_wsl_path(p: Path) -> str:
    """Convert Windows `D:\\DiceZero\\...` path to `/mnt/d/DiceZero/...` for WSL `colab` CLI."""
    s = str(p.resolve())
    if os.name != "nt":
        return s
    s_fwd = s.replace("\\", "/")
    m = re.match(r"^([a-zA-Z]):/(.*)$", s_fwd)
    if m:
        return f"/mnt/{m.group(1).lower()}/{m.group(2)}"
    return s_fwd


def _to_win_path(p: Path) -> str:
    """Convert WSL `/mnt/d/...` path to `D:/...` when invoking Windows `.exe` from WSL."""
    s = str(p.resolve())
    if os.name == "nt":
        return s
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", s)
    if m:
        return f"{m.group(1).upper()}:/{m.group(2)}"
    return s


def _colab_cmd(*args: str) -> list[str]:
    return COLAB_CMD_PREFIX + list(args)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _is_simple_avg_key(name: str, tensor: torch.Tensor) -> bool:
    """Non-gradient buffers & router_bias use simple averaging (no Nesterov momentum overshoot)."""
    if not tensor.is_floating_point():
        return True
    lname = name.lower()
    if "router_bias" in lname or "_last_counts" in lname or "running_" in lname or "num_batches_tracked" in lname:
        return True
    return False


def pack_weights_fp16(
    state_dict: dict[str, torch.Tensor],
    cfg_dict: dict[str, Any],
    round_idx: int,
    global_step: int,
    total_tokens_seen: int,
) -> dict[str, Any]:
    """Pack compact weights payload (2D/3D weights in FP16; 1D norms/biases/router_bias in FP32)."""
    compact: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        if t.is_floating_point() and t.ndim >= 2 and not _is_simple_avg_key(k, t):
            compact[k] = t.to(torch.float16)
        elif t.is_floating_point():
            compact[k] = t.to(torch.float32)
        else:
            compact[k] = t
    return {
        "model": compact,
        "cfg": cfg_dict,
        "round": round_idx,
        "global_step": global_step,
        "tokens_seen": total_tokens_seen,
    }


def validate_worker_state_dict(
    worker_sd: dict[str, torch.Tensor],
    ref_sd: dict[str, torch.Tensor],
) -> tuple[bool, str]:
    """Verify worker weights have exact keys/shapes and 100% finite values before merging."""
    missing = [k for k in ref_sd.keys() if k not in worker_sd]
    if missing:
        return False, f"missing {len(missing)} keys (e.g. {missing[0]})"
    for k, ref_t in ref_sd.items():
        wt = worker_sd[k]
        if tuple(wt.shape) != tuple(ref_t.shape):
            return False, f"shape mismatch on {k}: {tuple(wt.shape)} != {tuple(ref_t.shape)}"
        if wt.is_floating_point() and not bool(torch.isfinite(wt).all().item()):
            return False, f"non-finite tensor on {k}"
    return True, "ok"


def diloco_outer_step(
    theta_t: dict[str, torch.Tensor],
    outer_v: dict[str, torch.Tensor],
    worker_states: list[dict[str, torch.Tensor]],
    mu: float = 0.9,
    eta: float = 0.7,
    worker_weights: Optional[list[float]] = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, float]]:
    """Exact DeepMind DiLoCo Outer Nesterov Momentum update in FP32 on CPU:
      delta_avg   = sum_i w_i * (theta_i - theta_t)
      v_{t+1}     = mu * v_t + delta_avg
      theta_{t+1} = theta_t + eta * (mu * v_{t+1} + delta_avg)
    Router biases & non-grad floating buffers use simple weighted average (no Nesterov momentum).
    Returns (theta_next, outer_v_next, stats) without mutating inputs on error.
    """
    if not worker_states:
        raise ValueError("diloco_outer_step requires at least 1 valid worker state")

    n_w = len(worker_states)
    if worker_weights is None:
        ws = [1.0 / n_w] * n_w
    else:
        if len(worker_weights) != n_w:
            raise ValueError("worker_weights length must match worker_states")
        tot_w = float(sum(worker_weights))
        if tot_w <= 0.0:
            raise ValueError("worker_weights sum must be positive")
        ws = [float(w) / tot_w for w in worker_weights]

    theta_next: dict[str, torch.Tensor] = {}
    v_next: dict[str, torch.Tensor] = {}
    delta_sq_sum = 0.0
    param_sq_sum = 0.0
    max_delta_abs = 0.0

    for k, ref_t in theta_t.items():
        if not ref_t.is_floating_point():
            theta_next[k] = worker_states[0][k].detach().cpu().clone()
            continue

        base = ref_t.detach().cpu().float()
        if _is_simple_avg_key(k, base):
            avg = torch.zeros_like(base)
            for w_sd, coef in zip(worker_states, ws):
                avg.add_(w_sd[k].detach().cpu().float(), alpha=coef)
            if not bool(torch.isfinite(avg).all().item()):
                raise RuntimeError(f"Non-finite simple average on buffer {k}")
            theta_next[k] = avg
            continue

        delta_avg = torch.zeros_like(base)
        for w_sd, coef in zip(worker_states, ws):
            delta_avg.add_(w_sd[k].detach().cpu().float() - base, alpha=coef)

        v_old = outer_v.get(k)
        if v_old is None or tuple(v_old.shape) != tuple(base.shape):
            v_cur = delta_avg.clone()
        else:
            v_cur = v_old.detach().cpu().float().mul(mu).add_(delta_avg)

        # Nesterov lookahead step: theta_{t+1} = theta_t + eta * (mu * v_{t+1} + delta_avg)
        step_dir = v_cur.mul(mu).add_(delta_avg)
        updated = base.add(step_dir, alpha=eta)
        if not bool(torch.isfinite(updated).all().item()):
            raise RuntimeError(f"Non-finite outer Nesterov update on parameter {k}")

        theta_next[k] = updated
        v_next[k] = v_cur
        delta_sq_sum += float(delta_avg.pow(2).sum().item())
        param_sq_sum += float(base.pow(2).sum().item())
        max_delta_abs = max(max_delta_abs, float(delta_avg.abs().max().item()))

    delta_norm = math.sqrt(delta_sq_sum)
    param_norm = math.sqrt(max(1e-12, param_sq_sum))
    stats = {
        "n_workers_merged": n_w,
        "delta_l2_norm": round(delta_norm, 6),
        "rel_delta_norm": round(delta_norm / param_norm, 6),
        "max_delta_abs": round(max_delta_abs, 6),
    }
    return theta_next, v_next, stats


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


def _sh_capture(cmd: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def query_colab_usage() -> tuple[float, float, int]:
    r = _sh_capture(_colab_cmd("usage"), timeout=30)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m_bal = re.search(r"Current balance:\s*([0-9.]+)", txt)
    m_rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", txt)
    m_asgn = re.search(r"Active assignments:\s*(\d+)", txt)
    bal = float(m_bal.group(1)) if m_bal else 0.0
    rate = float(m_rate.group(1)) if m_rate else 0.0
    asgn = int(m_asgn.group(1)) if m_asgn else 0
    return bal, rate, asgn


def _parse_gpu_spec(spec: str) -> tuple[str, bool]:
    parts = spec.strip().split(":")
    gpu = parts[0].strip().upper()
    hm = len(parts) > 1 and parts[1].strip().lower() in ("highmem", "high-mem", "hm")
    if gpu in ("H100", "G4"):
        hm = False
    return gpu, hm


def upload_file_chunked(
    session_name: str,
    local_path: Path,
    remote_path: str,
    chunk_mb: int = 24,
    parallel: int = 3,
) -> None:
    """Upload arbitrary-sized files reliably to Colab (splits >chunk_mb into <=24MB parts under GFE PUT limits + verifies SHA-256!)."""
    size = local_path.stat().st_size
    chunk_bytes = chunk_mb * 1024 * 1024
    if size <= chunk_bytes:
        last_err = ""
        for attempt in range(1, 4):
            r = _sh_capture(
                _colab_cmd("upload", "-s", session_name, _to_wsl_path(local_path), remote_path),
                timeout=300,
            )
            if r.returncode == 0:
                return
            last_err = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()[-400:]
            if attempt < 3:
                time.sleep(2.0 * attempt)
        raise RuntimeError(f"colab upload failed for {local_path.name}: {last_err}")

    # Split into <=24MB chunks locally + compute exact SHA-256
    t0 = time.perf_counter()
    h = hashlib.sha256()
    n_parts = (size + chunk_bytes - 1) // chunk_bytes
    remote_dir = f"/content/_dz_up_{os.getpid()}_{int(time.time())}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="dz_up_parts_"))
    part_paths: list[tuple[int, Path, str]] = []
    try:
        with open(local_path, "rb") as f:
            for idx in range(n_parts):
                data = f.read(chunk_bytes)
                h.update(data)
                p = tmp_dir / f"part_{idx:04d}.bin"
                p.write_bytes(data)
                part_paths.append((idx, p, f"{remote_dir}/part_{idx:04d}.bin"))
        want_sha = h.hexdigest()

        # Create remote staging directory cleanly first (using -f for exact colab exec syntax)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(f"import os\nos.makedirs({remote_dir!r}, exist_ok=True)\n")
            mk_p = Path(tf.name)
        try:
            last_mk_err = ""
            ok_mk = False
            for mk_att in range(1, 3):
                try:
                    r_mk = _sh_capture(
                        _colab_cmd("exec", "-s", session_name, "--timeout", "60", "-f", _to_wsl_path(mk_p)),
                        timeout=75,
                    )
                    if r_mk.returncode == 0:
                        ok_mk = True
                        break
                    last_mk_err = f"{r_mk.stderr} {r_mk.stdout}".strip()[-300:]
                except subprocess.TimeoutExpired as te:
                    last_mk_err = str(te)
                if mk_att < 2:
                    time.sleep(2.0)
            if not ok_mk:
                raise RuntimeError(f"Failed creating remote chunk dir: {last_mk_err}")
        finally:
            mk_p.unlink(missing_ok=True)

        def _up_part(item: tuple[int, Path, str]) -> None:
            idx, lp, rp = item
            last_err = ""
            for attempt in range(1, 4):
                r = _sh_capture(_colab_cmd("upload", "-s", session_name, _to_wsl_path(lp), rp), timeout=300)
                if r.returncode == 0:
                    return
                last_err = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()[-300:]
                if attempt < 3:
                    time.sleep(2.0 * attempt)
            raise RuntimeError(f"Chunk {idx}/{n_parts} upload failed: {last_err}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
            futs = [ex.submit(_up_part, it) for it in part_paths]
            for fut in futs:
                fut.result()

        # Reassemble atomically on remote VM, verify exact SHA-256, and remove staging dir!
        join_code = f"""
import hashlib, os, shutil
rdir = {remote_dir!r}
outp = {remote_path!r}
tmp_out = outp + ".tmp"
os.makedirs(os.path.dirname(outp) or "/content", exist_ok=True)
h = hashlib.sha256()
with open(tmp_out, "wb") as wf:
    for i in range({n_parts}):
        pp = os.path.join(rdir, f"part_{{i:04d}}.bin")
        with open(pp, "rb") as rf:
            while True:
                buf = rf.read(8 * 1024 * 1024)
                if not buf:
                    break
                h.update(buf)
                wf.write(buf)
        os.remove(pp)
shutil.rmtree(rdir, ignore_errors=True)
got = h.hexdigest()
if got != {want_sha!r}:
    os.remove(tmp_out)
    raise RuntimeError(f"SHA256 mismatch: {{got}} != {want_sha}")
os.replace(tmp_out, outp)
print(f"[ChunkUpload] Verified {{outp}} ({{os.path.getsize(outp)/1e6:.1f}} MB, sha256={{got[:12]}})", flush=True)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(join_code)
            jp = Path(tf.name)
        try:
            r_join = _sh_capture(_colab_cmd("exec", "-s", session_name, "--timeout", "180", "-f", _to_wsl_path(jp)), timeout=210)
            if r_join.returncode != 0:
                raise RuntimeError(f"Chunk reassembly failed: {r_join.stderr} {r_join.stdout}")
        finally:
            jp.unlink(missing_ok=True)
        dt = time.perf_counter() - t0
        print(
            f"[ChunkUpload] {local_path.name} ({size/1e6:.1f} MB in {n_parts}x{chunk_mb}MB parts) -> {remote_path} "
            f"in {dt:.1f}s ({(size/1e6)/max(0.1,dt):.1f} MB/s, SHA256 OK)",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class ColabDiLoCoWorker:
    """Persistent Google Colab worker session reused across DiLoCo rounds."""

    def __init__(
        self,
        worker_id: int,
        session_name: str,
        gpu_priority: list[str],
        src_tar: Path,
        val_tar: Optional[Path],
        init_ckpt_path: Optional[Path] = None,
        round_timeout: int = 3600,
        upgrade_gpus: Optional[list[str]] = None,
        upgrade_probe_every: int = 0,
    ):
        self.worker_id = worker_id
        self.session_name = session_name
        self.gpu_priority = gpu_priority
        self.upgrade_gpus = upgrade_gpus or []
        self.upgrade_probe_every = max(0, int(upgrade_probe_every))
        self.src_tar = src_tar
        self.val_tar = val_tar
        self.init_ckpt_path = init_ckpt_path
        self.round_timeout = round_timeout
        self.alive = False
        self.bootstrapped = False
        self.gpu_tag = ""
        self.respawn_count = 0

    def ensure_ready(self, round_idx: int = 1) -> None:
        if self.alive and self.bootstrapped:
            return
        self.stop()
        # Only probe high-tier upgrade GPUs when respawning on round > 1 & upgrade_probe_every matches
        probe_list = list(self.gpu_priority)
        if (
            self.worker_id == 0
            and self.upgrade_gpus
            and self.upgrade_probe_every > 0
            and round_idx > 1
            and (round_idx % self.upgrade_probe_every == 0)
        ):
            probe_list = [g for g in self.upgrade_gpus if g not in probe_list] + probe_list
        # Provision GPU in priority order
        last_err = ""
        for spec in probe_list:
            gpu, hm = _parse_gpu_spec(spec)
            cmd = _colab_cmd("new", "-s", self.session_name, "--gpu", gpu)
            if hm:
                cmd.append("--high-mem")
            print(f"[Worker {self.worker_id} | {self.session_name}] Provisioning {spec}...", flush=True)
            try:
                r = _sh_capture(cmd, timeout=36)
                if r.returncode == 0:
                    self.alive = True
                    self.gpu_tag = spec
                    print(f"[Worker {self.worker_id} | {self.session_name}] READY ({spec})", flush=True)
                    break
                last_err = (r.stderr or r.stdout or "")[-300:]
            except subprocess.TimeoutExpired:
                last_err = f"{spec} timed out"
            _sh_capture(_colab_cmd("stop", "-s", self.session_name), timeout=20)
        if not self.alive:
            raise RuntimeError(f"Worker {self.worker_id} failed to provision any GPU from {probe_list}: {last_err}")

        # Upload source tarball + cached val_shards + bootstrap packages ONCE per VM lifetime!
        r_up = _sh_capture(
            _colab_cmd("upload", "-s", self.session_name, _to_wsl_path(self.src_tar), "/content/dice_zero_src.tgz"),
            timeout=300,
        )
        if r_up.returncode != 0:
            raise RuntimeError(f"Worker {self.worker_id} src upload failed: {r_up.stderr}")
        if self.val_tar is not None and self.val_tar.exists():
            _sh_capture(
                _colab_cmd("upload", "-s", self.session_name, _to_wsl_path(self.val_tar), "/content/val_shards.tgz"),
                timeout=120,
            )
        if self.init_ckpt_path is not None and self.init_ckpt_path.exists():
            upload_file_chunked(self.session_name, self.init_ckpt_path, "/content/init_ckpt.pt")

        bootstrap_code = """
import os, shutil, subprocess, sys, tarfile
os.makedirs("/content/RNN", exist_ok=True)
with tarfile.open("/content/dice_zero_src.tgz", "r:gz") as tf:
    tf.extractall("/content/RNN")
os.chdir("/content/RNN")
os.makedirs("/content/work/val_shards", exist_ok=True)
if os.path.exists("/content/val_shards.tgz"):
    with tarfile.open("/content/val_shards.tgz", "r:gz") as tf:
        tf.extractall("/content/work/val_shards")

def run_cmd(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Bootstrap failed rc={rc}: {cmd}")

run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"])
pkgs = ["ninja", "flash-linear-attention", "datasets", "tokenizers", "hf_xet", "sympy"]
if shutil.which("uv"):
    run_cmd(["uv", "pip", "install", "--python", sys.executable, "-q"] + pkgs)
    try:
        run_cmd(["uv", "pip", "install", "--python", sys.executable, "-q", "liger-kernel"])
    except Exception:
        pass
else:
    run_cmd([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
print("[Bootstrap] READY", flush=True)
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(bootstrap_code)
            bp = Path(tf.name)
        try:
            try:
                r_boot = subprocess.run(
                    _colab_cmd("exec", "-s", self.session_name, "--timeout", "360", "-f", _to_wsl_path(bp)),
                    check=False,
                    timeout=420,
                )
            except subprocess.TimeoutExpired as te:
                self.stop()
                raise RuntimeError(f"Worker {self.worker_id} bootstrap timed out locally: {te}") from te
            if r_boot.returncode != 0:
                self.stop()
                raise RuntimeError(f"Worker {self.worker_id} bootstrap failed rc={r_boot.returncode}")
        finally:
            bp.unlink(missing_ok=True)
        self.bootstrapped = True

    def run_round(
        self,
        round_idx: int,
        global_weights_path: Path,
        out_worker_weights_path: Path,
        script_args: list[str],
        remote_script: str = "training_zero/pretrain.py",
    ) -> dict[str, Any]:
        was_bootstrapped = self.bootstrapped
        self.ensure_ready(round_idx=round_idx)
        if not was_bootstrapped and round_idx > 1:
            self.respawn_count += 1

        # Upload compact global weights for this round (chunked <=24MB + SHA-256 verified!)
        try:
            upload_file_chunked(self.session_name, global_weights_path, "/content/global_weights_fp16.pt")
        except Exception as up_exc:
            self.alive = False
            self.bootstrapped = False
            raise RuntimeError(f"Worker {self.worker_id} global weights upload failed: {up_exc}") from up_exc

        full_args = list(script_args) + [
            "--work-dir", "/content/work",
            "--init-weights", "/content/global_weights_fp16.pt",
            "--export-weights-fp16", "/content/work/worker_weights_fp16.pt",
        ]
        # Shift seed cleanly if this worker respawned on a fresh VM so it never repeats Round 1 shards
        if self.respawn_count > 0:
            for idx in range(len(full_args) - 1):
                if full_args[idx] == "--seed":
                    full_args[idx + 1] = str(int(full_args[idx + 1]) + self.respawn_count * 9973)

        runner_code = f"""
import os, subprocess, sys
os.chdir("/content/RNN")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
env["DICEZERO_PQ_CACHE_DIR"] = "/content/work/pq_cache"
cmd = [sys.executable, "-u", {remote_script!r}] + {full_args!r}
print("[Worker {self.worker_id} Round {round_idx}] RUN:", " ".join(cmd), flush=True)
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in p.stdout:
    sys.stdout.write(f"[W{self.worker_id}] " + line)
    sys.stdout.flush()
rc = p.wait()
if rc != 0:
    raise RuntimeError(f"Worker {self.worker_id} round {round_idx} exited with rc={{rc}}")
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(runner_code)
            rp = Path(tf.name)
        try:
            try:
                r_exec = subprocess.run(
                    _colab_cmd("exec", "-s", self.session_name, "--timeout", str(self.round_timeout), "-f", _to_wsl_path(rp)),
                    check=False,
                    timeout=self.round_timeout + 120,
                )
            except subprocess.TimeoutExpired as te:
                self.stop()
                raise RuntimeError(f"Worker {self.worker_id} exec timed out locally after {self.round_timeout + 120}s") from te
            if r_exec.returncode != 0:
                self.stop()
                raise RuntimeError(f"Worker {self.worker_id} exec failed rc={r_exec.returncode}")
        finally:
            rp.unlink(missing_ok=True)

        # Download compact worker weights atomically with 3x retry + backoff
        tmp_dl = out_worker_weights_path.with_name(out_worker_weights_path.name + ".dl.tmp")
        ok_dl = False
        last_err = ""
        for attempt in range(1, 4):
            tmp_dl.unlink(missing_ok=True)
            r_dl = _sh_capture(
                _colab_cmd("download", "-s", self.session_name, "/content/work/worker_weights_fp16.pt", _to_wsl_path(tmp_dl)),
                timeout=900,
            )
            if r_dl.returncode == 0 and tmp_dl.exists() and tmp_dl.stat().st_size > 0:
                os.replace(tmp_dl, out_worker_weights_path)
                ok_dl = True
                break
            tmp_dl.unlink(missing_ok=True)
            last_err = (r_dl.stderr or r_dl.stdout or "").strip()[:300]
            print(f"[Worker {self.worker_id}] WARN download attempt {attempt}/3 failed: {last_err}", flush=True)
            if attempt < 3:
                time.sleep(2.0 * attempt)

        if not ok_dl:
            self.alive = False
            self.bootstrapped = False
            raise RuntimeError(f"Worker {self.worker_id} failed to download worker_weights_fp16.pt: {last_err}")

        payload = torch.load(out_worker_weights_path, map_location="cpu", weights_only=False)
        return payload

    def stop(self) -> None:
        if self.alive or self.bootstrapped:
            print(f"[Worker {self.worker_id} | {self.session_name}] Stopping Colab session...", flush=True)
        _sh_capture(_colab_cmd("stop", "-s", self.session_name), timeout=30)
        self.alive = False
        self.bootstrapped = False


class LocalGPUWorker:
    """Local AMD ROCm / CUDA GPU worker running in parallel with Colab workers at 0.00 CU/hr!"""

    def __init__(
        self,
        worker_id: int,
        python_exe: str,
        work_dir: Path,
        val_dir: Path,
        device_index: int = 0,
        round_timeout: int = 3600,
    ):
        self.worker_id = worker_id
        self.python_exe = python_exe
        self.work_dir = work_dir
        self.val_dir = val_dir
        self.device_index = device_index
        self.round_timeout = round_timeout
        self.work_dir.mkdir(parents=True, exist_ok=True)
        # Ensure cached val_shards are mirrored into local worker work_dir
        local_val = self.work_dir / "val_shards"
        local_val.mkdir(parents=True, exist_ok=True)
        for p in self.val_dir.glob("val_*.npy"):
            dst = local_val / p.name
            if not dst.exists():
                shutil.copy2(p, dst)

    def run_round(
        self,
        round_idx: int,
        global_weights_path: Path,
        out_worker_weights_path: Path,
        script_args: list[str],
        remote_script: str = "training_zero/pretrain.py",
    ) -> dict[str, Any]:
        win_script = _to_win_path(REPO_ROOT / remote_script)
        win_work = _to_win_path(self.work_dir)
        win_init = _to_win_path(global_weights_path)
        win_out = _to_win_path(out_worker_weights_path)

        full_args = list(script_args) + [
            "--work-dir", win_work,
            "--init-weights", win_init,
            "--export-weights-fp16", win_out,
        ]
        # Replace relative tok-json with Windows path if invoked from WSL
        for i in range(len(full_args) - 1):
            if full_args[i] == "--tok-json" and not Path(full_args[i + 1]).is_absolute():
                full_args[i + 1] = _to_win_path(REPO_ROOT / full_args[i + 1])

        cmd = [self.python_exe, "-u", win_script] + full_args
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["HIP_VISIBLE_DEVICES"] = str(self.device_index)
        env["CUDA_VISIBLE_DEVICES"] = str(self.device_index)
        env["DICEZERO_PQ_CACHE_DIR"] = _to_win_path(self.work_dir / "pq_cache")

        print(f"[LocalWorker {self.worker_id} Round {round_idx}] RUN: {' '.join(cmd)}", flush=True)
        p = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert p.stdout is not None
        timed_out = threading.Event()

        def _watchdog() -> None:
            timed_out.set()
            try:
                p.kill()
            except Exception:
                pass

        timer = threading.Timer(self.round_timeout, _watchdog)
        timer.daemon = True
        timer.start()
        try:
            for line in p.stdout:
                sys.stdout.write(f"[W{self.worker_id}:local] " + line)
                sys.stdout.flush()
            rc = p.wait()
        finally:
            timer.cancel()
        if timed_out.is_set():
            raise TimeoutError(f"LocalWorker {self.worker_id} exceeded round timeout {self.round_timeout}s")
        if rc != 0:
            raise RuntimeError(f"LocalWorker {self.worker_id} exited with rc={rc}")
        if not out_worker_weights_path.exists():
            raise RuntimeError(f"LocalWorker {self.worker_id} did not write {out_worker_weights_path}")
        return torch.load(out_worker_weights_path, map_location="cpu", weights_only=False)

    def stop(self) -> None:
        pass


def export_global_dicernn(
    theta_fp32: dict[str, torch.Tensor],
    cfg_dict: dict[str, Any],
    out_path: Path,
    tok_json: Path,
    quantize_int8: bool = True,
) -> None:
    """Export global DiLoCo model weights to native C++20 .dicernn locally on CPU (0.00 CU!)."""
    from training_zero.export_dicernn import export_dice_zero_to_dicernn
    from training_zero.model import DiceZeroConfig, DiceZeroModel

    cfg_clean = dict(cfg_dict)
    cfg_clean["kernel_backend"] = "ref_fp32"
    cfg = DiceZeroConfig(**cfg_clean)
    model = DiceZeroModel(cfg)
    model.load_state_dict(theta_fp32, strict=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    export_dice_zero_to_dicernn(model, tmp, tok_json, quantize_int8=quantize_int8)
    os.replace(tmp, out_path)
    del model
    gc.collect()
    print(f"[DiLoCo Export] Wrote {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)", flush=True)


def run_local_val_eval(
    theta_fp32: dict[str, torch.Tensor],
    cfg_dict: dict[str, Any],
    val_dir: Path,
    seq_len: int,
    python_exe: str,
    use_local_gpu: bool,
) -> tuple[dict[str, float], dict[str, float]]:
    """Run held-out 4-domain Val PPL + R=1..4 loop scaling locally (0.00 CU!)."""
    tmp_ckpt = Path(tempfile.gettempdir()) / f"dz_diloco_eval_{os.getpid()}.pt"
    tmp_out = Path(tempfile.gettempdir()) / f"dz_diloco_eval_{os.getpid()}.json"
    _atomic_torch_save({"cfg": cfg_dict, "model": theta_fp32}, tmp_ckpt)
    try:
        eval_code = f"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, {_to_win_path(REPO_ROOT)!r})
from training_zero.data_stream import VAL_DOMAINS
from training_zero.gendelta_ops import resolve_backend
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.pretrain import evaluate_domains, eval_loop_scaling

ck = torch.load({_to_win_path(tmp_ckpt)!r}, map_location="cpu", weights_only=False)
use_gpu = {bool(use_local_gpu)!r} and torch.cuda.is_available()
dev = torch.device("cuda:0" if use_gpu else "cpu")
bk = "cuda_sram" if use_gpu else "ref_fp32"
if use_gpu:
    with torch.enable_grad():
        bk = resolve_backend("cuda_sram")
cfg_d = dict(ck["cfg"])
cfg_d["kernel_backend"] = bk
cfg = DiceZeroConfig(**cfg_d)
model = DiceZeroModel(cfg).to(dev)
model.load_state_dict(ck["model"], strict=True)
model._resolved_backend = bk
amp_dt = torch.bfloat16 if (use_gpu and torch.cuda.is_bf16_supported(including_emulation=False)) else (torch.float16 if use_gpu else torch.float32)
vdir = Path({_to_win_path(val_dir)!r})
val_shards = {{d: np.load(vdir / f"val_{{d}}.npy") for d in VAL_DOMAINS if (vdir / f"val_{{d}}.npy").exists()}}
ev = evaluate_domains(model, val_shards, min({int(seq_len)}, 2048), dev, amp_dt, num_loops=3, batches_per_domain=8, batch_size=4 if use_gpu else 2)
loop_ev = eval_loop_scaling(model, val_shards, min({int(seq_len)}, 2048), dev, amp_dt)
Path({_to_win_path(tmp_out)!r}).write_text(json.dumps({{"val": ev, "loop_scaling": loop_ev}}), encoding="utf-8")
"""
        env = os.environ.copy()
        env["HIP_VISIBLE_DEVICES"] = "0"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        r = subprocess.run([python_exe, "-c", eval_code], capture_output=True, text=True, timeout=600, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"Local eval failed rc={r.returncode}: {(r.stderr or r.stdout)[-500:]}")
        data = json.loads(tmp_out.read_text(encoding="utf-8"))
        return data["val"], data["loop_scaling"]
    finally:
        tmp_ckpt.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def run_local_sft_effort_probes(
    theta_fp32: dict[str, torch.Tensor],
    cfg_dict: dict[str, Any],
    tok_json: Path,
    python_exe: str,
    use_local_gpu: bool,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Run same-prompt low(R=1)/medium(R=2)/high(R=3) effort-separation probes locally (0.00 CU!)."""
    tmp_ckpt = Path(tempfile.gettempdir()) / f"dz_diloco_sft_probe_{os.getpid()}.pt"
    tmp_out = Path(tempfile.gettempdir()) / f"dz_diloco_sft_probe_{os.getpid()}.json"
    _atomic_torch_save({"cfg": cfg_dict, "model": theta_fp32}, tmp_ckpt)
    try:
        probe_code = f"""
import json, sys
from pathlib import Path
import torch
from tokenizers import Tokenizer as HFTokenizer
sys.path.insert(0, {_to_win_path(REPO_ROOT)!r})
from training_zero.gendelta_ops import resolve_backend
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.sft_reasoning import run_effort_probes

ck = torch.load({_to_win_path(tmp_ckpt)!r}, map_location="cpu", weights_only=False)
use_gpu = {bool(use_local_gpu)!r} and torch.cuda.is_available()
dev = torch.device("cuda:0" if use_gpu else "cpu")
bk = "cuda_sram" if use_gpu else "ref_fp32"
if use_gpu:
    with torch.enable_grad():
        bk = resolve_backend("cuda_sram")
cfg_d = dict(ck["cfg"])
cfg_d["kernel_backend"] = bk
cfg_d["use_mtp"] = False
cfg = DiceZeroConfig(**cfg_d)
model = DiceZeroModel(cfg).to(dev)
model.load_state_dict(ck["model"], strict=True)
model._resolved_backend = bk
amp_dt = torch.bfloat16 if (use_gpu and torch.cuda.is_bf16_supported(including_emulation=False)) else (torch.float16 if use_gpu else torch.float32)
tok = HFTokenizer.from_file({_to_win_path(tok_json)!r})
prompts = [
    "Maya buys 12 notebooks at $7 each and pays a $6 fee. If she pays with $100, how much change is left? Put your final number inside \\\\boxed{{}}.",
    "Write a Python function `is_prime(n)` that returns `True` if integer `n` is prime and `False` otherwise. Wrap your code in ```python ... ```.",
]
rep = run_effort_probes(model, tok, dev, amp_dt, prompts=prompts, max_new_tokens={int(max_new_tokens)})
Path({_to_win_path(tmp_out)!r}).write_text(json.dumps(rep), encoding="utf-8")
"""
        env = os.environ.copy()
        env["HIP_VISIBLE_DEVICES"] = "0"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        r = subprocess.run([python_exe, "-c", probe_code], capture_output=True, text=True, timeout=600, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"Local SFT probe failed rc={r.returncode}: {(r.stderr or r.stdout)[-500:]}")
        return json.loads(tmp_out.read_text(encoding="utf-8"))
    finally:
        tmp_ckpt.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)


def init_global_model_state(preset: str, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    from training_zero.model import DiceZeroConfig, DiceZeroModel
    from training_zero.pretrain import PRESETS

    torch.manual_seed(seed)
    pkw = dict(PRESETS[preset])
    pkw["kernel_backend"] = "ref_fp32"
    cfg = DiceZeroConfig(**pkw)
    model = DiceZeroModel(cfg)
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    cfg_dict = cfg.to_dict()
    del model
    gc.collect()
    return sd, cfg_dict


def main() -> None:
    ap = argparse.ArgumentParser("Dice-Zero Multi-Node DiLoCo Swarm Orchestrator")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--local-dir", default="/mnt/d/DiceZero" if _is_wsl() else "D:/DiceZero")
    ap.add_argument("--mode", choices=["pretrain", "sft", "rlvr"], default="pretrain")
    ap.add_argument("--preset", default="xxs_350m")
    ap.add_argument("--stage", choices=["foundation", "anneal"], default="foundation")
    ap.add_argument("--phase", choices=["stable", "decay", "cosine"], default="stable")
    ap.add_argument("--colab-workers", type=int, default=1, help="Number of persistent Colab GPU workers")
    ap.add_argument("--local-rocm", action="store_true", default=False, help="Attach local AMD ROCm / CUDA GPU as a 0-CU DiLoCo worker")
    ap.add_argument("--no-local-rocm", dest="local_rocm", action="store_false")
    ap.add_argument("--local-python", default=DEFAULT_LOCAL_ROCM_PY)
    ap.add_argument("--local-device-index", type=int, default=0)
    ap.add_argument("--gpus", default="T4", help="Colab GPU priority list per worker (e.g. T4 or H100,G4,A100,L4,T4)")
    ap.add_argument("--upgrade-gpus", default="H100,G4,A100,L4", help="Optional high-tier GPUs probed on Worker 0 respawn")
    ap.add_argument("--upgrade-probe-every", type=int, default=0, help="Probe --upgrade-gpus on Worker 0 respawn every N rounds (0=disabled)")
    ap.add_argument("--session-prefix", default="dice-t4-w")
    ap.add_argument("--rounds", type=int, default=20, help="Total target global DiLoCo rounds")
    ap.add_argument("--round-steps", "--colab-round-steps", dest="colab_round_steps", type=int, default=100, help="Inner steps H_colab per Colab worker per round")
    ap.add_argument("--local-round-steps", type=int, default=0, help="Inner steps H_local for local GPU worker (0 = match --colab-round-steps)")
    ap.add_argument("--total-steps", type=int, default=20000, help="Global step horizon for WSD LR schedule")
    ap.add_argument("--mu", type=float, default=0.9, help="DiLoCo outer Nesterov momentum")
    ap.add_argument("--eta", type=float, default=0.7, help="DiLoCo outer learning rate")
    ap.add_argument("--batch-size", type=int, default=4, help="Microbatch size on Colab workers")
    ap.add_argument("--grad-accum", type=int, default=8, help="Grad accum on Colab workers")
    ap.add_argument("--local-batch-size", type=int, default=0, help="Optional microbatch size on local GPU worker (0 = match --batch-size)")
    ap.add_argument("--local-grad-accum", type=int, default=0, help="Optional grad accum on local GPU worker (0 = match --grad-accum)")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--muon-lr-mult", type=float, default=3.0)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--decay-start-step", type=int, default=0, help="WSD decay start step forwarded to pretrain.py")
    ap.add_argument("--decay-steps", type=int, default=0, help="WSD decay horizon forwarded to pretrain.py (0=total_steps - decay_start_step)")
    ap.add_argument("--keep-init-step", action="store_true", default=False, help="Keep global_step from --init-ckpt instead of resetting to 0 for a new stage")
    ap.add_argument("--shard-tokens", type=int, default=8_000_000)
    ap.add_argument("--eval-every-rounds", type=int, default=2)
    ap.add_argument("--export-every-rounds", type=int, default=5)
    ap.add_argument("--round-timeout", type=int, default=3600)
    ap.add_argument("--extra-worker-args", default="", help="Extra CLI args forwarded to worker script")
    ap.add_argument("--colab-extra-args", default="", help="Extra CLI args forwarded ONLY to Colab workers")
    ap.add_argument("--local-extra-args", default="", help="Extra CLI args forwarded ONLY to local ROCm worker")
    ap.add_argument("--init-ckpt", default="", help="Optional existing checkpoint to initialize global theta_0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    total_workers = args.colab_workers + (1 if args.local_rocm else 0)
    if total_workers < 1:
        raise ValueError("Need at least 1 worker (--colab-workers >= 1 or --local-rocm)")

    local_root = Path(args.local_dir)
    run_dir = local_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    val_dir = local_root / "val_shards"
    val_dir.mkdir(parents=True, exist_ok=True)
    tok_json = REPO_ROOT / "results_gpu" / "smollm2_tokenizer.json"

    global_ckpt_path = run_dir / "diloco_global_latest.pt"
    best_ckpt_path = run_dir / "diloco_global_best.pt"
    metrics_path = run_dir / "diloco_metrics.json"
    weights_xfer_path = run_dir / "global_weights_fp16.pt"

    # Load or initialize global DiLoCo master state (FP32 on CPU)
    start_round = 0
    global_step = 0
    total_tokens_seen = 0
    best_ppl = float("inf")
    history: list[dict[str, Any]] = []
    outer_v: dict[str, torch.Tensor] = {}

    if global_ckpt_path.exists():
        print(f"[DiLoCo] Resuming global master checkpoint: {global_ckpt_path}", flush=True)
        ck = torch.load(global_ckpt_path, map_location="cpu", weights_only=False)
        theta_t = {k: v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu() for k, v in ck["model"].items()}
        outer_v = {k: v.detach().cpu().float() for k, v in ck.get("outer_v", {}).items()}
        cfg_dict = ck["cfg"]
        start_round = int(ck.get("round", 0))
        global_step = int(ck.get("global_step", 0))
        total_tokens_seen = int(ck.get("total_tokens_seen", 0))
        best_ppl = float(ck.get("best_ppl", float("inf")))
        history = list(ck.get("history", []))
        del ck
        gc.collect()
    elif args.init_ckpt:
        init_p = Path(args.init_ckpt)
        print(f"[DiLoCo] Initializing global theta_0 from: {init_p}", flush=True)
        ck = torch.load(init_p, map_location="cpu", weights_only=False)
        theta_t = {k: v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu() for k, v in ck["model"].items()}
        cfg_dict = ck["cfg"]
        global_step = int(ck.get("step", ck.get("global_step", 0))) if args.keep_init_step else 0
        total_tokens_seen = int(ck.get("tokens_seen", ck.get("total_tokens_seen", 0)))
        del ck
        gc.collect()
    else:
        print(f"[DiLoCo] Initializing fresh {args.preset} global master state (seed={args.seed})...", flush=True)
        theta_t, cfg_dict = init_global_model_state(args.preset, args.seed)

    # Stage 3/4 (sft/rlvr) drop MTP head; strip mtp_head.* from global state so worker state_dicts match 100%!
    if args.mode in ("sft", "rlvr"):
        cfg_dict = dict(cfg_dict)
        cfg_dict["use_mtp"] = False
        theta_t = {k: v for k, v in theta_t.items() if not k.startswith("mtp_head.")}
        outer_v = {k: v for k, v in outer_v.items() if not k.startswith("mtp_head.")}

    init_ckpt_path: Optional[Path] = Path(args.init_ckpt) if args.init_ckpt else None
    rlvr_anchor_path: Optional[Path] = None
    if args.mode == "rlvr":
        if init_ckpt_path is None or not init_ckpt_path.exists():
            raise ValueError("--mode rlvr requires --init-ckpt <path_to_sft_ckpt.pt> to anchor KL ref_model!")
        # Pack compact FP16 SFT anchor (~689 MB vs 2.76 GB full ckpt) so Colab upload is 4x faster & chunked!
        rlvr_anchor_path = run_dir / "sft_anchor_fp16.pt"
        if not rlvr_anchor_path.exists():
            print(f"[DiLoCo] Packing compact FP16 RLVR SFT anchor -> {rlvr_anchor_path}...", flush=True)
            ick = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
            icfg = dict(ick["cfg"])
            icfg["use_mtp"] = False
            isd = {k: v for k, v in ick["model"].items() if not k.startswith("mtp_head.")}
            _atomic_torch_save(pack_weights_fp16(isd, icfg, 0, 0, total_tokens_seen), rlvr_anchor_path)
            del ick, isd
            gc.collect()
            print(f"[DiLoCo] Packed SFT anchor ({rlvr_anchor_path.stat().st_size/1e6:.1f} MB)", flush=True)

    # Pack source & val_shards tarballs for Colab workers
    src_tar = Path(tempfile.gettempdir()) / f"dice_zero_diloco_src_{os.getpid()}.tgz"
    val_tar = Path(tempfile.gettempdir()) / f"dice_zero_diloco_val_{os.getpid()}.tgz"
    if args.colab_workers > 0:
        pack_source_tarball(src_tar)
        has_val_tar = pack_val_shards_tarball(val_dir, val_tar)
    else:
        has_val_tar = False

    gpu_priority = [g.strip() for g in args.gpus.split(",") if g.strip()]
    upgrade_gpus = [g.strip() for g in args.upgrade_gpus.split(",") if g.strip()]
    workers: list[ColabDiLoCoWorker | LocalGPUWorker] = []
    for wid in range(args.colab_workers):
        workers.append(
            ColabDiLoCoWorker(
                worker_id=wid,
                session_name=f"{args.session_prefix}{wid}",
                gpu_priority=gpu_priority,
                src_tar=src_tar,
                val_tar=val_tar if has_val_tar else None,
                init_ckpt_path=rlvr_anchor_path if args.mode == "rlvr" else None,
                round_timeout=args.round_timeout,
                upgrade_gpus=upgrade_gpus if wid == 0 else None,
                upgrade_probe_every=args.upgrade_probe_every if wid == 0 else 0,
            )
        )
    if args.local_rocm:
        local_wid = args.colab_workers
        workers.append(
            LocalGPUWorker(
                worker_id=local_wid,
                python_exe=args.local_python,
                work_dir=run_dir / f"local_worker_{local_wid}",
                val_dir=val_dir,
                device_index=args.local_device_index,
                round_timeout=args.round_timeout,
            )
        )

    stop_lock = threading.Lock()
    stopped_all = False

    def cleanup_all_workers() -> None:
        nonlocal stopped_all
        with stop_lock:
            if stopped_all:
                return
            stopped_all = True
        print("[DiLoCo] Cleaning up ALL workers to guarantee 0 leaked Compute Units...", flush=True)
        for w in workers:
            try:
                w.stop()
            except Exception as exc:
                print(f"[DiLoCo] WARN stopping worker {w.worker_id}: {exc}", flush=True)
        if args.colab_workers > 0:
            bal, rate, asgn = query_colab_usage()
            print(f"[DiLoCo] Post-cleanup Colab Usage: balance={bal:.2f} CU | rate={rate:.2f}/hr | active={asgn}", flush=True)
        src_tar.unlink(missing_ok=True)
        val_tar.unlink(missing_ok=True)

    def _sig_handler(signum, _frame):
        print(f"\n[DiLoCo] Caught signal {signum}; shutting down cleanly...", flush=True)
        cleanup_all_workers()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    extra_worker_tokens = shlex.split(args.extra_worker_args)
    colab_extra_tokens = shlex.split(args.colab_extra_args)
    local_extra_tokens = shlex.split(args.local_extra_args)
    local_bs = args.local_batch_size if args.local_batch_size > 0 else args.batch_size
    local_ga = args.local_grad_accum if args.local_grad_accum > 0 else args.grad_accum
    h_colab = args.colab_round_steps
    h_local = args.local_round_steps if args.local_round_steps > 0 else h_colab
    colab_toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    local_toks_per_step = local_bs * args.seq_len * local_ga
    script_map = {
        "pretrain": "training_zero/pretrain.py",
        "sft": "training_zero/sft_reasoning.py",
        "rlvr": "training_zero/rlvr_grpo.py",
    }
    remote_script = script_map[args.mode]

    print(
        f"==============================================================================\n"
        f" Dice-Zero Heterogeneous DiLoCo Swarm ({args.run_name} | mode={args.mode} | preset={args.preset})\n"
        f" Workers  : K={total_workers} (Colab={args.colab_workers} [{args.gpus}] H={h_colab} B={args.batch_size}xGA={args.grad_accum} | "
        f"LocalROCm={int(args.local_rocm)} H={h_local} B={local_bs}xGA={local_ga})\n"
        f" Rounds   : {start_round} -> {args.rounds} | T={args.seq_len} | mu={args.mu} eta={args.eta} | upgrade_every={args.upgrade_probe_every}\n"
        f" Resume   : global_step={global_step} | total_tokens={total_tokens_seen/1e6:.2f}M | best_ppl={best_ppl:.2f}\n"
        f"==============================================================================",
        flush=True,
    )

    try:
        for r_idx in range(start_round + 1, args.rounds + 1):
            t_round = time.perf_counter()
            print(f"\n>>> [DiLoCo Round {r_idx}/{args.rounds}] Packing global FP16 weights (step={global_step})...", flush=True)
            _atomic_torch_save(
                pack_weights_fp16(theta_t, cfg_dict, r_idx - 1, global_step, total_tokens_seen),
                weights_xfer_path,
            )

            def _run_one(w: ColabDiLoCoWorker | LocalGPUWorker) -> tuple[int, dict[str, Any], int, int]:
                is_local = isinstance(w, LocalGPUWorker)
                h_steps = h_local if is_local else h_colab
                bs_w = local_bs if is_local else args.batch_size
                ga_w = local_ga if is_local else args.grad_accum
                w_toks = h_steps * bs_w * args.seq_len * ga_w
                if args.mode == "pretrain":
                    eff_decay_steps = args.decay_steps if args.decay_steps > 0 else max(1, args.total_steps - args.decay_start_step)
                    w_args = [
                        "--preset", args.preset,
                        "--stage", args.stage,
                        "--phase", args.phase,
                        "--round-steps", str(h_steps),
                        "--total-steps", str(args.total_steps),
                        "--global-step", str(global_step),
                        "--warmup-steps", str(args.warmup_steps),
                        "--decay-start-step", str(args.decay_start_step),
                        "--decay-steps", str(eff_decay_steps),
                        "--batch-size", str(bs_w),
                        "--grad-accum", str(ga_w),
                        "--seq-len", str(args.seq_len),
                        "--lr", str(args.lr),
                        "--muon-lr-mult", str(args.muon_lr_mult),
                        "--shard-tokens", str(args.shard_tokens),
                        "--worker-id", str(w.worker_id),
                        "--num-workers", str(total_workers),
                        "--eval-every", "0",
                        "--save-every", str(h_steps),
                        "--log-every", str(max(1, min(25, h_steps))),
                        "--seed", str(args.seed),
                    ]
                elif args.mode == "sft":
                    init_arg = _to_win_path(weights_xfer_path) if is_local else "/content/global_weights_fp16.pt"
                    w_args = [
                        "--init-ckpt", init_arg,
                        "--resume",
                        "--steps", str(args.total_steps),
                        "--round-steps", str(h_steps),
                        "--global-step", str(global_step),
                        "--batch-size", str(bs_w),
                        "--grad-accum", str(ga_w),
                        "--seq-len", str(args.seq_len),
                        "--lr", str(args.lr),
                        "--save-every", str(h_steps),
                        "--probe-every", "0",
                        "--worker-id", str(w.worker_id),
                        "--num-workers", str(total_workers),
                        "--seed", str(args.seed),
                    ]
                else:
                    # mode == "rlvr": forward ONLY valid rlvr_grpo.py CLI flags + frozen SFT anchor!
                    if is_local:
                        init_arg = _to_win_path(rlvr_anchor_path) if rlvr_anchor_path else _to_win_path(weights_xfer_path)
                    else:
                        init_arg = "/content/init_ckpt.pt" if rlvr_anchor_path else "/content/global_weights_fp16.pt"
                    w_args = [
                        "--init-ckpt", init_arg,
                        "--resume",
                        "--steps", str(args.total_steps),
                        "--round-steps", str(h_steps),
                        "--global-step", str(global_step),
                        "--lr", str(args.lr),
                        "--save-every", str(h_steps),
                        "--worker-id", str(w.worker_id),
                        "--num-workers", str(total_workers),
                        "--seed", str(args.seed),
                    ]
                w_args += extra_worker_tokens + (local_extra_tokens if is_local else colab_extra_tokens)
                out_w_path = run_dir / f"worker_{w.worker_id}_weights_fp16.pt"
                payload = w.run_round(r_idx, weights_xfer_path, out_w_path, w_args, remote_script=remote_script)
                if args.mode == "rlvr":
                    # Harvest worker metrics_rlvr.json telemetry cleanly (best-effort, tiny ~1 KB file)
                    m_local = run_dir / f"worker_{w.worker_id}_metrics_rlvr.json"
                    try:
                        if is_local:
                            src_m = w.work_dir / "metrics_rlvr.json"
                            if src_m.exists():
                                shutil.copy2(src_m, m_local)
                        else:
                            tmp_m = m_local.with_name(m_local.name + ".tmp")
                            r_m = _sh_capture(
                                _colab_cmd("download", "-s", w.session_name, "/content/work/metrics_rlvr.json", _to_wsl_path(tmp_m)),
                                timeout=60,
                            )
                            if r_m.returncode == 0 and tmp_m.exists() and tmp_m.stat().st_size > 0:
                                os.replace(tmp_m, m_local)
                            else:
                                tmp_m.unlink(missing_ok=True)
                    except Exception:
                        pass
                if isinstance(payload, dict) and payload.get("round_tokens"):
                    w_toks = int(payload["round_tokens"])
                return w.worker_id, payload, h_steps, w_toks

            valid_sds: list[dict[str, torch.Tensor]] = []
            valid_token_weights: list[float] = []
            valid_steps: list[int] = []
            round_ces: list[float] = []
            round_tokens = 0
            failed_workers: list[int] = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=total_workers) as ex:
                futs = {ex.submit(_run_one, w): w for w in workers}
                for fut in concurrent.futures.as_completed(futs):
                    w = futs[fut]
                    try:
                        wid, payload, h_steps, w_toks = fut.result()
                        w_sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
                        ok, reason = validate_worker_state_dict(w_sd, theta_t)
                        if not ok:
                            print(f"[DiLoCo Round {r_idx}] REJECTING Worker {wid}: {reason}", flush=True)
                            failed_workers.append(wid)
                            if isinstance(w, ColabDiLoCoWorker):
                                w.stop()
                            continue
                        valid_sds.append(w_sd)
                        valid_token_weights.append(float(w_toks))
                        valid_steps.append(int(h_steps))
                        round_tokens += w_toks
                        if isinstance(payload, dict) and "round_ce" in payload and payload["round_ce"] is not None:
                            round_ces.append(float(payload["round_ce"]))
                        print(
                            f"[DiLoCo Round {r_idx}] Worker {wid} ACCEPTED "
                            f"(H={h_steps}, tok={w_toks/1e6:.2f}M, round_ce={payload.get('round_ce')})",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[DiLoCo Round {r_idx}] Worker {w.worker_id} FAILED: {exc}", flush=True)
                        failed_workers.append(w.worker_id)
                        if isinstance(w, ColabDiLoCoWorker):
                            w.stop()

            if not valid_sds:
                raise RuntimeError(f"[DiLoCo Round {r_idx}] ALL {total_workers} workers failed; aborting safely without corrupting theta_t!")

            # Exact token-weighted DiLoCo Outer Nesterov Momentum update on CPU in FP32!
            theta_t, outer_v, outer_stats = diloco_outer_step(
                theta_t, outer_v, valid_sds, mu=args.mu, eta=args.eta, worker_weights=valid_token_weights
            )
            del valid_sds
            gc.collect()

            # Advance global_step by token-weighted inner step count
            tot_tw = sum(valid_token_weights)
            step_adv = max(1, int(round(sum(s * tw for s, tw in zip(valid_steps, valid_token_weights)) / max(1.0, tot_tw))))
            global_step += step_adv
            total_tokens_seen += round_tokens
            round_dt = time.perf_counter() - t_round
            eff_tps = round_tokens / max(1e-3, round_dt)
            mean_ce = sum(round_ces) / len(round_ces) if round_ces else float("nan")

            cu_bal, cu_rate, _ = query_colab_usage() if args.colab_workers > 0 else (0.0, 0.0, 0)
            row: dict[str, Any] = {
                "round": r_idx,
                "global_step": global_step,
                "total_tokens_M": round(total_tokens_seen / 1e6, 2),
                "round_tokens_M": round(round_tokens / 1e6, 2),
                "round_wall_s": round(round_dt, 1),
                "swarm_tok_per_s": round(eff_tps, 1),
                "mean_worker_ce": round(mean_ce, 4) if math.isfinite(mean_ce) else None,
                "outer": outer_stats,
                "failed_workers": failed_workers,
                "cu_balance": round(cu_bal, 2),
                "cu_rate_hr": round(cu_rate, 2),
            }

            print(
                f"=== [DiLoCo Round {r_idx}/{args.rounds}] merged={outer_stats['n_workers_merged']}/{total_workers} "
                f"| tot={total_tokens_seen/1e6:.2f}M tok | swarm={eff_tps:.0f} tok/s ({round_dt:.1f}s) "
                f"| ce={mean_ce:.4f} | rel_d={outer_stats['rel_delta_norm']:.4e} | CU={cu_bal:.2f} ({cu_rate:.2f}/hr) ===",
                flush=True,
            )

            # Periodic held-out 4-domain Val PPL + R=1..4 loop scaling (pretrain only; runs locally -> 0.00 CU!)
            if args.mode == "pretrain" and args.eval_every_rounds > 0 and (r_idx % args.eval_every_rounds == 0 or r_idx == args.rounds):
                try:
                    ev, loop_ev = run_local_val_eval(
                        theta_t, cfg_dict, val_dir, args.seq_len, args.local_python, use_local_gpu=args.local_rocm
                    )
                    row["val"] = ev
                    row["loop_scaling"] = loop_ev
                    pre_ai_str = f" PreAI={ev['pre_ai_code']:.2f}" if "pre_ai_code" in ev else ""
                    print(
                        f"  >>> [GLOBAL VAL R{r_idx}] avg_PPL={ev['avg_ppl']:.2f} "
                        f"(FW={ev.get('fineweb_edu',0):.2f} Cosmo={ev.get('cosmopedia',0):.2f} "
                        f"Math={ev.get('finemath',0):.2f} Code={ev.get('code',0):.2f}{pre_ai_str}) | "
                        f"Loop R1={loop_ev['R1_ppl']:.2f} -> R2={loop_ev['R2_ppl']:.2f} -> R3={loop_ev['R3_ppl']:.2f} -> R4={loop_ev['R4_ppl']:.2f}",
                        flush=True,
                    )
                    if ev["avg_ppl"] < best_ppl:
                        best_ppl = ev["avg_ppl"]
                        _atomic_torch_save(
                            {
                                "cfg": cfg_dict,
                                "model": theta_t,
                                "outer_v": outer_v,
                                "round": r_idx,
                                "step": global_step,
                                "global_step": global_step,
                                "tokens_seen": total_tokens_seen,
                                "total_tokens_seen": total_tokens_seen,
                                "best_ppl": best_ppl,
                                "history": history + [row],
                            },
                            best_ckpt_path,
                        )
                        export_global_dicernn(
                            theta_t, cfg_dict, run_dir / f"dice_zero_{args.preset}_best_int8.dicernn", tok_json
                        )
                except Exception as ev_exc:
                    print(f"  [DiLoCo WARN] Local val eval failed: {ev_exc}", flush=True)

            elif args.mode in ("sft", "rlvr") and args.eval_every_rounds > 0 and (r_idx % args.eval_every_rounds == 0 or r_idx == args.rounds):
                try:
                    probes = run_local_sft_effort_probes(
                        theta_t, cfg_dict, tok_json, args.local_python, use_local_gpu=args.local_rocm
                    )
                    row["effort_probes"] = probes
                    for p_key, p_val in probes.items():
                        eff_str = " | ".join(
                            f"{e}(R={d['R']}): th={d['think_tokens']} tok={d['total_tokens']}"
                            for e, d in p_val["efforts"].items()
                        )
                        print(f"  >>> [GLOBAL {args.mode.upper()} PROBE R{r_idx} {p_key}] {eff_str}", flush=True)
                except Exception as pr_exc:
                    print(f"  [DiLoCo WARN] Local {args.mode.upper()} effort probe failed: {pr_exc}", flush=True)

            if args.mode == "rlvr":
                # Aggregate per-worker metrics_rlvr.json telemetry into global diloco_metrics.json
                w_rlvr: dict[str, Any] = {}
                for w in workers:
                    mp_f = run_dir / f"worker_{w.worker_id}_metrics_rlvr.json"
                    if mp_f.exists():
                        try:
                            w_rlvr[f"w{w.worker_id}"] = json.loads(mp_f.read_text(encoding="utf-8"))
                        except Exception:
                            pass
                if w_rlvr:
                    row["rlvr_workers"] = w_rlvr
                    tot_val = sum(int(m.get("proposed_valid", 0)) for m in w_rlvr.values())
                    tot_acc = sum(int(m.get("frontier_accepted", 0)) for m in w_rlvr.values())
                    tot_buf = sum(int(m.get("curriculum_size", 0)) for m in w_rlvr.values())
                    anc_p = [float(m.get("anchor_pass_rate", 0.0)) for m in w_rlvr.values()]
                    sp_p = [float(m.get("selfplay_pass_rate", 0.0)) for m in w_rlvr.values()]
                    print(
                        f"  >>> [RLVR SELF-PLAY R{r_idx}] prop_valid={tot_val} frontier_acc={tot_acc} "
                        f"buf={tot_buf} anchor_pass={100*sum(anc_p)/len(anc_p):.1f}% sp_pass={100*sum(sp_p)/len(sp_p):.1f}%",
                        flush=True,
                    )

            history.append(row)
            _atomic_write_json({"cfg": cfg_dict, "mu": args.mu, "eta": args.eta, "history": history}, metrics_path)
            _atomic_torch_save(
                {
                    "cfg": cfg_dict,
                    "model": theta_t,
                    "outer_v": outer_v,
                    "round": r_idx,
                    "step": global_step,
                    "global_step": global_step,
                    "tokens_seen": total_tokens_seen,
                    "total_tokens_seen": total_tokens_seen,
                    "best_ppl": best_ppl,
                    "history": history,
                },
                global_ckpt_path,
            )

            if args.export_every_rounds > 0 and (r_idx % args.export_every_rounds == 0 or r_idx == args.rounds):
                mode_tag = f"_{args.mode}" if args.mode != "pretrain" else ""
                export_global_dicernn(
                    theta_t, cfg_dict, run_dir / f"dice_zero_{args.preset}{mode_tag}_round{r_idx}_int8.dicernn", tok_json
                )
    finally:
        cleanup_all_workers()


if __name__ == "__main__":
    main()
