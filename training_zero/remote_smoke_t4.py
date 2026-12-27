import os
import subprocess
import sys
import tarfile
from pathlib import Path

os.makedirs("/content/RNN", exist_ok=True)
with tarfile.open("/content/dice_zero_src.tgz", "r:gz") as tf:
    tf.extractall("/content/RNN")
os.chdir("/content/RNN")


def run_stream(cmd):
    print(">>> RUN:", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


print("[Drive Check] /content/drive/MyDrive exists:", os.path.exists("/content/drive/MyDrive"), flush=True)
if os.path.exists("/content/drive/MyDrive"):
    os.makedirs("/content/drive/MyDrive/DiceZero", exist_ok=True)
    print("[Drive Check] Created/verified /content/drive/MyDrive/DiceZero", flush=True)

run_stream([sys.executable, "-m", "pip", "install", "-q", "ninja", "datasets", "tokenizers"])
run_stream([sys.executable, "-u", "training_zero/verify_data_and_smoke.py"])

# End-to-end 4-step pretrain + checkpoint save + resume + INT8 .dicernn export smoke test!
backup_flag = ["--backup-dir", "/content/drive/MyDrive/DiceZero/smoke_test"] if os.path.exists("/content/drive/MyDrive") else []
run_stream([
    sys.executable, "-u", "training_zero/pretrain.py",
    "--preset", "xs_650m", "--stage", "foundation", "--phase", "stable",
    "--steps", "3", "--warmup-steps", "2",
    "--batch-size", "1", "--grad-accum", "2", "--seq-len", "512", "--shard-tokens", "65536",
    "--eval-every", "3", "--save-every", "3", "--log-every", "1",
    "--kernel-backend", "cuda_sram", "--grad-ckpt",
    "--work-dir", "/content/smoke_run",
    *backup_flag,
])
# Now resume from step 3 -> step 5 + export INT8 .dicernn!
run_stream([
    sys.executable, "-u", "training_zero/pretrain.py",
    "--preset", "xs_650m", "--stage", "foundation", "--phase", "stable",
    "--steps", "5", "--warmup-steps", "2",
    "--batch-size", "1", "--grad-accum", "2", "--seq-len", "512", "--shard-tokens", "65536",
    "--eval-every", "5", "--save-every", "5", "--log-every", "1",
    "--kernel-backend", "cuda_sram", "--grad-ckpt",
    "--work-dir", "/content/smoke_run",
    "--export-dicernn",
    *backup_flag,
])
print("[ALL END-TO-END SMOKE CHECKS PASSED!]", flush=True)
