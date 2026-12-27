import os
import subprocess
import sys
import tarfile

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


run_stream(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"])
run_stream([sys.executable, "-m", "pip", "install", "-q", "ninja", "flash-linear-attention"])
run_stream([sys.executable, "-u", "training_zero/bench_colab.py"])
