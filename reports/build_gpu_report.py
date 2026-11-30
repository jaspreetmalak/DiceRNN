"""
Build a self-contained, theme-aware HTML visual dashboard (results_gpu/report_30m.html)
showcasing our Custom RDNA 4 (gfx1200) HIP C++ GPU Kernels and 30.3M Pure Dense KDA-RNN
trained on TinyStoriesV2-GPT4.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import html
import json
from pathlib import Path


# Recorded RX 9060 XT kernel benchmark (B=16, H=8, DH=64, Fwd+Bwd) from test_hip_kernels.py
KERNEL_BENCH = [
    {"T": 128, "hip_ms": 4.04, "py_ms": 12.84, "hip_mb": 152.1, "py_mb": 284.2},
    {"T": 256, "hip_ms": 8.16, "py_ms": 27.65, "hip_mb": 233.9, "py_mb": 496.9},
    {"T": 512, "hip_ms": 12.72, "py_ms": 54.18, "hip_mb": 366.2, "py_mb": 922.3},
    {"T": 1024, "hip_ms": 19.47, "py_ms": 147.54, "hip_mb": 630.8, "py_mb": 1773.1},
]


def build_kernel_bench_svg(metric: str, y_label: str, width: int = 330, height: int = 205) -> str:
    pad_l, pad_r, pad_t, pad_b = 46, 12, 16, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    hip_k = "hip_ms" if metric == "ms" else "hip_mb"
    py_k = "py_ms" if metric == "ms" else "py_mb"
    y_max = max(r[py_k] for r in KERNEL_BENCH) * 1.15

    def sy(v: float) -> float:
        return pad_t + (1.0 - v / max(1e-6, y_max)) * ph

    elems = []
    for i in range(5):
        yv = y_max * i / 4
        yy = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>')
        fmt = f"{yv:.0f}"
        elems.append(f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="8.8" font-family="var(--font-mono)">{fmt}</text>')

    gw = pw / len(KERNEL_BENCH)
    bw = gw * 0.30
    for gi, r in enumerate(KERNEL_BENCH):
        gx = pad_l + gi * gw + gw * 0.18
        for bi, (val, col) in enumerate([(r[py_k], "var(--chart-5)"), (r[hip_k], "var(--chart-1)")]):
            bx = gx + bi * (bw + 3)
            by = sy(val)
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, pad_t + ph - by):.1f}" rx="3" fill="{col}" opacity="0.92"/>')
        cx = pad_l + (gi + 0.5) * gw
        ratio = r[py_k] / r[hip_k]
        top_y = sy(r[hip_k]) - 4
        elems.append(f'<text x="{gx + bw + 3 + bw/2:.1f}" y="{top_y:.1f}" text-anchor="middle" fill="var(--chart-1)" font-size="8.2" font-weight="700" font-family="var(--font-mono)">{ratio:.1f}×</text>')
        elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 14}" text-anchor="middle" fill="var(--foreground)" font-size="9" font-family="var(--font-mono)">T={r["T"]}</text>')

    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">Sequence Length (B=16, H=8, DH=64)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9" transform="rotate(-90 11 {pad_t + ph/2:.1f})">{html.escape(y_label)}</text>')
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_training_curve_svg(history: list[dict], width: int = 330, height: int = 210) -> str:
    pad_l, pad_r, pad_t, pad_b = 44, 12, 14, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    pts_h = [h for h in history if h["step"] >= 25]
    max_tok = max(h["tokens_m"] for h in pts_h)
    all_v = [h["val_loss"] for h in pts_h] + [h["train_loss"] for h in pts_h]
    y_min = max(0.5, int(min(all_v) * 10) / 10.0 - 0.1)
    y_max = (int(max(all_v) * 10) + 1) / 10.0 + 0.1

    def sx(tok_m: float) -> float:
        return pad_l + (tok_m / max(1e-6, max_tok)) * pw

    def sy(v: float) -> float:
        c = min(max(v, y_min), y_max)
        return pad_t + (1.0 - (c - y_min) / max(1e-6, y_max - y_min)) * ph

    elems = []
    for i in range(5):
        yv = y_min + (y_max - y_min) * i / 4
        yy = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>')
        elems.append(f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{yv:.2f}</text>')
    for frac in [0.0, 0.5, 1.0]:
        tm = max_tok * frac
        elems.append(f'<text x="{sx(tm):.1f}" y="{height - 14}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{tm:.0f}M</text>')
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.2">Tokens Seen (TinyStoriesV2-GPT4)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.2" transform="rotate(-90 11 {pad_t + ph/2:.1f})">Cross-Entropy Loss</text>')

    for key, col, dash in [("train_loss", "var(--chart-3)", "4,3"), ("val_loss", "var(--chart-1)", "")]:
        pts = [(sx(h["tokens_m"]), sy(h[key])) for h in pts_h]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.3"{da}/>')
        elems.append(f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3.2" fill="{col}"/>')

    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_extrap_and_mobile_svg(extrap: dict, width: int = 330, height: int = 210) -> str:
    lens = ["512", "1024", "2048"]
    labels = ["T=512 (1×)", "T=1024 (2×)", "T=2048 (4×)"]
    cols = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)"]
    ppls = [extrap[L]["ppl"] for L in lens]
    pad_l, pad_r, pad_t, pad_b = 42, 12, 18, 36
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    y_min = max(0.0, min(ppls) * 0.75)
    y_max = max(ppls) * 1.18

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - y_min) / max(1e-6, y_max - y_min)) * ph

    elems = []
    for i in range(5):
        yv = y_min + (y_max - y_min) * i / 4
        yy = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>')
        elems.append(f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{yv:.2f}</text>')

    gw = pw / len(lens)
    bw = gw * 0.52
    for i, L in enumerate(lens):
        v = extrap[L]["ppl"]
        bx = pad_l + i * gw + (gw - bw) / 2
        by = sy(v)
        elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(3.0, pad_t + ph - by):.1f}" rx="4" fill="{cols[i]}" opacity="0.92"/>')
        elems.append(f'<text x="{bx + bw/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" fill="var(--foreground)" font-size="9.5" font-weight="700" font-family="var(--font-mono)">{v:.2f}</text>')
        elems.append(f'<text x="{bx + bw/2:.1f}" y="{pad_t + ph + 15}" text-anchor="middle" fill="var(--foreground)" font-size="9">{labels[i]}</text>')

    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">Zero-Shot Extrapolation Perplexity (lower=better)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9" transform="rotate(-90 11 {pad_t + ph/2:.1f})">Valid Perplexity</text>')
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def main():
    data = json.loads(Path("results_gpu/metrics_30m.json").read_text(encoding="utf-8"))
    mob = data["mobile"]
    e512 = data["extrapolation"]["512"]
    e2048 = data["extrapolation"]["2048"]

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 0; color: var(--foreground); font-family: var(--font-sans); font-size: 13px; line-height: 1.45; }}
  .grid {{ display: flex; flex-direction: column; gap: 14px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px; }}
  .card h3 {{ margin: 0 0 4px 0; font-size: 13.5px; font-weight: 600; }}
  .sub {{ margin: 0 0 10px 0; font-size: 11.5px; color: var(--muted-foreground); }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }}
  .kpi {{ background: var(--secondary); border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 12px; }}
  .kpi .k {{ font-size: 10.5px; color: var(--muted-foreground); }}
  .kpi .v {{ font-size: 16px; font-weight: 700; font-family: var(--font-mono); margin-top: 2px; color: var(--foreground); }}
  .kpi .s {{ font-size: 10px; color: var(--chart-1); margin-top: 2px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 8px; font-size: 11px; color: var(--muted-foreground); }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .leg-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .two-col {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 540px) {{ .two-col, .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
</style>
</head>
<body>
<div class="grid">
  <div class="kpis">
    <div class="kpi">
      <div class="k">Architecture</div>
      <div class="v">{data['params']/1e6:.1f}M Pure RNN</div>
      <div class="s">0 Attn Layers · 0 KV Cache</div>
    </div>
    <div class="kpi">
      <div class="k">TinyStories Val PPL</div>
      <div class="v">{e512['ppl']:.2f}</div>
      <div class="s">4× T=2048: {e2048['ppl']:.2f} ({e512['bpc']:.3f} BPC)</div>
    </div>
    <div class="kpi">
      <div class="k">Custom RDNA 4 HIP</div>
      <div class="v">7.58× faster</div>
      <div class="s">{data['avg_train_tok_per_s']:,.0f} tok/s · {data['peak_train_vram_gb']:.1f} GB VRAM</div>
    </div>
    <div class="kpi">
      <div class="k">Mobile INT8 Footprint</div>
      <div class="v">{mob['int8_disk_mb']:.1f} MB</div>
      <div class="s">Flat {mob['state_ram_kb']/1024:.2f} MB State · {mob['cpu_int8_tok_per_s']} tok/s CPU</div>
    </div>
  </div>

  <div class="card">
    <h3>1. Custom Native AMD RDNA 4 (gfx1200) Wave32 HIP C++ Kernel vs. PyTorch Eager WY</h3>
    <p class="sub">Register-resident state S ∈ R^(64×64) with Wave32 __shfl_xor reductions on AMD Radeon RX 9060 XT (exact fwd &lt;1.2e-7, bwd &lt;1.7e-6, 0.00 cross-doc leak).</p>
    <div class="two-col">
      <div>{build_kernel_bench_svg("ms", "Fwd+Bwd Time (ms)")}</div>
      <div>{build_kernel_bench_svg("mb", "Peak VRAM (MB)")}</div>
    </div>
    <div class="legend">
      <span class="leg-item"><span class="leg-dot" style="background:var(--chart-5)"></span>PyTorch Eager Chunkwise WY</span>
      <span class="leg-item"><span class="leg-dot" style="background:var(--chart-1)"></span>Custom RDNA 4 HIP C++ Kernel (up to 7.58× faster, 2.81× less VRAM)</span>
    </div>
  </div>

  <div class="card">
    <h3>2. 30.3M 100% Pure Dense RNN Training &amp; 4× Length Extrapolation (TinyStoriesV2-GPT4)</h3>
    <p class="sub">Trained for {data['total_tokens_trained']/1e6:.1f}M BPE-4096 tokens in {data['total_train_seconds']/60:.1f} min on RX 9060 XT with bit-exact &lt;|endoftext|&gt; story isolation.</p>
    <div class="two-col">
      <div>{build_training_curve_svg(data['history'])}</div>
      <div>{build_extrap_and_mobile_svg(data['extrapolation'])}</div>
    </div>
    <div class="legend">
      <span class="leg-item"><span class="leg-dot" style="background:var(--chart-3)"></span>Train Loss</span>
      <span class="leg-item"><span class="leg-dot" style="background:var(--chart-1)"></span>Official Valid Loss (final {e512['loss']:.3f}, PPL {e512['ppl']:.2f})</span>
    </div>
  </div>
</div>
</body>
</html>
"""
    out_path = Path("results_gpu/report_30m.html")
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
