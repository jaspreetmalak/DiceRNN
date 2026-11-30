"""
Build a self-contained, theme-aware HTML visual dashboard from results_frontier/metrics.json
for inline rendering in T3 Code (fluid <= 728px, CSS custom properties, fixed-height charts,
no background/padding on html/body).
"""

from __future__ import annotations

import html
import json
from pathlib import Path


MODELS_META = {
    "res_gru_v2": ("Res-GRU v2 (RMS+SwiGLU)", "var(--chart-3)", ""),
    "softmax_state_v2": ("Softmax-State v2 (Decay)", "var(--chart-4)", "5,3"),
    "gated_deltanet": ("Gated DeltaNet (WY O(T))", "var(--chart-1)", ""),
    "hybrid_3_1": ("Hybrid 3:1 (3 Delta + 1 GQA)", "var(--chart-2)", ""),
    "transformer_gqa_rope": ("Transformer (GQA+RoPE)", "var(--chart-6)", "2,3"),
}


def build_frontier_arch_svg() -> str:
    return """
<svg viewBox="0 0 680 185" width="100%" height="185" style="display:block">
  <defs>
    <marker id="fa" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0,1 L9,5 L0,9 z" fill="var(--muted-foreground)"/>
    </marker>
    <marker id="fb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0,1 L9,5 L0,9 z" fill="var(--chart-1)"/>
    </marker>
  </defs>

  <!-- Left: Gated DeltaNet Block -->
  <rect x="4" y="6" width="350" height="172" rx="8" fill="var(--secondary)" stroke="var(--chart-1)" stroke-width="1.4"/>
  <text x="179" y="24" text-anchor="middle" fill="var(--chart-1)" font-size="11" font-weight="700">Gated DeltaNet Block (O(T·C) Train / O(1) Infer)</text>

  <rect x="18" y="34" width="322" height="24" rx="5" fill="var(--card)" stroke="var(--border)"/>
  <text x="179" y="50" text-anchor="middle" fill="var(--foreground)" font-size="9.8">RMSNorm → Q,K,V Proj → Causal Conv1d(k=4) + SiLU</text>
  <line x1="179" y1="58" x2="179" y2="68" stroke="var(--chart-1)" marker-end="url(#fb)"/>

  <rect x="18" y="70" width="322" height="44" rx="5" fill="var(--card)" stroke="var(--chart-1)" stroke-width="1.3"/>
  <text x="179" y="86" text-anchor="middle" fill="var(--foreground)" font-size="10" font-weight="600">L2 QK-Norm + Gated Delta-Rule State Update</text>
  <text x="179" y="103" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.1" font-family="var(--font-mono)">S_t = γ_t S_{t-1}(I − β_t k_t k_tᵀ) + β_t k_t v_tᵀ  (β ∈ (0,2))</text>
  <line x1="179" y1="114" x2="179" y2="124" stroke="var(--chart-1)" marker-end="url(#fb)"/>

  <rect x="18" y="126" width="156" height="40" rx="5" fill="var(--card)" stroke="var(--chart-2)"/>
  <text x="96" y="143" text-anchor="middle" fill="var(--foreground)" font-size="9.5" font-weight="600">Chunkwise WY Scan</text>
  <text x="96" y="157" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.6">(I+M)⁻¹ triangular solve</text>

  <rect x="184" y="126" width="156" height="40" rx="5" fill="var(--card)" stroke="var(--chart-3)"/>
  <text x="262" y="143" text-anchor="middle" fill="var(--foreground)" font-size="9.5" font-weight="600">SiLU Gate + SwiGLU</text>
  <text x="262" y="157" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.6">RMSNorm Residual Stream</text>

  <!-- Right: 3:1 Hybrid Stack -->
  <rect x="366" y="6" width="310" height="172" rx="8" fill="var(--secondary)" stroke="var(--chart-2)" stroke-width="1.4"/>
  <text x="521" y="24" text-anchor="middle" fill="var(--chart-2)" font-size="11" font-weight="700">Frontier 3:1 Hybrid Stack (BPE-512)</text>

  <rect x="384" y="34" width="274" height="22" rx="5" fill="var(--card)" stroke="var(--chart-1)"/>
  <text x="521" y="49" text-anchor="middle" fill="var(--foreground)" font-size="9.8">Layer 0: Gated DeltaNet (O(1) State)</text>
  <rect x="384" y="62" width="274" height="22" rx="5" fill="var(--card)" stroke="var(--chart-1)"/>
  <text x="521" y="77" text-anchor="middle" fill="var(--foreground)" font-size="9.8">Layer 1: Gated DeltaNet (O(1) State)</text>
  <rect x="384" y="90" width="274" height="26" rx="5" fill="var(--card)" stroke="var(--chart-6)" stroke-width="1.5"/>
  <text x="521" y="107" text-anchor="middle" fill="var(--chart-6)" font-size="9.8" font-weight="700">Layer 2: GQA + RoPE + QK-Norm Attention (2 KV Heads)</text>
  <rect x="384" y="122" width="274" height="22" rx="5" fill="var(--card)" stroke="var(--chart-1)"/>
  <text x="521" y="137" text-anchor="middle" fill="var(--foreground)" font-size="9.8">Layer 3: Gated DeltaNet (O(1) State)</text>
  <rect x="384" y="150" width="274" height="20" rx="5" fill="var(--card)" stroke="var(--border)"/>
  <text x="521" y="164" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">RMSNorm → Tied BPE Softmax (Min-p + Rep Penalty)</text>
</svg>
"""


def build_mqar_svg(mqar: dict, width: int = 680, height: int = 245) -> str:
    order = ["res_gru_v2", "softmax_state_v2", "gated_deltanet", "hybrid_3_1", "transformer_gqa_rope"]
    short_names = {
        "res_gru_v2": ("Res-GRU v2", "1D Vector"),
        "softmax_state_v2": ("Softmax-State v2", "Additive Decay"),
        "gated_deltanet": ("Gated DeltaNet", "Delta Erasure"),
        "hybrid_3_1": ("Hybrid 3:1", "3 Delta + 1 GQA"),
        "transformer_gqa_rope": ("Transformer", "4× GQA+RoPE"),
    }
    pad_l, pad_r, pad_t, pad_b = 44, 14, 18, 54
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def sy(pct: float) -> float:
        return pad_t + (1.0 - min(max(pct, 0.0), 100.0) / 100.0) * ph

    elems = []
    for pct in [0, 25, 50, 75, 100]:
        yy = sy(pct)
        elems.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>'
        )
        elems.append(
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" '
            f'font-size="9.5" font-family="var(--font-mono)">{pct}%</text>'
        )

    bar_colors = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--destructive)"]
    gw = pw / len(order)
    bw = gw * 0.17

    for gi, key in enumerate(order):
        r = mqar[key]
        vals = [
            r["eval_64"]["orig_acc"],
            r["eval_64"]["edited_acc"],
            r["extrap_128"]["overall_acc"],
            r["eval_64"]["stale_err"],
        ]
        gx = pad_l + gi * gw + gw * 0.12
        for bi, v in enumerate(vals):
            bx = gx + bi * (bw + 2.5)
            by = sy(v)
            bh = (pad_t + ph) - by
            elems.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.5, bh):.1f}" '
                f'rx="2.5" fill="{bar_colors[bi]}" opacity="0.92"/>'
            )
            lbl = f"{v:.1f}" if v < 1.0 else f"{v:.0f}"
            elems.append(
                f'<text x="{bx + bw/2:.1f}" y="{by - 3:.1f}" text-anchor="middle" '
                f'fill="var(--foreground)" font-size="8.2" font-family="var(--font-mono)">{lbl}</text>'
            )
        cx = pad_l + (gi + 0.5) * gw
        l1, l2 = short_names[key]
        elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" fill="var(--foreground)" font-size="10" font-weight="600">{html.escape(l1)}</text>')
        elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 29}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">{html.escape(l2)}</text>')

    svg = f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'
    legend = (
        '<div class="legend">'
        f'<span class="leg-item"><span class="leg-dot" style="background:{bar_colors[0]}"></span>Original Key Acc (T=48)</span>'
        f'<span class="leg-item"><span class="leg-dot" style="background:{bar_colors[1]}"></span>Overwritten Key Acc (T=48)</span>'
        f'<span class="leg-item"><span class="leg-dot" style="background:{bar_colors[2]}"></span>2× Length Extrap Acc (T=96)</span>'
        f'<span class="leg-item"><span class="leg-dot" style="background:{bar_colors[3]}"></span>Stale-Value Error (lower=better)</span>'
        '</div>'
    )
    return svg + legend


def build_bpe_curves_svg(bpe_lm: dict, width: int = 330, height: int = 215) -> str:
    pad_l, pad_r, pad_t, pad_b = 44, 12, 14, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    names = list(MODELS_META.keys())
    max_step = max(h["step"] for n in names for h in bpe_lm[n]["history"])
    vals = [h["val_bpc"] for n in names for h in bpe_lm[n]["history"] if h["step"] >= 50]
    y_min = max(1.0, int(min(vals) * 10) / 10.0 - 0.1)
    y_max = (int(max(vals) * 10) + 1) / 10.0 + 0.05

    def sx(st: float) -> float:
        return pad_l + (st / max_step) * pw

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
        st = int(round(max_step * frac))
        elems.append(f'<text x="{sx(st):.1f}" y="{height - 14}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{st}</text>')
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">BPE Training Step (T=128)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5" transform="rotate(-90 11 {pad_t + ph/2:.1f})">Val BPC (lower=better)</text>')

    for n in names:
        _, color, dash = MODELS_META[n]
        pts = [(sx(h["step"]), sy(h["val_bpc"])) for h in bpe_lm[n]["history"] if h["step"] >= 50]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{da}/>')
        elems.append(f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3" fill="{color}"/>')

    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_bpe_extrap_svg(bpe_lm: dict, width: int = 330, height: int = 215) -> str:
    order = ["res_gru_v2", "softmax_state_v2", "gated_deltanet", "hybrid_3_1", "transformer_gqa_rope"]
    short = ["GRU v2", "SoftSt", "Delta", "Hyb 3:1", "Transf"]
    lens = ["128", "256", "512"]
    colors = ["var(--chart-1)", "var(--chart-2)", "var(--chart-5)"]
    pad_l, pad_r, pad_t, pad_b = 40, 10, 14, 40
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    vals = [bpe_lm[k]["extrap_bpc"][L] for k in order for L in lens]
    y_min = max(1.0, int(min(vals) * 10) / 10.0 - 0.1)
    y_max = (int(max(vals) * 10) + 1) / 10.0 + 0.1

    def sy(v: float) -> float:
        c = min(max(v, y_min), y_max)
        return pad_t + (1.0 - (c - y_min) / max(1e-6, y_max - y_min)) * ph

    elems = []
    for i in range(5):
        yv = y_min + (y_max - y_min) * i / 4
        yy = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>')
        elems.append(f'<text x="{pad_l - 5}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{yv:.2f}</text>')

    gw = pw / len(order)
    bw = gw * 0.23
    for gi, k in enumerate(order):
        gx = pad_l + gi * gw + gw * 0.14
        for li, L in enumerate(lens):
            v = bpe_lm[k]["extrap_bpc"][L]
            bx = gx + li * (bw + 1.5)
            by = sy(v)
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, pad_t + ph - by):.1f}" rx="2" fill="{colors[li]}" opacity="0.9"/>')
        cx = pad_l + (gi + 0.5) * gw
        elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 14}" text-anchor="middle" fill="var(--foreground)" font-size="9.2">{short[gi]}</text>')
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">BPC Extrapolation: T=128 / 256 / 512</text>')
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_scaling_svg(scaling: dict, metric_key: str, y_label: str, width: int = 330, height: int = 210) -> str:
    pad_l, pad_r, pad_t, pad_b = 48, 12, 14, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    names = list(MODELS_META.keys())
    xs_vals = [e["context_len"] for e in scaling[names[0]]]
    y_vals = [e[metric_key] for n in names for e in scaling[n]]
    raw_max = max(y_vals)
    y_max = (int(raw_max / 1000) + 1) * 1000.0 if raw_max > 1000 else max(1.0, raw_max * 1.15)

    def sx(idx: int) -> float:
        return pad_l + (idx / max(1, len(xs_vals) - 1)) * pw

    def sy(v: float) -> float:
        return pad_t + (1.0 - v / max(1e-6, y_max)) * ph

    elems = []
    for i in range(5):
        yv = y_max * i / 4
        yy = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>')
        fmt = "0" if yv == 0 else (f"{yv/1000:.1f}k" if y_max >= 2000 else f"{yv:.1f}")
        elems.append(f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="9" font-family="var(--font-mono)">{fmt}</text>')
    for idx, T in enumerate(xs_vals):
        elems.append(f'<text x="{sx(idx):.1f}" y="{height - 14}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.8" font-family="var(--font-mono)">{T}</text>')
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">Context Length (tokens)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5" transform="rotate(-90 11 {pad_t + ph/2:.1f})">{html.escape(y_label)}</text>')

    for n in names:
        _, color, dash = MODELS_META[n]
        pts = [(sx(i), sy(e[metric_key])) for i, e in enumerate(scaling[n])]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{da}/>')
        for x, y in pts:
            elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{color}"/>')

    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def main():
    data = json.loads(Path("results_frontier/metrics.json").read_text(encoding="utf-8"))
    mqar = data["mqar"]
    bpe_lm = data["bpe_lm"]
    scaling = data["scaling"]

    bpe_legend = '<div class="legend">' + "".join(
        f'<span class="leg-item"><span class="leg-dot" style="background:{color}"></span>{html.escape(label)} <b>({bpe_lm[k]["val_bpc"]:.3f} BPC)</b></span>'
        for k, (label, color, _) in MODELS_META.items()
    ) + "</div>"

    scale_legend = '<div class="legend">' + "".join(
        f'<span class="leg-item"><span class="leg-dot" style="background:{color}"></span>{html.escape(label)} <b>({scaling[k][-1]["state_kb"]:.0f} KB @ 4k)</b></span>'
        for k, (label, color, _) in MODELS_META.items()
    ) + "</div>"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    color: var(--foreground);
    font-family: var(--font-sans);
    font-size: 13px;
    line-height: 1.45;
  }}
  .grid {{ display: flex; flex-direction: column; gap: 14px; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
  }}
  .card h3 {{ margin: 0 0 4px 0; font-size: 13.5px; font-weight: 600; }}
  .sub {{ margin: 0 0 10px 0; font-size: 11.5px; color: var(--muted-foreground); }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    margin-top: 8px;
    font-size: 11px;
    color: var(--muted-foreground);
  }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .leg-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .two-col {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 540px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="grid">
  <div class="card">
    <h3>1. Frontier v2 Architecture: Gated DeltaNet (WY Scan) &amp; 3:1 Hybrid</h3>
    <p class="sub">Upgrading additive decay to in-place Householder delta erasure + Conv1d(k=4) + RMSNorm + SwiGLU + 3:1 GQA-RoPE hybridization.</p>
    {build_frontier_arch_svg()}
  </div>

  <div class="card">
    <h3>2. Associative Recall &amp; In-Place Key Overwrite (MQAR-Edit)</h3>
    <p class="sub">6 random key-value bindings + 3 in-place overwrites + filler tokens (chance = 6.25%). Directly tests delta erasure vs. additive decay blending.</p>
    {build_mqar_svg(mqar)}
  </div>

  <div class="card">
    <h3>3. BPE Subword Language Modeling &amp; Length Extrapolation (Tiny Shakespeare, Vocab=512)</h3>
    <p class="sub">Normalized Bits-Per-Character (BPC, lower is better) at T=128 (~250 chars) and 2×/4× length extrapolation without retraining.</p>
    <div class="two-col">
      <div>{build_bpe_curves_svg(bpe_lm)}</div>
      <div>{build_bpe_extrap_svg(bpe_lm)}</div>
    </div>
    {bpe_legend}
  </div>

  <div class="card">
    <h3>4. Decoding Scaling: Pure O(1) DeltaNet vs. 3:1 Hybrid vs. GQA Transformer (T = 64 → 4096)</h3>
    <p class="sub">Per-step CPU latency (batch=8) and state/KV-cache memory per sequence. Hybrid 3:1 cuts GQA KV cache by 4× (8× vs MHA).</p>
    <div class="two-col">
      <div>{build_scaling_svg(scaling, "ms_per_step", "Latency (ms/step, B=8)")}</div>
      <div>{build_scaling_svg(scaling, "state_kb", "State / KV Cache (KB/seq)")}</div>
    </div>
    {scale_legend}
  </div>
</div>
</body>
</html>
"""
    out_path = Path("results_frontier/report.html")
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
