"""
Build the Frontier v3 visual dashboard (results_v3/report.html) from results_v3/metrics.json.
Self-contained, theme-aware CSS variables, fluid <= 728px, fixed pixel SVG heights,
no page background/padding on html/body.
"""

from __future__ import annotations

import html
import json
from pathlib import Path


WIKI_META = {
    "transformer_gqa_rope": ("Transformer (GQA+RoPE)", "var(--chart-6)", "2,3"),
    "deltanet_v2_scalar": ("DeltaNet v2 (Scalar Decay)", "var(--chart-4)", "5,3"),
    "kda_deltanet_dense": ("KDA-DeltaNet (Vec Decay)", "var(--chart-3)", ""),
    "kda_deltanet_moe_mtp": ("KDA + MoE + MTP (Pure RNN)", "var(--chart-1)", ""),
    "frontier_hybrid_moe_mtp": ("Frontier 3:1 Hybrid + MoE + MTP", "var(--chart-2)", ""),
}

ALGO_META = {
    "transformer_gqa_rope": ("Transformer", "GQA+RoPE", "var(--chart-6)"),
    "deltanet_v2_scalar": ("DeltaNet v2", "Scalar γ", "var(--chart-4)"),
    "kda_deltanet": ("KDA-DeltaNet", "Vector γ", "var(--chart-1)"),
    "frontier_hybrid_3_1": ("Hybrid 3:1", "3 KDA+1 GQA", "var(--chart-2)"),
}


def build_v3_arch_svg() -> str:
    return """
<svg viewBox="0 0 680 192" width="100%" height="192" style="display:block">
  <!-- Left Panel: KDA Vector-Decay Block -->
  <rect x="4" y="6" width="332" height="180" rx="8" fill="var(--secondary)" stroke="var(--chart-1)" stroke-width="1.4"/>
  <text x="170" y="24" text-anchor="middle" fill="var(--chart-1)" font-size="11" font-weight="700">KDA-DeltaNet + DeepSeek-MoE Block</text>

  <rect x="16" y="34" width="308" height="23" rx="5" fill="var(--card)" stroke="var(--border)"/>
  <text x="170" y="49" text-anchor="middle" fill="var(--foreground)" font-size="9.3">RMSNorm → Doc-Isolated Conv1d(k=4) + L2 QK-Norm</text>

  <rect x="16" y="63" width="308" height="44" rx="5" fill="var(--card)" stroke="var(--chart-1)" stroke-width="1.3"/>
  <text x="170" y="79" text-anchor="middle" fill="var(--foreground)" font-size="9.6" font-weight="600">Low-Rank Vector Decay + Householder Delta Rule</text>
  <text x="170" y="96" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.0" font-family="var(--font-mono)">S_t = (I−β_t k_t k_tᵀ) Diag(γ_t) S_{t-1} + β_t k_t v_tᵀ</text>

  <rect x="16" y="114" width="149" height="62" rx="5" fill="var(--card)" stroke="var(--chart-3)"/>
  <text x="90" y="131" text-anchor="middle" fill="var(--foreground)" font-size="9.3" font-weight="600">Factored WY Scan</text>
  <text x="90" y="145" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.3">O(T·C) Linear Train</text>
  <text x="90" y="158" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.3">0.00 Cross-Doc Leak</text>
  <text x="90" y="170" text-anchor="middle" fill="var(--chart-3)" font-size="8.2">O(1) State Infer</text>

  <rect x="175" y="114" width="149" height="62" rx="5" fill="var(--card)" stroke="var(--chart-2)"/>
  <text x="249" y="131" text-anchor="middle" fill="var(--foreground)" font-size="9.3" font-weight="600">DeepSeek-Style MoE</text>
  <text x="249" y="145" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.3">1 Shared + Top-2 / 6</text>
  <text x="249" y="158" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.3">Aux-Loss-Free Bias</text>
  <text x="249" y="170" text-anchor="middle" fill="var(--chart-2)" font-size="8.2">1.6M Active / 2.55M Tot</text>

  <!-- Right Panel: Full Stack + MTP -->
  <rect x="348" y="6" width="328" height="180" rx="8" fill="var(--secondary)" stroke="var(--chart-2)" stroke-width="1.4"/>
  <text x="512" y="24" text-anchor="middle" fill="var(--chart-2)" font-size="11" font-weight="700">Frontier 3:1 Hybrid + MTP Speculative Stack</text>

  <rect x="362" y="34" width="300" height="22" rx="5" fill="var(--card)" stroke="var(--chart-1)"/>
  <text x="512" y="49" text-anchor="middle" fill="var(--foreground)" font-size="9.3">Layers 0, 1: KDA Vector-Decay DeltaNet + MoE</text>

  <rect x="362" y="62" width="300" height="25" rx="5" fill="var(--card)" stroke="var(--chart-6)" stroke-width="1.4"/>
  <text x="512" y="78" text-anchor="middle" fill="var(--chart-6)" font-size="9.4" font-weight="700">Layer 2: Doc-Isolated GQA (5:1) + RoPE + QK-Norm</text>

  <rect x="362" y="93" width="300" height="22" rx="5" fill="var(--card)" stroke="var(--chart-1)"/>
  <text x="512" y="108" text-anchor="middle" fill="var(--foreground)" font-size="9.3">Layer 3: KDA Vector-Decay DeltaNet + MoE</text>

  <rect x="362" y="121" width="144" height="55" rx="5" fill="var(--card)" stroke="var(--border)"/>
  <text x="434" y="138" text-anchor="middle" fill="var(--foreground)" font-size="9.3" font-weight="600">Main LM Head</text>
  <text x="434" y="152" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.3">Tied BPE-2048 Softmax</text>
  <text x="434" y="166" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.3">Predicts x_{t+1}</text>

  <rect x="516" y="121" width="146" height="55" rx="5" fill="var(--card)" stroke="var(--chart-5)" stroke-width="1.3"/>
  <text x="589" y="138" text-anchor="middle" fill="var(--chart-5)" font-size="9.3" font-weight="700">MTP t+2 Head</text>
  <text x="589" y="152" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.3">Train: +0.3 L_{t+2}</text>
  <text x="589" y="166" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.3">Infer: Lossless Draft</text>
</svg>
"""


def build_algo_panel(
    algo: dict,
    task: str,
    title: str,
    bars: list[tuple[str, str]],
    order: list[str] | None = None,
    width: int = 218,
    height: int = 200,
) -> str:
    if order is None:
        order = ["transformer_gqa_rope", "deltanet_v2_scalar", "kda_deltanet", "frontier_hybrid_3_1"]
    short = {
        "transformer_gqa_rope": "Transf",
        "kda_positive_only": "KDA+",
        "deltanet_v2_scalar": "Delta",
        "kda_deltanet": "KDA",
        "frontier_hybrid_3_1": "Hyb3:1",
    }
    colors = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)"]
    pad_l, pad_r, pad_t, pad_b = 32, 6, 24, 32
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def sy(v: float) -> float:
        return pad_t + (1.0 - min(max(v, 0.0), 100.0) / 100.0) * ph

    elems = [f'<text x="{width/2:.1f}" y="13" text-anchor="middle" fill="var(--foreground)" font-size="10.0" font-weight="600">{html.escape(title)}</text>']
    for pct in [0, 50, 100]:
        yy = sy(pct)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="1" stroke-dasharray="2,2" opacity="0.6"/>')
        elems.append(f'<text x="{pad_l - 4}" y="{yy + 3:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="8.5" font-family="var(--font-mono)">{pct}%</text>')

    gw = pw / len(order)
    nb = len(bars)
    bw = (gw * 0.78) / nb

    for gi, k in enumerate(order):
        m = algo[task][k]["metrics"]
        gx = pad_l + gi * gw + gw * 0.11
        for bi, (k1, k2) in enumerate(bars):
            val = m[k1][k2] if k2 else m[k1]
            bx = gx + bi * (bw + 1.0)
            by = sy(val)
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.5, pad_t + ph - by):.1f}" rx="2" fill="{colors[bi]}" opacity="0.92"/>')
            if len(order) <= 4 or bi in (0, nb - 1):
                elems.append(f'<text x="{bx + bw/2:.1f}" y="{max(pad_t + 7, by - 2.5):.1f}" text-anchor="middle" fill="var(--foreground)" font-size="7.0" font-family="var(--font-mono)">{val:.0f}</text>')
        cx = pad_l + (gi + 0.5) * gw
        elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 13}" text-anchor="middle" fill="var(--foreground)" font-size="8.3">{short[k]}</text>')

    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_wiki_curves_svg(wiki: dict, width: int = 330, height: int = 215) -> str:
    pad_l, pad_r, pad_t, pad_b = 44, 12, 14, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    names = list(WIKI_META.keys())
    max_step = max(h["step"] for n in names for h in wiki[n]["history"])
    vals = [h["val_bpc"] for n in names for h in wiki[n]["history"] if h["step"] >= 100]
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
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.3">WikiText-2 Step (B=16, T=128)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.3" transform="rotate(-90 11 {pad_t + ph/2:.1f})">Valid BPC (lower=better)</text>')

    for n in names:
        _, color, dash = WIKI_META[n]
        pts = [(sx(h["step"]), sy(h["val_bpc"])) for h in wiki[n]["history"] if h["step"] >= 100]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{da}/>')
        elems.append(f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3" fill="{color}"/>')

    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_wiki_extrap_svg(wiki: dict, width: int = 330, height: int = 215) -> str:
    order = list(WIKI_META.keys())
    short = ["Transf", "Delta v2", "KDA", "KDA+MoE", "Hyb+MoE"]
    lens = ["128", "256", "512"]
    colors = ["var(--chart-1)", "var(--chart-2)", "var(--chart-5)"]
    pad_l, pad_r, pad_t, pad_b = 40, 10, 14, 40
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    vals = [wiki[k]["extrap_bpc"][L] for k in order for L in lens]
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
            v = wiki[k]["extrap_bpc"][L]
            bx = gx + li * (bw + 1.5)
            by = sy(v)
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, pad_t + ph - by):.1f}" rx="2" fill="{colors[li]}" opacity="0.9"/>')
        cx = pad_l + (gi + 0.5) * gw
        elems.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 14}" text-anchor="middle" fill="var(--foreground)" font-size="8.8">{short[gi]}</text>')
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">WikiText-2 BPC: T=128 / 256 / 512</text>')
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_scaling_svg(rows_by_model: dict, x_key: str, y_key: str, x_label: str, y_label: str, width: int = 330, height: int = 210) -> str:
    pad_l, pad_r, pad_t, pad_b = 50, 12, 14, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    names = ["kda_deltanet_moe_mtp", "frontier_hybrid_moe_mtp", "transformer_gqa_rope"]
    xs_vals = [e[x_key] for e in rows_by_model[names[0]]]
    y_vals = [e[y_key] for n in names for e in rows_by_model[n]]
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
        fmt = "0" if yv == 0 else (f"{yv/1000:.1f}k" if y_max >= 2000 else f"{yv:.0f}")
        elems.append(f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="8.8" font-family="var(--font-mono)">{fmt}</text>')
    for idx, T in enumerate(xs_vals):
        t_lbl = f"{T//1024}k" if T >= 2048 else str(T)
        elems.append(f'<text x="{sx(idx):.1f}" y="{height - 14}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.8" font-family="var(--font-mono)">{t_lbl}</text>')
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.3">{html.escape(x_label)}</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.3" transform="rotate(-90 11 {pad_t + ph/2:.1f})">{html.escape(y_label)}</text>')

    for n in names:
        _, color, dash = WIKI_META[n]
        pts = [(sx(i), sy(e[y_key])) for i, e in enumerate(rows_by_model[n])]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{da}/>')
        for x, y in pts:
            elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.7" fill="{color}"/>')

    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def main():
    data = json.loads(Path("results_v3/metrics.json").read_text(encoding="utf-8"))
    algo = data["algo"]
    wiki = data["wiki"]
    scaling = data["scaling"]

    p_mqar = build_algo_panel(algo, "mqar", "Hard MQAR-Edit (8p+4ed)", [("T64", "overall"), ("T128", "overall"), ("T192", "overall")])
    p_parity = build_algo_panel(
        algo,
        "parity",
        "Parity XOR (T=16→64→128)",
        [("T16", ""), ("T64", ""), ("T128", "")],
        order=["transformer_gqa_rope", "kda_positive_only", "deltanet_v2_scalar", "kda_deltanet", "frontier_hybrid_3_1"],
    )
    p_pk = build_algo_panel(algo, "passkey", "Passkey NIAH (Exact 4-dig)", [("T96", "exact_match"), ("T192", "exact_match")])

    wiki_legend = '<div class="legend">' + "".join(
        f'<span class="leg-item"><span class="leg-dot" style="background:{color}"></span>{html.escape(label)} '
        f'<b>(test PPL {wiki[k]["test_ppl"]:.1f} / {wiki[k]["test_bpc"]:.3f} BPC)</b></span>'
        for k, (label, color, _) in WIKI_META.items()
    ) + "</div>"

    scale_legend = '<div class="legend">' + "".join(
        f'<span class="leg-item"><span class="leg-dot" style="background:{WIKI_META[n][1]}"></span>{html.escape(WIKI_META[n][0])} '
        f'<b>({scaling["decode_scaling"][n][-1]["state_kb"]:.0f} KB @ 8k)</b></span>'
        for n in ["kda_deltanet_moe_mtp", "frontier_hybrid_moe_mtp", "transformer_gqa_rope"]
    ) + "</div>"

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
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 8px; font-size: 10.8px; color: var(--muted-foreground); }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .leg-dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .two-col {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  .three-col {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }}
  @media (max-width: 560px) {{ .two-col, .three-col {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="grid">
  <div class="card">
    <h3>1. Frontier v3 Architecture: KDA Vector-Decay DeltaNet + DeepSeek-MoE + MTP + 3:1 Hybrid</h3>
    <p class="sub">Fine-grained channel decay, factored O(T·C) WY scan with 0.00 cross-document leak, aux-loss-free MoE, and lossless MTP speculative drafting.</p>
    {build_v3_arch_svg()}
  </div>

  <div class="card">
    <h3>2. Algorithmic State Tracking, Key Overwrite &amp; Needle-in-a-Haystack Suite</h3>
    <p class="sub">Blue = train length, Teal = 2×/4× extrap, Gold = 3×/8× extrap. KDA+ restricts β∈(0,1) (positive eigenvalues only) vs full β∈(0,2) Householder KDA.</p>
    <div class="three-col">
      <div>{p_mqar}</div>
      <div>{p_parity}</div>
      <div>{p_pk}</div>
    </div>
  </div>

  <div class="card">
    <h3>3. Official WikiText-2 Multi-Document LM (BPE-2048, ~1.6M Active / 2.55M MoE Params)</h3>
    <p class="sub">Trained on 10.8 MB Wikipedia articles with &lt;|eos|&gt; document isolation; evaluated on official valid/test splits and 2×/4× length extrapolation.</p>
    <div class="two-col">
      <div>{build_wiki_curves_svg(wiki)}</div>
      <div>{build_wiki_extrap_svg(wiki)}</div>
    </div>
    {wiki_legend}
  </div>

  <div class="card">
    <h3>4. True O(T) Linear Training (T=128→4k) &amp; Decoding Memory Scaling (T=64→8k)</h3>
    <p class="sub">Left: training fwd+bwd latency per sequence (WY KDA linear vs quadratic attention). Right: decoding state/KV-cache KB per sequence up to 8,192 tokens.</p>
    <div class="two-col">
      <div>{build_scaling_svg(scaling["train_scaling"], "seq_len", "ms_per_step", "Training Seq Len (T)", "Train Fwd+Bwd (ms)")}</div>
      <div>{build_scaling_svg(scaling["decode_scaling"], "context_len", "state_kb", "Decode Context (T)", "State / KV Cache (KB/seq)")}</div>
    </div>
    {scale_legend}
  </div>
</div>
</body>
</html>
"""
    out_path = Path("results_v3/report.html")
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
