"""
Build a self-contained, theme-aware HTML visual dashboard (results_pure_frontier/report.html)
comparing all 100% Pure From-Scratch Frontier RNN Architectures trained & verified on
AMD Radeon RX 9060 XT (RDNA 4, gfx1200) with 6 Custom Native HIP C++ GPU Kernels.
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
import math
from pathlib import Path


ALL_ARCH_ORDER = ["kda", "gendelta_vfirst", "titans_momentum", "ttt_mlp", "titans_ttt_mlp"]
ARCH_SHORT = {
    "kda": "KDA",
    "gendelta_vfirst": "GenDelta+v0",
    "titans_momentum": "Titans-Mom",
    "ttt_mlp": "TTT-MLP",
    "titans_ttt_mlp": "Titans-TTT",
}
ARCH_FULL = {
    "kda": "KDA-DeltaNet (Base)",
    "gendelta_vfirst": "GenDelta + v_first",
    "titans_momentum": "Titans Momentum + v_first",
    "ttt_mlp": "TTT-MLP + v_first",
    "titans_ttt_mlp": "Titans-TTT-MLP (Unified)",
}
ARCH_COLOR = {
    "kda": "var(--chart-5)",
    "gendelta_vfirst": "var(--chart-4)",
    "titans_momentum": "var(--chart-2)",
    "ttt_mlp": "var(--chart-3)",
    "titans_ttt_mlp": "var(--chart-1)",
}

# Measured RX 9060 XT benchmark from test_ttt_mlp_hip.py (B=16, H=6, DH=64, C=32, Fwd+Bwd)
TTT_KERNEL_BENCH = [
    {"T": 256, "py_ms": 70.30, "hip_ms": 38.75, "py_mb": 363.4, "hip_mb": 195.4},
    {"T": 512, "py_ms": 133.79, "hip_ms": 86.58, "py_mb": 649.6, "hip_mb": 310.3},
    {"T": 1024, "py_ms": 279.38, "hip_ms": 123.91, "py_mb": 1215.7, "hip_mb": 539.0},
]


def build_grouped_bar_svg(
    groups: list[tuple[str, list[tuple[str, float, str]]]],
    y_label: str,
    x_caption: str,
    y_min: float = 0.0,
    y_max: float = 114.0,
    y_ticks: list[float] | None = None,
    fmt: str = "{:.1f}",
    val_font: float = 6.0,
    width: int = 330,
    height: int = 215,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 38, 6, 20, 36
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def sy(v: float) -> float:
        c = min(max(v, y_min), y_max)
        return pad_t + (1.0 - (c - y_min) / max(1e-6, y_max - y_min)) * ph

    elems = []
    ticks = y_ticks if y_ticks is not None else [y_min + (y_max - y_min) * i / 4 for i in range(5)]
    for yv in ticks:
        yy = sy(yv)
        elems.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>'
        )
        lbl = f"{yv:.0f}" if y_max >= 20 else f"{yv:.2f}"
        elems.append(
            f'<text x="{pad_l - 5}" y="{yy + 3.2:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.4" font-family="var(--font-mono)">{lbl}</text>'
        )

    n_g = len(groups)
    gw = pw / max(1, n_g)
    for gi, (g_name, bars) in enumerate(groups):
        nb = len(bars)
        inner_w = gw * 0.88
        gap = 2.5 if nb >= 5 else 3.5
        bw = (inner_w - gap * (nb - 1)) / max(1, nb)
        gx = pad_l + gi * gw + (gw - inner_w) / 2.0
        for bi, (_, val, col) in enumerate(bars):
            bx = gx + bi * (bw + gap)
            by = sy(val)
            bh = max(2.0, pad_t + ph - by)
            elems.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'rx="2" fill="{col}" opacity="0.93"/>'
            )
            stagger = 0.0 if (bi % 2 == 0) else 7.2
            txt_y = max(pad_t - 4.0, by - 2.8 - stagger)
            txt = "100" if (y_max > 50 and val >= 99.95) else fmt.format(val)
            elems.append(
                f'<text x="{bx + bw/2:.1f}" y="{txt_y:.1f}" text-anchor="middle" '
                f'fill="var(--foreground)" font-size="{val_font:.1f}" font-weight="700" font-family="var(--font-mono)">'
                f'{txt}</text>'
            )
        cx = pad_l + (gi + 0.5) * gw
        elems.append(
            f'<text x="{cx:.1f}" y="{pad_t + ph + 14}" text-anchor="middle" '
            f'fill="var(--foreground)" font-size="8.4">{html.escape(g_name)}</text>'
        )

    elems.append(
        f'<text x="{pad_l + pw/2:.1f}" y="{height - 3}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.5">{html.escape(x_caption)}</text>'
    )
    elems.append(
        f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.5" transform="rotate(-90 11 {pad_t + ph/2:.1f})">'
        f'{html.escape(y_label)}</text>'
    )
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_lm_curves_svg(models: dict, arch_order: list[str], width: int = 330, height: int = 215) -> str:
    pad_l, pad_r, pad_t, pad_b = 40, 10, 16, 36
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_tok = [h["tokens_m"] for n in arch_order for h in models[n]["history"]]
    all_val = [h["val_loss"] for n in arch_order for h in models[n]["history"]]
    min_tok, max_tok = min(all_tok), max(all_tok)
    y_min = math.floor(min(all_val) * 20) / 20.0 - 0.05
    y_max = math.ceil(max(all_val) * 20) / 20.0 + 0.05

    def sx(tm: float) -> float:
        return pad_l + ((tm - min_tok) / max(1e-6, max_tok - min_tok)) * pw

    def sy(v: float) -> float:
        c = min(max(v, y_min), y_max)
        return pad_t + (1.0 - (c - y_min) / max(1e-6, y_max - y_min)) * ph

    elems = []
    for i in range(5):
        yv = y_min + (y_max - y_min) * i / 4
        yy = sy(yv)
        elems.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>'
        )
        elems.append(
            f'<text x="{pad_l - 6}" y="{yy + 3.2:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.4" font-family="var(--font-mono)">{yv:.2f}</text>'
        )
    for frac in [0.0, 0.5, 1.0]:
        tm = min_tok + (max_tok - min_tok) * frac
        elems.append(
            f'<text x="{sx(tm):.1f}" y="{height - 15}" text-anchor="middle" '
            f'fill="var(--muted-foreground)" font-size="8.4" font-family="var(--font-mono)">{tm:.1f}M</text>'
        )

    for name in arch_order:
        hist = models[name]["history"]
        col = ARCH_COLOR[name]
        pts = [(sx(h["tokens_m"]), sy(h["val_loss"])) for h in hist]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        sw = "2.7" if name == "titans_ttt_mlp" else ("2.0" if name == "kda" else "2.2")
        da = ' stroke-dasharray="4,3"' if name == "kda" else ""
        elems.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        elems.append(f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3.2" fill="{col}"/>')

    elems.append(
        f'<text x="{pad_l + pw/2:.1f}" y="{height - 3}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.5">Tokens Seen (TinyStoriesV2-GPT4, 14.11M Params)</text>'
    )
    elems.append(
        f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" '
        f'fill="var(--muted-foreground)" font-size="8.5" transform="rotate(-90 11 {pad_t + ph/2:.1f})">'
        f'Validation Loss (lower=better)</text>'
    )
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_ttt_kernel_svg(metric: str, y_label: str, width: int = 330, height: int = 190) -> str:
    pad_l, pad_r, pad_t, pad_b = 44, 10, 18, 34
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    py_k, hip_k = ("py_ms", "hip_ms") if metric == "ms" else ("py_mb", "hip_mb")
    y_max = max(r[py_k] for r in TTT_KERNEL_BENCH) * 1.18

    def sy(v: float) -> float:
        return pad_t + (1.0 - v / max(1e-6, y_max)) * ph

    elems = []
    for i in range(5):
        yv = y_max * i / 4
        yy = sy(yv)
        elems.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>'
        )
        elems.append(
            f'<text x="{pad_l - 6}" y="{yy + 3.2:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground)" font-size="8.4" font-family="var(--font-mono)">{yv:.0f}</text>'
        )

    gw = pw / len(TTT_KERNEL_BENCH)
    bw = gw * 0.30
    for gi, r in enumerate(TTT_KERNEL_BENCH):
        gx = pad_l + gi * gw + gw * 0.18
        for bi, (val, col) in enumerate([(r[py_k], "var(--chart-5)"), (r[hip_k], "var(--chart-1)")]):
            bx = gx + bi * (bw + 4)
            by = sy(val)
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, pad_t + ph - by):.1f}" rx="3" fill="{col}" opacity="0.93"/>')
        ratio = r[py_k] / r[hip_k]
        elems.append(
            f'<text x="{gx + bw + 4 + bw/2:.1f}" y="{sy(r[hip_k]) - 4:.1f}" text-anchor="middle" '
            f'fill="var(--chart-1)" font-size="8.2" font-weight="700" font-family="var(--font-mono)">{ratio:.2f}×</text>'
        )
        elems.append(
            f'<text x="{pad_l + (gi + 0.5) * gw:.1f}" y="{pad_t + ph + 14}" text-anchor="middle" '
            f'fill="var(--foreground)" font-size="8.6" font-family="var(--font-mono)">T={r["T"]}</text>'
        )
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 3}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.5">Sequence Length (B=16, H=6, DH=64, C=32)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.5" transform="rotate(-90 11 {pad_t + ph/2:.1f})">{html.escape(y_label)}</text>')
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_flagship_30m_section() -> str:
    f_path = Path("results_pure_frontier/flagship_30m_metrics.json")
    k_path = Path("results_gpu/metrics_30m.json")
    if not (f_path.exists() and k_path.exists()):
        return ""
    f30 = json.loads(f_path.read_text(encoding="utf-8"))
    k30 = json.loads(k_path.read_text(encoding="utf-8"))

    # Curve comparison SVG on matched token range (0.82M .. max_tok of flagship run)
    width, height = 330, 200
    pad_l, pad_r, pad_t, pad_b = 40, 10, 16, 34
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    max_tok = max(h["tokens_m"] for h in f30["history"])
    kh = [h for h in k30["history"] if 0.8 <= h["tokens_m"] <= max_tok + 0.15]
    fh = [h for h in f30["history"] if h["tokens_m"] >= 0.8]
    k_matched_ppl = kh[-1]["val_ppl"]
    all_v = [h["val_loss"] for h in kh] + [h["val_loss"] for h in fh]
    y_min = math.floor(min(all_v) * 10) / 10.0 - 0.05
    y_max = math.ceil(max(all_v) * 10) / 10.0 + 0.05

    def sx(tm): return pad_l + ((tm - 0.8) / max(1e-6, max_tok - 0.8)) * pw
    def sy(v): return pad_t + (1.0 - (min(max(v, y_min), y_max) - y_min) / max(1e-6, y_max - y_min)) * ph

    elems = []
    for i in range(5):
        yv = y_min + (y_max - y_min) * i / 4
        yy = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>')
        elems.append(f'<text x="{pad_l - 6}" y="{yy + 3.2:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="8.4" font-family="var(--font-mono)">{yv:.2f}</text>')
    for frac in [0.0, 0.5, 1.0]:
        tm = 0.8 + (max_tok - 0.8) * frac
        elems.append(f'<text x="{sx(tm):.1f}" y="{height - 14}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.4" font-family="var(--font-mono)">{tm:.1f}M</text>')
    for hist, col, dash in [(kh, "var(--chart-5)", "4,3"), (fh, "var(--chart-1)", "")]:
        pts = [(sx(h["tokens_m"]), sy(h["val_loss"])) for h in hist]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.5"{da}/>')
        elems.append(f'<circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3.4" fill="{col}"/>')
    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 3}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.5">Matched Tokens Trained (0.8M → {max_tok:.1f}M)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.5" transform="rotate(-90 11 {pad_t + ph/2:.1f})">Validation Loss</text>')
    svg_c = f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'

    ext_g = [
        ("T=512 (1×)", [("ttt", f30["extrapolation"]["512"]["ppl"], "var(--chart-1)")]),
        ("T=1024 (2×)", [("ttt", f30["extrapolation"]["1024"]["ppl"], "var(--chart-2)")]),
        ("T=2048 (4×)", [("ttt", f30["extrapolation"]["2048"]["ppl"], "var(--chart-3)")]),
    ]
    all_p = [f30["extrapolation"][L]["ppl"] for L in ("512", "1024", "2048")]
    svg_e = build_grouped_bar_svg(
        ext_g, y_label="Validation PPL", x_caption="30.2M Titans-TTT-MLP 4× Extrapolation",
        y_min=max(0.0, math.floor(min(all_p) * 0.80 * 2) / 2.0),
        y_max=math.ceil(max(all_p) * 1.15 * 2) / 2.0,
        fmt="{:.2f}", val_font=8.2, height=200,
    )
    delta = f30["extrapolation"]["512"]["ppl"] - k_matched_ppl
    mob = f30["mobile"]
    return f"""
  <div class="card">
    <h3>3. Scaled 30.23M Flagship Pure-RNN: Unified Titans-TTT-MLP vs. 30.25M KDA ({max_tok:.1f}M Matched Tokens)</h3>
    <p class="sub">Strictly matched params ({f30['params']/1e6:.2f}M vs {k30['params']/1e6:.2f}M) at {max_tok:.1f}M tokens: Titans-TTT-MLP hits <strong>PPL {f30['extrapolation']['512']['ppl']:.2f}</strong> ({delta:+.2f} vs KDA's {k_matched_ppl:.2f} @ {max_tok:.1f}M tok; 4× PPL {f30['extrapolation']['2048']['ppl']:.2f}) · INT8: {mob['int8_disk_mb']:.1f} MB, {mob['cpu_int8_tok_per_s']:.1f} tok/s CPU.</p>
    <div class="two-col">
      <div>{svg_c}</div>
      <div>{svg_e}</div>
    </div>
    <div class="legend">
      <span class="leg-item"><span class="leg-dot" style="background:var(--chart-5)"></span>30.25M Pure KDA-DeltaNet ({k_matched_ppl:.2f} PPL @ {max_tok:.1f}M tok)</span>
      <span class="leg-item"><span class="leg-dot" style="background:var(--chart-1)"></span>{f30['params']/1e6:.2f}M Unified Titans-TTT-MLP ({f30['extrapolation']['512']['ppl']:.2f} PPL · 4× {f30['extrapolation']['2048']['ppl']:.2f})</span>
    </div>
  </div>"""


def main():
    data = json.loads(Path("results_pure_frontier/metrics.json").read_text(encoding="utf-8"))
    mqar = data["super_mqar_edit"]
    mn = data["multi_needle"]
    lm = data["tinystories_lm"]
    models = lm["models"]
    arch_order = [n for n in ALL_ARCH_ORDER if n in models and n in mqar and n in mn]

    lm_win = min(arch_order, key=lambda n: models[n]["val_loss_512"])
    kda_ppl = models["kda"]["val_ppl_512"]
    win_ppl = models[lm_win]["val_ppl_512"]
    ppl_delta = win_ppl - kda_ppl

    mqar_win = max(arch_order, key=lambda n: (mqar[n]["t64_1x"]["overall_acc"] + mqar[n]["t128_2x"]["overall_acc"]) / 2.0)
    mn_win = max(arch_order, key=lambda n: (mn[n]["t160_1x"]["exact_key_acc"] + mn[n]["t320_2x"]["exact_key_acc"]) / 2.0)

    vf = 5.6 if len(arch_order) >= 5 else 6.3
    mqar_groups = [
        ("1× Overall (T=64)", [(n, mqar[n]["t64_1x"]["overall_acc"], ARCH_COLOR[n]) for n in arch_order]),
        ("1× Edited Keys", [(n, mqar[n]["t64_1x"]["edited_acc"], ARCH_COLOR[n]) for n in arch_order]),
        ("2× Extrap (T=128)", [(n, mqar[n]["t128_2x"]["overall_acc"], ARCH_COLOR[n]) for n in arch_order]),
    ]
    svg_mqar = build_grouped_bar_svg(
        mqar_groups, y_label="Accuracy (%)", x_caption="Super-MQAR-Edit (8+4 -> 12+6 Overwrites)",
        y_min=0.0, y_max=116.0, y_ticks=[0, 25, 50, 75, 100], fmt="{:.1f}", val_font=vf,
    )

    mn_groups = [
        ("1× Exact Key (T=160)", [(n, mn[n]["t160_1x"]["exact_key_acc"], ARCH_COLOR[n]) for n in arch_order]),
        ("2× Exact Key (T=320)", [(n, mn[n]["t320_2x"]["exact_key_acc"], ARCH_COLOR[n]) for n in arch_order]),
    ]
    svg_mn = build_grouped_bar_svg(
        mn_groups, y_label="Exact Passkey (%)", x_caption="Multi-Needle Passkey (4 × 2-Digit Random Order)",
        y_min=0.0, y_max=116.0, y_ticks=[0, 25, 50, 75, 100], fmt="{:.1f}", val_font=6.4,
    )

    svg_lm_curve = build_lm_curves_svg(models, arch_order)
    all_ext_ppls = [models[n][k] for n in arch_order for k in ("val_ppl_512", "val_ppl_1024", "val_ppl_2048")]
    p_lo = max(0.0, math.floor(min(all_ext_ppls) * 0.84 * 2) / 2.0)
    p_hi = math.ceil(max(all_ext_ppls) * 1.14 * 2) / 2.0
    extrap_groups = [
        ("T=512 (1×)", [(n, models[n]["val_ppl_512"], ARCH_COLOR[n]) for n in arch_order]),
        ("T=1024 (2×)", [(n, models[n]["val_ppl_1024"], ARCH_COLOR[n]) for n in arch_order]),
        ("T=2048 (4×)", [(n, models[n]["val_ppl_2048"], ARCH_COLOR[n]) for n in arch_order]),
    ]
    svg_extrap = build_grouped_bar_svg(
        extrap_groups, y_label="Validation PPL (lower=better)", x_caption="Zero-Shot Context Extrapolation (O(1) State)",
        y_min=p_lo, y_max=p_hi, fmt="{:.2f}", val_font=vf,
    )

    legend_html = "".join(
        f'<span class="leg-item"><span class="leg-dot" style="background:{ARCH_COLOR[n]}"></span>{html.escape(ARCH_FULL[n])}</span>'
        for n in arch_order
    )

    rows_html = []
    for n in arch_order:
        m, q, p = models[n], mqar[n], mn[n]
        badge = ' <span class="badge">LM #1</span>' if n == lm_win else ""
        rows_html.append(
            f"<tr>"
            f'<td><span class="leg-dot" style="background:{ARCH_COLOR[n]};margin-right:5px"></span><strong>{html.escape(ARCH_SHORT[n])}</strong>{badge}</td>'
            f'<td class="num">{m["params"]/1e6:.2f}M</td>'
            f'<td class="num">{m["state_kb"]:.0f} KB</td>'
            f'<td class="num">{q["t64_1x"]["overall_acc"]:.1f}% / {q["t128_2x"]["overall_acc"]:.1f}%</td>'
            f'<td class="num">{p["t160_1x"]["exact_key_acc"]:.1f}% / {p["t320_2x"]["exact_key_acc"]:.1f}%</td>'
            f'<td class="num"><strong>{m["val_ppl_512"]:.2f}</strong> / {m["val_ppl_1024"]:.2f} / {m["val_ppl_2048"]:.2f}</td>'
            f'<td class="num">{m["val_bpc_512"]:.3f}</td>'
            f"</tr>"
        )

    flagship_html = build_flagship_30m_section()
    sec_k = 4 if flagship_html else 3
    sec_s = 5 if flagship_html else 4

    edge_info = models[lm_win].get("int8_edge", {})
    edge_sub = (
        f"INT8: {edge_info.get('int8_disk_mb', 0):.1f} MB · {edge_info.get('cpu_int8_tok_per_s', 0):.0f} tok/s"
        if edge_info
        else f"State {models[lm_win]['state_kb']:.0f} KB"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 0; color: var(--foreground); font-family: var(--font-sans); font-size: 12.5px; line-height: 1.45; }}
  .grid {{ display: flex; flex-direction: column; gap: 14px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px; }}
  .card h3 {{ margin: 0 0 3px 0; font-size: 13.5px; font-weight: 600; }}
  .sub {{ margin: 0 0 10px 0; font-size: 11px; color: var(--muted-foreground); }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }}
  .kpi {{ background: var(--secondary); border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 12px; }}
  .kpi .k {{ font-size: 10px; color: var(--muted-foreground); }}
  .kpi .v {{ font-size: 15px; font-weight: 700; font-family: var(--font-mono); margin-top: 2px; color: var(--foreground); }}
  .kpi .s {{ font-size: 9.8px; color: var(--chart-1); margin-top: 2px; }}
  .two-col {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 6px 12px; margin-top: 8px; font-size: 10.6px; color: var(--muted-foreground); }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .leg-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
  .tbl-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 10.3px; }}
  th, td {{ padding: 6px 5px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 9.6px; }}
  td.num, th.num {{ text-align: right; font-family: var(--font-mono); }}
  .badge {{ display: inline-block; font-size: 8.2px; font-weight: 700; padding: 1px 5px; border-radius: 99px; background: var(--accent-surface, var(--secondary)); color: var(--chart-1); border: 1px solid var(--border); margin-left: 4px; vertical-align: middle; }}
  @media (max-width: 560px) {{
    .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .two-col {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="grid">
  <div class="kpis">
    <div class="kpi">
      <div class="k">14M LM Champion</div>
      <div class="v">{html.escape(ARCH_SHORT[lm_win])}</div>
      <div class="s">PPL {win_ppl:.2f} ({ppl_delta:+.2f} vs KDA) · {edge_sub}</div>
    </div>
    <div class="kpi">
      <div class="k">Best Overwrite Memory</div>
      <div class="v">{html.escape(ARCH_SHORT[mqar_win])}</div>
      <div class="s">1× {mqar[mqar_win]['t64_1x']['overall_acc']:.1f}% · 2× {mqar[mqar_win]['t128_2x']['overall_acc']:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="k">Best Multi-Needle</div>
      <div class="v">{html.escape(ARCH_SHORT[mn_win])}</div>
      <div class="s">1× {mn[mn_win]['t160_1x']['exact_key_acc']:.1f}% · 2× {mn[mn_win]['t320_2x']['exact_key_acc']:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="k">Custom RDNA 4 Suite</div>
      <div class="v">6 HIP Kernels</div>
      <div class="s">ttt_mlp_hip: 2.25× faster · 2.26× less VRAM</div>
    </div>
  </div>

  <div class="card">
    <h3>1. High-Capacity Associative Memory &amp; Multi-Needle Recall (~920K Matched Pure RNNs)</h3>
    <p class="sub">Zero attention layers, zero KV cache. Identical training streams on RX 9060 XT testing dense key-value overwrite &amp; 2× zero-shot extrapolation.</p>
    <div class="two-col">
      <div>{svg_mqar}</div>
      <div>{svg_mn}</div>
    </div>
    <div class="legend">{legend_html}</div>
  </div>

  <div class="card">
    <h3>2. TinyStoriesV2-GPT4 Real Language Modeling Showdown (14.11M ± 0.12% Matched Pure RNNs)</h3>
    <p class="sub">{lm['config']['tokens_per_model']/1e6:.2f}M BPE-4096 tokens per architecture (T=512, BF16, custom RDNA 4 HIP kernels) + 2× &amp; 4× zero-shot extrapolation.</p>
    <div class="two-col">
      <div>{svg_lm_curve}</div>
      <div>{svg_extrap}</div>
    </div>
    <div class="legend">{legend_html}</div>
  </div>
  {flagship_html}
  <div class="card">
    <h3>{sec_k}. Custom 6th RDNA 4 HIP C++ Kernel: Fused 2nd-Order `ttt_mlp_hip` vs. PyTorch Chunked Autograd</h3>
    <p class="sub">Fuses online 2-layer SiLU MLP test-time training + exact analytical SiLU'' meta-gradients in RDNA 4 64 KB LDS (max grad err 2.38e-6, 0.00 mid-chunk doc leak).</p>
    <div class="two-col">
      <div>{build_ttt_kernel_svg("ms", "Fwd+Bwd Time (ms)")}</div>
      <div>{build_ttt_kernel_svg("mb", "Peak VRAM (MB)")}</div>
    </div>
    <div class="legend">
      <span class="leg-item"><span class="leg-dot" style="background:var(--chart-5)"></span>PyTorch Chunked Autograd</span>
      <span class="leg-item"><span class="leg-dot" style="background:var(--chart-1)"></span>Custom RDNA 4 `ttt_mlp_hip` (up to 2.25× faster, 2.26× less VRAM)</span>
    </div>
  </div>

  <div class="card">
    <h3>{sec_s}. Complete 5-Architecture Head-to-Head Scorecard</h3>
    <p class="sub">All five models run strictly constant O(1) recurrent state at inference with exact 0.00 cross-document isolation.</p>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>Architecture</th>
            <th class="num">Params</th>
            <th class="num">O(1) State</th>
            <th class="num">MQAR-Edit 1×/2×</th>
            <th class="num">Multi-Needle 1×/2×</th>
            <th class="num">PPL (1× / 2× / 4×)</th>
            <th class="num">BPC</th>
          </tr>
        </thead>
        <tbody>{"".join(rows_html)}</tbody>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""
    out_path = Path("results_pure_frontier/report.html")
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
