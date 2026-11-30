"""
Generate a self-contained, theme-aware HTML visual dashboard from results/metrics.json.
Designed for inline rendering in T3 Code (fluid width <= 728px, CSS custom properties,
fixed-height charts, no background/padding on html/body).
"""

from __future__ import annotations

import html
import json
from pathlib import Path


CORE_META = {
    "vanilla_rnn": ("Vanilla RNN", "var(--chart-5)", "4,4"),
    "vanilla_gru": ("Vanilla GRU", "var(--chart-4)", "6,3"),
    "res_gru": ("Res-GRU (PE+LN+FFN)", "var(--chart-3)", ""),
    "wkv_softmax_rnn": ("Online-Softmax WKV RNN", "var(--chart-2)", ""),
    "softmax_state_rnn": ("Softmax-State RNN", "var(--chart-1)", ""),
    "transformer": ("Transformer (Sin PE)", "var(--muted-foreground)", "2,3"),
    "transformer_rope": ("Transformer (RoPE)", "var(--chart-6)", "2,2"),
}


def build_svg_learning_curves(models: dict, width: int = 680, height: int = 270) -> str:
    pad_l, pad_r, pad_t, pad_b = 48, 16, 16, 36
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    core_names = [k for k in CORE_META if k in models]
    max_step = max(h["step"] for n in core_names for h in models[n]["history"])
    all_vals = [
        h["val_loss"]
        for n in core_names
        for h in models[n]["history"]
        if h["val_loss"] == h["val_loss"] and h["step"] >= 50
    ]
    y_min = max(1.0, math_floor_tenth(min(all_vals) - 0.08))
    y_max = math_ceil_tenth(min(3.4, max(all_vals) + 0.08))

    def sx(step: float) -> float:
        return pad_l + (step / max_step) * pw

    def sy(val: float) -> float:
        clamped = min(max(val, y_min), y_max)
        return pad_t + (1.0 - (clamped - y_min) / max(1e-6, y_max - y_min)) * ph

    lines = []
    # Horizontal grid + y labels
    n_y = 5
    for i in range(n_y + 1):
        yv = y_min + (y_max - y_min) * i / n_y
        yy = sy(yv)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--muted-foreground)" '
            f'font-size="10" font-family="var(--font-mono)">{yv:.2f}</text>'
        )

    # X axis ticks
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        st = int(round(max_step * frac))
        xx = sx(st)
        lines.append(
            f'<text x="{xx:.1f}" y="{height - 14}" text-anchor="middle" fill="var(--muted-foreground)" '
            f'font-size="10" font-family="var(--font-mono)">{st}</text>'
        )
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" '
        f'font-size="10">Training Step (B=24, T=128)</text>'
    )
    lines.append(
        f'<text x="12" y="{pad_t + ph / 2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" '
        f'font-size="10" transform="rotate(-90 12 {pad_t + ph / 2:.1f})">Val Loss (nats/char)</text>'
    )

    # Curves
    for n in core_names:
        label, color, dash = CORE_META[n]
        pts = [
            (sx(h["step"]), sy(h["val_loss"]))
            for h in models[n]["history"]
            if h["step"] >= 50 and h["val_loss"] == h["val_loss"]
        ]
        if not pts:
            continue
        d_attr = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<path d="{d_attr}" fill="none" stroke="{color}" stroke-width="2.4"{dash_attr} stroke-linecap="round" stroke-linejoin="round"/>'
        )
        lx, ly = pts[-1]
        lines.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.5" fill="{color}"/>')

    svg = f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(lines)}</svg>'
    legend_items = []
    for n in core_names:
        label, color, dash = CORE_META[n]
        val = models[n]["eval_val_loss"]
        legend_items.append(
            f'<span class="leg-item"><span class="leg-dot" style="background:{color}"></span>'
            f'{html.escape(label)} <b>({val:.3f})</b></span>'
        )
    return svg + f'<div class="legend">{"".join(legend_items)}</div>'


def build_svg_ablations(models: dict, unscaled_models: dict | None = None, width: int = 680, height: int = 260) -> str:
    base = models["softmax_state_rnn"]["eval_val_loss"]
    items = [
        ("Full Softmax-State (Scaled Sin PE)", models["softmax_state_rnn"]["eval_val_loss"], "var(--chart-1)"),
        ("w/ Learned PE", models["abl_learned_pe"]["eval_val_loss"], "var(--chart-2)"),
        ("No Positional Encoding", models["abl_no_pe"]["eval_val_loss"], "var(--chart-3)"),
        ("No Internal Softmax (ELU+1)", models["abl_no_softmax_norm"]["eval_val_loss"], "var(--chart-4)"),
        ("No LayerNorm", models["abl_no_layernorm"]["eval_val_loss"], "var(--chart-5)"),
    ]
    if unscaled_models and "softmax_state_rnn" in unscaled_models:
        items.append(("Unscaled ±1.0 Sin PE (35x trap)", unscaled_models["softmax_state_rnn"]["eval_val_loss"], "var(--warning)"))
    items.append(("No Residual Stream", models["abl_no_residual"]["eval_val_loss"], "var(--destructive)"))
    pad_l, pad_r, pad_t, pad_b = 212, 108, 12, 22
    pw = width - pad_l - pad_r
    row_h = (height - pad_t - pad_b) / len(items)
    valid_vals = [v for _, v, _ in items if v == v]
    v_min = max(1.0, min(valid_vals) - 0.12)
    v_max = max(valid_vals) + 0.12

    elems = []
    # Baseline dashed line
    bx = pad_l + (base - v_min) / max(1e-6, v_max - v_min) * pw
    elems.append(
        f'<line x1="{bx:.1f}" y1="{pad_t}" x2="{bx:.1f}" y2="{height - pad_b}" '
        f'stroke="var(--chart-1)" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.8"/>'
    )

    for i, (label, val, color) in enumerate(items):
        cy = pad_t + i * row_h + row_h * 0.5
        bar_h = row_h * 0.54
        elems.append(
            f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" text-anchor="end" fill="var(--foreground)" '
            f'font-size="11">{html.escape(label)}</text>'
        )
        if val != val:
            elems.append(
                f'<text x="{pad_l + 6}" y="{cy + 4:.1f}" fill="var(--destructive)" font-size="11" '
                f'font-family="var(--font-mono)">DIVERGED (NaN)</text>'
            )
            continue
        bw = max(6.0, (val - v_min) / max(1e-6, v_max - v_min) * pw)
        elems.append(
            f'<rect x="{pad_l}" y="{cy - bar_h/2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
            f'rx="4" fill="{color}" opacity="0.88"/>'
        )
        delta = val - base
        delta_str = "baseline" if i == 0 else f"{delta:+.3f}"
        elems.append(
            f'<text x="{pad_l + bw + 6:.1f}" y="{cy + 4:.1f}" fill="var(--foreground)" '
            f'font-size="10.5" font-family="var(--font-mono)">{val:.3f} ({delta_str})</text>'
        )

    elems.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 4}" text-anchor="middle" fill="var(--muted-foreground)" '
        f'font-size="10">Validation Loss at T=128 (lower is better)</text>'
    )
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def build_svg_extrapolation(models: dict, width: int = 680, height: int = 230) -> str:
    groups = [
        ("Res-GRU (Sin PE)", "res_gru", "var(--chart-3)"),
        ("WKV Softmax (Sin PE)", "wkv_softmax_rnn", "var(--chart-2)"),
        ("Softmax-State (Sin PE)", "softmax_state_rnn", "var(--chart-1)"),
        ("Softmax-State (No PE)", "abl_no_pe", "var(--chart-4)"),
        ("Softmax-State (Learned)", "abl_learned_pe", "var(--chart-5)"),
        ("Transformer (Sin PE)", "transformer", "var(--muted-foreground)"),
        ("Transformer (RoPE)", "transformer_rope", "var(--chart-6)"),
    ]
    groups = [g for g in groups if g[1] in models]
    lens = ["128", "256", "512"]
    len_colors = ["var(--chart-1)", "var(--chart-2)", "var(--chart-5)"]
    pad_l, pad_r, pad_t, pad_b = 44, 14, 18, 56
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    vals = [
        models[k]["extrapolation"][L]
        for _, k, _ in groups
        for L in lens
        if k in models and models[k]["extrapolation"].get(L) == models[k]["extrapolation"].get(L)
    ]
    y_min = max(1.0, math_floor_tenth(min(vals) - 0.1))
    y_max = math_ceil_tenth(min(3.2, max(vals) + 0.1))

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
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" '
            f'font-size="9.5" font-family="var(--font-mono)">{yv:.2f}</text>'
        )

    gw = pw / len(groups)
    bw = gw * 0.22
    for gi, (label, key, _) in enumerate(groups):
        gx = pad_l + gi * gw + gw * 0.17
        for li, L in enumerate(lens):
            v = models[key]["extrapolation"].get(L, float("nan"))
            if v != v:
                continue
            bx = gx + li * (bw + 2)
            by = sy(v)
            bh = (pad_t + ph) - by
            elems.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, bh):.1f}" '
                f'rx="2.5" fill="{len_colors[li]}" opacity="0.9"/>'
            )
        cx = pad_l + (gi + 0.5) * gw
        # Split label into 2 lines for crisp readability
        parts = label.split(" (")
        l1 = parts[0]
        l2 = "(" + parts[1] if len(parts) > 1 else ""
        elems.append(
            f'<text x="{cx:.1f}" y="{pad_t + ph + 15}" text-anchor="middle" fill="var(--foreground)" font-size="9.5">{html.escape(l1)}</text>'
        )
        if l2:
            elems.append(
                f'<text x="{cx:.1f}" y="{pad_t + ph + 28}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">{html.escape(l2)}</text>'
            )

    svg = f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'
    legend = (
        '<div class="legend">'
        f'<span class="leg-item"><span class="leg-dot" style="background:{len_colors[0]}"></span>T = 128 (train)</span>'
        f'<span class="leg-item"><span class="leg-dot" style="background:{len_colors[1]}"></span>T = 256 (2x extrap)</span>'
        f'<span class="leg-item"><span class="leg-dot" style="background:{len_colors[2]}"></span>T = 512 (4x extrap)</span>'
        '</div>'
    )
    return svg + legend


def build_svg_scaling(scaling: dict, metric_key: str, y_label: str, width: int = 330, height: int = 210) -> str:
    pad_l, pad_r, pad_t, pad_b = 48, 14, 14, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    names = ["res_gru", "wkv_softmax_rnn", "softmax_state_rnn", "transformer"]
    scale_styles = {
        "res_gru": ("var(--chart-3)", ""),
        "wkv_softmax_rnn": ("var(--chart-2)", ""),
        "softmax_state_rnn": ("var(--chart-1)", ""),
        "transformer": ("var(--chart-6)", "3,3"),
    }
    xs_vals = [e["context_len"] for e in scaling["transformer"]]
    y_vals = [e[metric_key] for n in names for e in scaling[n]]
    y_min = 0.0
    raw_max = max(y_vals)
    y_max = 12.0 if raw_max < 15 else (14000.0 if raw_max > 5000 else raw_max * 1.15)

    def sx(idx: int) -> float:
        return pad_l + (idx / max(1, len(xs_vals) - 1)) * pw

    def sy(v: float) -> float:
        return pad_t + (1.0 - (v - y_min) / max(1e-6, y_max - y_min)) * ph

    elems = []
    for i in range(5):
        yv = y_min + (y_max - y_min) * i / 4
        yy = sy(yv)
        elems.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" '
            f'stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>'
        )
        if y_max >= 2000:
            fmt = "0" if yv == 0 else f"{yv / 1000.0:.1f}k"
        elif y_max < 20:
            fmt = f"{yv:.1f}"
        else:
            fmt = f"{yv:.0f}"
        elems.append(
            f'<text x="{pad_l - 6}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--muted-foreground)" '
            f'font-size="9.5" font-family="var(--font-mono)">{fmt}</text>'
        )

    for idx, T in enumerate(xs_vals):
        xx = sx(idx)
        elems.append(
            f'<text x="{xx:.1f}" y="{height - 14}" text-anchor="middle" fill="var(--muted-foreground)" '
            f'font-size="9" font-family="var(--font-mono)">{T}</text>'
        )
    elems.append(
        f'<text x="{pad_l + pw/2:.1f}" y="{height - 2}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">Context Length (tokens)</text>'
    )
    elems.append(
        f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5" transform="rotate(-90 11 {pad_t + ph/2:.1f})">{html.escape(y_label)}</text>'
    )

    for n in names:
        color, dash = scale_styles[n]
        pts = [(sx(i), sy(e[metric_key])) for i, e in enumerate(scaling[n])]
        d_attr = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(
            f'<path d="{d_attr}" fill="none" stroke="{color}" stroke-width="2.2"{dash_attr}/>'
        )
        for x, y in pts:
            elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{color}"/>')

    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def math_floor_tenth(x: float) -> float:
    return int(x * 10) / 10.0


def math_ceil_tenth(x: float) -> float:
    return (int(x * 10) + 1) / 10.0


def build_architecture_svg() -> str:
    return """
<svg viewBox="0 0 680 185" width="100%" height="185" style="display:block">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0,1 L9,5 L0,9 z" fill="var(--muted-foreground)"/>
    </marker>
    <marker id="arr-p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0,1 L9,5 L0,9 z" fill="var(--chart-1)"/>
    </marker>
  </defs>

  <!-- Panel 1: Classic Vanilla RNN -->
  <rect x="4" y="6" width="176" height="172" rx="8" fill="var(--secondary)" stroke="var(--border)" stroke-width="1"/>
  <text x="92" y="24" text-anchor="middle" fill="var(--muted-foreground)" font-size="11" font-weight="600">Classic Vanilla RNN</text>
  <rect x="24" y="36" width="136" height="22" rx="5" fill="var(--card)" stroke="var(--border)"/>
  <text x="92" y="51" text-anchor="middle" fill="var(--foreground)" font-size="10">Token Emb (No PE)</text>
  <line x1="92" y1="58" x2="92" y2="72" stroke="var(--muted-foreground)" marker-end="url(#arr)"/>
  <rect x="24" y="74" width="136" height="44" rx="5" fill="var(--card)" stroke="var(--chart-5)" stroke-width="1.3"/>
  <text x="92" y="92" text-anchor="middle" fill="var(--foreground)" font-size="10" font-weight="600">4x Stacked RNN/GRU</text>
  <text x="92" y="108" text-anchor="middle" fill="var(--muted-foreground)" font-size="9">No Residual / No LN / No FFN</text>
  <line x1="92" y1="118" x2="92" y2="134" stroke="var(--muted-foreground)" marker-end="url(#arr)"/>
  <rect x="24" y="136" width="136" height="24" rx="5" fill="var(--card)" stroke="var(--border)"/>
  <text x="92" y="152" text-anchor="middle" fill="var(--foreground)" font-size="10">Linear + Softmax</text>

  <!-- Panel 2: Transformer-Style Softmax-RNN -->
  <rect x="194" y="6" width="292" height="172" rx="8" fill="var(--secondary)" stroke="var(--chart-1)" stroke-width="1.4"/>
  <text x="340" y="24" text-anchor="middle" fill="var(--chart-1)" font-size="11" font-weight="700">Transformer-Style Softmax-RNN (O(1) State)</text>

  <!-- Residual Highway Spine -->
  <line x1="224" y1="58" x2="224" y2="148" stroke="var(--chart-1)" stroke-width="2.4"/>
  <text x="214" y="105" text-anchor="middle" fill="var(--chart-1)" font-size="8.5" font-weight="600" transform="rotate(-90 214 105)">Residual Stream</text>

  <rect x="242" y="34" width="228" height="22" rx="5" fill="var(--card)" stroke="var(--chart-2)"/>
  <text x="356" y="49" text-anchor="middle" fill="var(--foreground)" font-size="10">Token Emb + Sinusoidal PE</text>
  <path d="M242,45 L224,45 L224,58" fill="none" stroke="var(--chart-1)" stroke-width="1.6"/>

  <!-- Block 1: Pre-LN + Softmax Recurrence -->
  <rect x="252" y="64" width="218" height="34" rx="5" fill="var(--card)" stroke="var(--chart-1)" stroke-width="1.3"/>
  <text x="361" y="78" text-anchor="middle" fill="var(--foreground)" font-size="10" font-weight="600">Pre-LN → Softmax Recurrence</text>
  <text x="361" y="91" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.8">softmax(q), softmax(k), S_t = γS_{t-1} + k⊗v</text>
  <path d="M224,72 L250,72" fill="none" stroke="var(--chart-1)" marker-end="url(#arr-p)"/>
  <path d="M252,88 L231,88" fill="none" stroke="var(--chart-1)"/>
  <circle cx="224" cy="88" r="6" fill="var(--card)" stroke="var(--chart-1)" stroke-width="1.4"/>
  <text x="224" y="91" text-anchor="middle" fill="var(--chart-1)" font-size="10" font-weight="700">+</text>

  <!-- Block 2: Pre-LN + FFN -->
  <rect x="252" y="106" width="218" height="26" rx="5" fill="var(--card)" stroke="var(--chart-3)"/>
  <text x="361" y="123" text-anchor="middle" fill="var(--foreground)" font-size="10">Pre-LN → GELU FFN (Channel Mix)</text>
  <path d="M224,113 L250,113" fill="none" stroke="var(--chart-1)" marker-end="url(#arr-p)"/>
  <path d="M252,126 L231,126" fill="none" stroke="var(--chart-1)"/>
  <circle cx="224" cy="126" r="6" fill="var(--card)" stroke="var(--chart-1)" stroke-width="1.4"/>
  <text x="224" y="129" text-anchor="middle" fill="var(--chart-1)" font-size="10" font-weight="700">+</text>

  <!-- Output Head -->
  <rect x="242" y="142" width="228" height="24" rx="5" fill="var(--card)" stroke="var(--chart-2)"/>
  <text x="356" y="158" text-anchor="middle" fill="var(--foreground)" font-size="10">Final LN → Tied LM Head → Softmax</text>
  <path d="M224,148 L224,154 L240,154" fill="none" stroke="var(--chart-1)" marker-end="url(#arr-p)"/>

  <!-- Panel 3: Causal Transformer -->
  <rect x="500" y="6" width="176" height="172" rx="8" fill="var(--secondary)" stroke="var(--border)" stroke-width="1"/>
  <text x="588" y="24" text-anchor="middle" fill="var(--chart-6)" font-size="11" font-weight="600">Causal Transformer</text>
  <rect x="516" y="36" width="144" height="22" rx="5" fill="var(--card)" stroke="var(--border)"/>
  <text x="588" y="51" text-anchor="middle" fill="var(--foreground)" font-size="10">Token Emb + PE</text>
  <line x1="588" y1="58" x2="588" y2="70" stroke="var(--muted-foreground)" marker-end="url(#arr)"/>
  <rect x="516" y="72" width="144" height="52" rx="5" fill="var(--card)" stroke="var(--chart-6)" stroke-width="1.3"/>
  <text x="588" y="89" text-anchor="middle" fill="var(--foreground)" font-size="10" font-weight="600">Pre-LN + QK^T Softmax</text>
  <text x="588" y="103" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.8">+ FFN + Residual Stream</text>
  <text x="588" y="116" text-anchor="middle" fill="var(--warning)" font-size="8.8">O(T) KV Cache / step</text>
  <line x1="588" y1="124" x2="588" y2="138" stroke="var(--muted-foreground)" marker-end="url(#arr)"/>
  <rect x="516" y="140" width="144" height="24" rx="5" fill="var(--card)" stroke="var(--border)"/>
  <text x="588" y="156" text-anchor="middle" fill="var(--foreground)" font-size="10">Final LN + Softmax</text>
</svg>
"""


def main():
    metrics_path = Path("results/metrics.json")
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    unscaled_path = Path("results/metrics_unscaled_pe_finding.json")
    unscaled_models = json.loads(unscaled_path.read_text(encoding="utf-8")).get("models") if unscaled_path.exists() else None
    models = data["models"]
    scaling = data["inference_scaling"]

    arch_svg = build_architecture_svg()
    curves_html = build_svg_learning_curves(models)
    abl_html = build_svg_ablations(models, unscaled_models=unscaled_models)
    extrap_html = build_svg_extrapolation(models)
    lat_svg = build_svg_scaling(scaling, "ms_per_token", "Latency (ms/step, B=8)")
    mem_svg = build_svg_scaling(scaling, "state_kb", "State / KV Cache (KB/seq)")

    scale_legend = (
        '<div class="legend">'
        '<span class="leg-item"><span class="leg-dot" style="background:var(--chart-3)"></span>Res-GRU (1.5 KB)</span>'
        '<span class="leg-item"><span class="leg-dot" style="background:var(--chart-2)"></span>Online-Softmax WKV (3.5 KB)</span>'
        '<span class="leg-item"><span class="leg-dot" style="background:var(--chart-1)"></span>Softmax-State RNN (39 KB)</span>'
        '<span class="leg-item"><span class="leg-dot" style="background:var(--chart-6)"></span>Causal Transformer (KV Cache → 12.3 MB)</span>'
        '</div>'
    )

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
  .grid {{
    display: flex;
    flex-direction: column;
    gap: 14px;
  }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
  }}
  .card h3 {{
    margin: 0 0 4px 0;
    font-size: 13.5px;
    font-weight: 600;
    color: var(--foreground);
  }}
  .sub {{
    margin: 0 0 10px 0;
    font-size: 11.5px;
    color: var(--muted-foreground);
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    margin-top: 8px;
    font-size: 11px;
    color: var(--muted-foreground);
  }}
  .leg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .leg-dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }}
  @media (max-width: 540px) {{
    .two-col {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="grid">
  <div class="card">
    <h3>1. Architecture Blueprint: Bringing Transformer Primitives to O(1) RNNs</h3>
    <p class="sub">Replacing O(T²) self-attention with O(1) Softmax-State / Online-Softmax recurrence inside a Pre-LN residual stream with positional encoding &amp; tied softmax output.</p>
    {arch_svg}
  </div>

  <div class="card">
    <h3>2. Validation Loss Curves — Parameter-Matched Core Models (~315K Params, Tiny Shakespeare)</h3>
    <p class="sub">Lower is better (nats/char). All models trained identically for {data['config']['steps']} steps (B={data['config']['batch_size']}, T={data['config']['seq_len']}).</p>
    {curves_html}
  </div>

  <div class="card">
    <h3>3. Component Ablation Study (Softmax-State RNN, T=128)</h3>
    <p class="sub">Isolating each component: Residual Stream, LayerNorm, Internal Softmax Normalization, and Positional Encoding.</p>
    {abl_html}
  </div>

  <div class="card">
    <h3>4. Length Extrapolation Beyond Training Context (T = 128 → 256 → 512)</h3>
    <p class="sub">Validation loss evaluated at 1x, 2x, and 4x the training sequence length without retraining.</p>
    {extrap_html}
  </div>

  <div class="card">
    <h3>5. Autoregressive Decoding Scaling: O(1) Recurrent State vs O(T) KV Cache</h3>
    <p class="sub">Measured per-step CPU latency (batch=8) and persistent state memory per sequence from T=64 to T=4096 tokens.</p>
    <div class="two-col">
      <div>{lat_svg}</div>
      <div>{mem_svg}</div>
    </div>
    {scale_legend}
  </div>
</div>
</body>
</html>
"""
    out_path = Path("results/report.html")
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
