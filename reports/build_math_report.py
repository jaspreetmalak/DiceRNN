"""
Build a crisp, theme-aware HTML dashboard (results_pure_frontier/math_report.html)
visualizing our 5 Pure-RNN architectures on Multi-Digit Carry Addition (autoregressive)
and 8x Zero-Shot Chained Mental Modular Arithmetic (zero scratchpad).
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

from reports.build_pure_frontier_report import (
    ALL_ARCH_ORDER,
    ARCH_COLOR,
    ARCH_FULL,
    ARCH_SHORT,
    build_grouped_bar_svg,
)


def build_chain_curve_svg(chained: dict, arch_order: list[str], width: int = 330, height: int = 215) -> str:
    pad_l, pad_r, pad_t, pad_b = 38, 26, 18, 36
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    ks = [("K8_1x", "K=8 (1×)"), ("K16_2x", "K=16 (2×)"), ("K32_4x", "K=32 (4×)"), ("K64_8x", "K=64 (8×)")]

    def sx(i: int) -> float:
        return pad_l + (i / (len(ks) - 1)) * pw

    def sy(v: float) -> float:
        return pad_t + (1.0 - min(max(v, 0.0), 105.0) / 105.0) * ph

    elems = []
    for yv in [0, 25, 50, 75, 100]:
        yy = sy(yv)
        elems.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>')
        elems.append(f'<text x="{pad_l - 5}" y="{yy + 3.2:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="8.4" font-family="var(--font-mono)">{yv}</text>')

    # 10% random-chance reference line
    yr = sy(10.0)
    elems.append(f'<line x1="{pad_l}" y1="{yr:.1f}" x2="{width - pad_r}" y2="{yr:.1f}" stroke="var(--muted-foreground)" stroke-width="1" stroke-dasharray="2,4" opacity="0.5"/>')

    for i, (_, lbl) in enumerate(ks):
        elems.append(f'<text x="{sx(i):.1f}" y="{pad_t + ph + 14}" text-anchor="middle" fill="var(--foreground)" font-size="8.2">{lbl}</text>')

    for n in arch_order:
        col = ARCH_COLOR[n]
        pts = [(sx(i), sy(chained[n][k])) for i, (k, _) in enumerate(ks)]
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        sw = "2.6" if n == "titans_ttt_mlp" else ("2.1" if n == "kda" else "2.2")
        da = ' stroke-dasharray="4,3"' if n == "kda" else ""
        elems.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
        for x, y in pts:
            elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="{col}"/>')

    elems.append(f'<text x="{pad_l + pw/2:.1f}" y="{height - 3}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.5">Chained Mental +/- Mod-10 (Zero Scratchpad)</text>')
    elems.append(f'<text x="11" y="{pad_t + ph/2:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="8.5" transform="rotate(-90 11 {pad_t + ph/2:.1f})">Final Exact Acc (%)</text>')
    return f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">{"".join(elems)}</svg>'


def main():
    data = json.loads(Path("results_pure_frontier/math_metrics.json").read_text(encoding="utf-8"))
    add = data["addition"]
    ch = data["chained_mod10"]
    arch_order = [n for n in ALL_ARCH_ORDER if n in add and n in ch]

    add_win = max(arch_order, key=lambda n: (add[n]["add_4d"]["exact_acc"], add[n]["add_5d_zeroshot"]["exact_acc"]))
    add_100s = [n for n in arch_order if add[n]["add_4d"]["exact_acc"] >= 99.95]
    add_kpi_v = f"100.0% ({len(add_100s)}/5)" if len(add_100s) > 1 else f"{add[add_win]['add_4d']['exact_acc']:.1f}% ({ARCH_SHORT[add_win]})"
    add_kpi_s = "All 4 v_first cells hit 100% (KDA: 9.6%)" if len(add_100s) == 4 else f"≥3-Carry: {add[add_win]['add_4d_long_carry']['exact_acc']:.1f}% · 5d ZS: {add[add_win]['add_5d_zeroshot']['exact_acc']:.1f}%"
    ch_win = max(arch_order, key=lambda n: (ch[n]["K64_8x"], ch[n]["K32_4x"], ch[n]["K8_1x"]))

    add_groups = [
        ("4-Digit Exact", [(n, add[n]["add_4d"]["exact_acc"], ARCH_COLOR[n]) for n in arch_order]),
        ("4d ≥3 Carries", [(n, add[n]["add_4d_long_carry"]["exact_acc"], ARCH_COLOR[n]) for n in arch_order]),
        ("5d Zero-Shot", [(n, add[n]["add_5d_zeroshot"]["exact_acc"], ARCH_COLOR[n]) for n in arch_order]),
    ]
    svg_add = build_grouped_bar_svg(
        add_groups, y_label="Exact Full Sum (%)", x_caption="Autoregressive Addition (Train 2..4d -> Zero-Shot 5d)",
        y_min=0.0, y_max=116.0, y_ticks=[0, 25, 50, 75, 100], fmt="{:.1f}", val_font=5.6,
    )
    svg_ch = build_chain_curve_svg(ch, arch_order)

    legend_html = "".join(
        f'<span class="leg-item"><span class="leg-dot" style="background:{ARCH_COLOR[n]}"></span>{html.escape(ARCH_FULL[n])}</span>'
        for n in arch_order
    )

    rows = []
    for n in arch_order:
        a, c = add[n], ch[n]
        rows.append(
            f"<tr>"
            f'<td><span class="leg-dot" style="background:{ARCH_COLOR[n]};margin-right:5px"></span><strong>{html.escape(ARCH_SHORT[n])}</strong></td>'
            f'<td class="num"><strong>{a["add_4d"]["exact_acc"]:.1f}%</strong></td>'
            f'<td class="num">{a["add_4d_long_carry"]["exact_acc"]:.1f}%</td>'
            f'<td class="num">{a["add_5d_zeroshot"]["exact_acc"]:.1f}% <span class="muted">({a["add_5d_zeroshot"]["digit_acc"]:.0f}%d)</span></td>'
            f'<td class="num">{c["K8_1x"]:.1f}%</td>'
            f'<td class="num">{c["K16_2x"]:.1f}%</td>'
            f'<td class="num">{c["K32_4x"]:.1f}%</td>'
            f'<td class="num"><strong>{c["K64_8x"]:.1f}%</strong></td>'
            f"</tr>"
        )

    ex_items = []
    for ex in add[add_win]["examples_4d"][:3] + add[add_win]["examples_5d"][:2]:
        tag = "✓" if ex["ok"] else "✗"
        cls = "ok" if ex["ok"] else "bad"
        ex_items.append(
            f'<span class="ex-chip {cls}">{html.escape(ex["expr"])} = <strong>{html.escape(str(ex["pred"]))}</strong> '
            f'<span class="muted">(true {ex["true"]})</span> {tag}</span>'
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
  table {{ width: 100%; border-collapse: collapse; font-size: 10.4px; }}
  th, td {{ padding: 6px 5px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted-foreground); font-weight: 600; font-size: 9.6px; }}
  td.num, th.num {{ text-align: right; font-family: var(--font-mono); }}
  .muted {{ color: var(--muted-foreground); font-size: 9.6px; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }}
  .ex-chip {{ background: var(--secondary); border: 1px solid var(--border); border-radius: var(--radius); padding: 4px 8px; font-family: var(--font-mono); font-size: 10.5px; }}
  .ex-chip.ok {{ border-color: var(--success, var(--chart-2)); }}
  .ex-chip.bad {{ border-color: var(--destructive, var(--chart-5)); }}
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
      <div class="k">Story Checkpoint Math</div>
      <div class="v">0% (No Math Data)</div>
      <div class="s">Trained only on TinyStories</div>
    </div>
    <div class="kpi">
      <div class="k">Best 4-Digit Addition</div>
      <div class="v">{html.escape(add_kpi_v)}</div>
      <div class="s">{html.escape(add_kpi_s)}</div>
    </div>
    <div class="kpi">
      <div class="k">Best 8× Mental Mod-10</div>
      <div class="v">{ch[ch_win]['K64_8x']:.1f}% ({html.escape(ARCH_SHORT[ch_win])})</div>
      <div class="s">64 chained +/- ops, 0 scratchpad</div>
    </div>
    <div class="kpi">
      <div class="k">Recurrent Math Model</div>
      <div class="v">~915K Pure RNN</div>
      <div class="s">0 Attn · True O(1) Autoregressive</div>
    </div>
  </div>

  <div class="card">
    <h3>1. Pure-RNN Architectural Math Benchmark (RX 9060 XT · 0 Attention Layers, 0 KV Cache)</h3>
    <p class="sub">Left: True O(1) autoregressive carry-propagation addition (100M 4-digit space). Right: Zero-scratchpad mental running +/- mod 10 extrapolated 8× beyond training length.</p>
    <div class="two-col">
      <div>{svg_add}</div>
      <div>{svg_ch}</div>
    </div>
    <div class="legend">{legend_html}</div>
  </div>

  <div class="card">
    <h3>2. Complete Pure-RNN Math Scorecard &amp; Autoregressive Sample Solutions ({html.escape(ARCH_SHORT[add_win])})</h3>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>Architecture</th>
            <th class="num">4d Exact</th>
            <th class="num">4d ≥3-Carry</th>
            <th class="num">5d Zero-Shot</th>
            <th class="num">Mod10 K=8</th>
            <th class="num">2× K=16</th>
            <th class="num">4× K=32</th>
            <th class="num">8× K=64</th>
          </tr>
        </thead>
        <tbody>{"".join(rows)}</tbody>
      </table>
    </div>
    <div class="chips">{"".join(ex_items)}</div>
  </div>
</div>
</body>
</html>
"""
    out = Path("results_pure_frontier/math_report.html")
    out.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
