"""Draw the README's charts as SVG from the generated reports (no plotting library).

  uv run python jobs/render_charts.py          # write docs/img/*.svg
  uv run python jobs/render_charts.py --check  # exit 1 if a chart is out of date (tests)

latency-vs-quality.svg: NDCG@10 (golden set, full retrieval) against p95 latency of the whole
pipeline, one point per cross-encoder rerank depth, from reports/phase3_latency/curve.json.
"""

import argparse
import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"

# Reference palette (dataviz skill): one series -> categorical slot 1; text in text inks.
STYLE = """
  .bg { fill: none; }
  .t1 { fill: #191919; } .t2 { fill: #666666; }
  .grid { stroke: #e4e4e0; stroke-width: 1; }
  .axis { stroke: #b5b5b0; stroke-width: 1; }
  .line { stroke: #257de0; stroke-width: 2; fill: none; }
  .dot { fill: #257de0; stroke: #ffffff; stroke-width: 2; }
  .dot.sel { fill: #ffffff; stroke: #257de0; stroke-width: 3; }
  @media (prefers-color-scheme: dark) {
    .t1 { fill: #efefef; } .t2 { fill: #9c9c9c; }
    .grid { stroke: #2e2e2e; } .axis { stroke: #4a4a4a; }
    .line { stroke: #338ced; }
    .dot { fill: #338ced; stroke: #0d1117; }
    .dot.sel { fill: #0d1117; stroke: #338ced; }
  }
  text { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
"""


def nice_ticks(lo: float, hi: float, step: float) -> list[float]:
    start = int(lo / step) * step
    ticks, v = [], start
    while v <= hi + 1e-9:
        if v >= lo - 1e-9:
            ticks.append(round(v, 6))
        v += step
    return ticks


def latency_vs_quality() -> str:
    curve = json.loads((ROOT / "reports" / "phase3_latency" / "curve.json").read_text())
    pts = [(r["k"], r["p95"], r["ndcg@10"]) for r in curve["curve"]]
    w, h = 760, 400
    left, right, top, bottom = 70, 150, 56, 60
    x_max = max(1600.0, max(p for _, p, _ in pts) * 1.05)
    y_lo, y_hi = 0.44, 0.50
    lo_n, hi_n = min(n for *_, n in pts), max(n for *_, n in pts)
    if lo_n < y_lo or hi_n > y_hi:  # keep the axis honest if the data moves
        y_lo, y_hi = round(lo_n - 0.01, 2), round(hi_n + 0.01, 2)

    def sx(ms: float) -> float:
        return left + ms / x_max * (w - left - right)

    def sy(v: float) -> float:
        return top + (y_hi - v) / (y_hi - y_lo) * (h - top - bottom)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" '
        f'height="{h}" role="img" aria-labelledby="title desc">',
        '<title id="title">Latency vs quality: cross-encoder rerank depth</title>',
        '<desc id="desc">'
        + escape("; ".join(f"depth {k}: p95 {p:.0f} ms, NDCG@10 {n:.4f}" for k, p, n in pts))
        + "</desc>",
        f"<style>{STYLE}</style>",
        f'<rect class="bg" width="{w}" height="{h}"/>',
        f'<text class="t1" x="{left}" y="24" font-size="16" font-weight="600">'
        "Quality vs latency as the cross-encoder reranks deeper</text>",
        f'<text class="t2" x="{left}" y="42" font-size="12">Cross-encoder rerank depth k; '
        "200 golden test queries, full retrieval, one laptop</text>",
    ]
    for v in nice_ticks(y_lo, y_hi, 0.01):
        y = sy(v)
        out.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(
            f'<text class="t2" x="{left - 8}" y="{y + 4:.1f}" font-size="12" '
            f'text-anchor="end">{v:.2f}</text>'
        )
    for v in nice_ticks(0, x_max, 400):
        x = sx(v)
        out.append(
            f'<text class="t2" x="{x:.1f}" y="{h - bottom + 18}" font-size="12" '
            f'text-anchor="middle">{v:.0f}</text>'
        )
    out.append(
        f'<line class="axis" x1="{left}" x2="{w - right}" y1="{h - bottom}" y2="{h - bottom}"/>'
    )
    out.append(
        f'<text class="t2" x="{(left + w - right) / 2}" y="{h - 16}" font-size="12" '
        'text-anchor="middle">p95 latency of the whole pipeline (ms)</text>'
    )
    out.append(
        f'<text class="t2" x="18" y="{(top + h - bottom) / 2}" font-size="12" '
        f'text-anchor="middle" transform="rotate(-90 18 {(top + h - bottom) / 2})">'
        "NDCG@10</text>"
    )
    path = " ".join(
        f"{'M' if i == 0 else 'L'}{sx(p):.1f},{sy(n):.1f}" for i, (_, p, n) in enumerate(pts)
    )
    out.append(f'<path class="line" d="{path}"/>')
    for i, (k, p, n) in enumerate(pts):
        x, y = sx(p), sy(n)
        served = k == 0
        # labels sit right of the point; drop them below when the line leaves the point at a
        # shallow angle (it would run through the text otherwise)
        dy = 4.0
        if i + 1 < len(pts):
            nx, ny = sx(pts[i + 1][1]), sy(pts[i + 1][2])
            if abs(ny - y) < 0.5 * abs(nx - x):
                dy = 22.0
        label = "k = 0 · served" if served else f"k = {k}"
        out.append(
            f'<circle class="dot{" sel" if served else ""}" cx="{x:.1f}" cy="{y:.1f}" r="5">'
            f"<title>depth {k}: p95 {p:.0f} ms, NDCG@10 {n:.4f}</title></circle>"
        )
        out.append(
            f'<text class="t1" x="{x + 12:.1f}" y="{y + dy:.1f}" font-size="12" '
            f'font-weight="{600 if served else 400}">{label}</text>'
        )
        out.append(
            f'<text class="t2" x="{x + 12:.1f}" y="{y + dy + 14:.1f}" font-size="11">'
            f"{n:.3f} · {p:.0f} ms</text>"
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


CHARTS = {"latency-vs-quality.svg": latency_vs_quality}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    stale = []
    for name, build in CHARTS.items():
        path, svg = OUT / name, build()
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != svg:
                stale.append(name)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(svg, encoding="utf-8")
            print(f"-> {path}")
    if stale:
        print(f"charts out of date: {stale}; run `uv run python jobs/render_charts.py`")
        sys.exit(1)
