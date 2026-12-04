#!/usr/bin/env python3
"""Benchmark of the models across scenarios: table (CSV) and grouped bar chart (SVG).

    .venv/bin/python tools/make_benchmark.py

Reads the block-CV outputs of learn/ (one folder per scenario, see SCENARIOS)
and writes learn/outputs_benchmark.csv and learn/figures/benchmark.svg.

Metric: within-substance Spearman correlation with the true log hair
concentration on the held-out block, mean over the 8 folds, at a fixed label
budget. Models:
- MIND GLM: the 12 buffers, plus the substance-specific buffers when the
  scenario has a substance map (Stan, censored GLM);
- JEPA: ensemble of 6 seeds (mean prediction, linear Tobit head), target view
  with the deposit read from the analyst's map (never the true deposit);
- CNN: supervised CNN, Tobit loss, same label budget;
- oracle: censored GLM on the true mean external exposure (ceiling).
The CNN does not use the target view: for the scenarios whose JEPA runs skipped
it, it comes from the run with the same data and the true-deposit target.
"""
from __future__ import annotations

import csv
import glob
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
L = ROOT / "learn"
D = "2026-12-04"

# name, group, JEPA folder (analyst target), folder holding the CNN, MIND model
SCENARIOS = [
    ("No substance map", "Crop-level practice", f"outputs_cv_ta-nochannel-{D}", "outputs_cv", "stan_mind"),
    ("Exact calendar", "Crop-level practice", f"outputs_cv_ta-exact-{D}", f"outputs_cv_subch-{D}", "stan_mind_sub"),
    ("Dates unknown", "Crop-level practice", f"outputs_cv_ta-nodates-{D}", f"outputs_cv_deg-nodates-{D}", "stan_mind_sub"),
    ("Date error 10 d", "Crop-level practice", f"outputs_cv_ta-jitter10-{D}", f"outputs_cv_deg-jitter10-{D}", "stan_mind_sub"),
    ("Dose error", "Crop-level practice", f"outputs_cv_ta-dose1-{D}", f"outputs_cv_deg-dose1-{D}", "stan_mind_sub"),
    ("30 % parcels missing", "Crop-level practice", f"outputs_cv_ta-missing30-{D}", f"outputs_cv_deg-missing30-{D}", "stan_mind_sub"),
    ("Regional use only", "Crop-level practice", f"outputs_cv_ta-region-{D}", f"outputs_cv_deg-region-{D}", "stan_mind_sub"),
    ("Combined degradations", "Crop-level practice", f"outputs_cv_ta-realistic-{D}", f"outputs_cv_deg-realistic-{D}", "stan_mind_sub"),
    ("No substance map", "Farm-level practice", f"outputs_cv_fa-none-{D}", None, "stan_mind"),
    ("Crop calendar", "Farm-level practice", f"outputs_cv_fa-crop-{D}", None, "stan_mind_sub"),
    ("Sales downscaled", "Farm-level practice", f"outputs_cv_fa-sales-{D}", None, "stan_mind_sub"),
    ("Sales, 3 km2 municipalities", "Farm-level practice", f"outputs_cv_fa-sales-c3-{D}", None, "stan_mind_sub"),
    ("Sales, compact farms", "Farm-level practice", f"outputs_cv_fa-sales-r300-{D}", None, "stan_mind_sub"),
    ("True parcel practice", "Farm-level practice", f"outputs_cv_fa-truth-{D}", None, "stan_mind_sub"),
]
MODELS = [("mind", "MIND GLM (buffers)"), ("jepa", "JEPA ensemble + GLM"), ("cnn", "Supervised CNN")]
COLORS = {"mind": "#257de0", "jepa": "#f47230", "cnn": "#00b894"}       # categorical slots 1-3 (validated)
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e5e5e5", "#ffffff"
BUDGETS = ["50", "200", "1500"]


def stan_rows(folder):
    rows = []
    for f in sorted(glob.glob(str(L / folder / "fold_*" / "stan_results.csv"))):
        rows += list(csv.DictReader(open(f)))
    return rows


def mean_over_folds(rows, model, n, key="spearman_within_substance"):
    v = [float(r[key]) for r in rows if r["model"] == model and r["n_labels"] == n]
    return (st.mean(v), st.stdev(v), len(v)) if len(v) >= 2 else (None, None, len(v))


def jepa_ensemble(folder, n):
    f = L / folder / "seeds_results.csv"
    if not f.exists():
        return None, None, 0
    v = [float(r["spearman_within_substance"]) for r in csv.DictReader(open(f))
         if r["model"] == "jepa_ensemble" and r["head"] == "linear" and r["n_labels"] == n]
    return (st.mean(v), st.stdev(v), len(v)) if len(v) >= 2 else (None, None, len(v))


def collect():
    out = []
    for name, group, jf, cf, mind in SCENARIOS:
        jr = stan_rows(jf)
        if not jr:
            continue
        cr = stan_rows(cf) if cf else jr
        for n in BUDGETS:
            vals = {"mind": mean_over_folds(jr, mind, n), "jepa": jepa_ensemble(jf, n),
                    "cnn": mean_over_folds(cr, "cnn_tobit", n),
                    "oracle": mean_over_folds(jr, "stan_oracle_exposure", "200")}
            for m, (mu, sd, k) in vals.items():
                out.append({"group": group, "scenario": name, "model": m, "n_labels": n,
                            "spearman_within_substance_mean": "" if mu is None else round(mu, 4),
                            "sd_over_folds": "" if sd is None else round(sd, 4), "n_folds": k})
    return out


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bar_path(x, y0, w, h, r=4):
    """Column growing up from baseline y0, rounded data end (top), square at the baseline."""
    if h <= 0:
        return ""
    r = min(r, h, w / 2)
    top = y0 - h
    return (f"M{x:.1f},{y0:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} V{y0:.1f} Z")


def svg(rows, n_labels):
    get = {(r["scenario"], r["group"], r["model"]): r["spearman_within_substance_mean"]
           for r in rows if r["n_labels"] == n_labels}
    scen = [(s, g) for s, g, *_ in SCENARIOS if (s, g, "mind") in get]
    bw, gap, inner = 16, 2, 26                       # bar width, gap between touching bars, gap between groups
    gw = 3 * bw + 2 * gap
    left, right, top, bottom = 70, 40, 108, 150
    sep = 28                                          # extra space between the two practice groups
    groups = [g for _, g in scen]
    n_sep = sum(1 for i in range(1, len(groups)) if groups[i] != groups[i - 1])
    W = left + right + len(scen) * (gw + inner) + n_sep * sep
    H_plot = 300
    H = top + H_plot + bottom
    y = lambda v: top + H_plot * (1 - v)              # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
         f'aria-label="Within-substance Spearman by scenario and model, {n_labels} labels">',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
         f'<text x="{left}" y="26" font-size="16" font-weight="600" fill="{TEXT}">'
         f'Ranking of individuals within a substance, {n_labels} labels (block CV, mean of 8 folds)</text>',
         f'<text x="{left}" y="46" font-size="12" fill="{TEXT2}">Spearman correlation with the true log hair '
         f'concentration on held-out blocks; black tick: oracle (true external exposure).</text>',
         f'<text x="{left}" y="62" font-size="12" fill="{TEXT2}">JEPA target view built from the analyst map, '
         f'never from the true deposit. Values: learn/outputs_benchmark.csv.</text>']
    # legend (above the plot, one row)
    lx = left
    for m, lab in MODELS + [("oracle", "Oracle (ceiling)")]:
        if m == "oracle":
            o.append(f'<line x1="{lx}" y1="84" x2="{lx + 14}" y2="84" stroke="{TEXT}" stroke-width="2"/>')
        else:
            o.append(f'<rect x="{lx}" y="78" width="12" height="12" rx="3" fill="{COLORS[m]}"/>')
        o.append(f'<text x="{lx + 19}" y="88" font-size="12" fill="{TEXT}">{esc(lab)}</text>')
        lx += 19 + 7.2 * len(lab) + 22
    # grid + y axis
    for v in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        o.append(f'<line x1="{left}" y1="{y(v):.1f}" x2="{W - right}" y2="{y(v):.1f}" stroke="{GRID}" '
                 f'stroke-width="1"/>')
        o.append(f'<text x="{left - 8}" y="{y(v) + 4:.1f}" font-size="11" fill="{TEXT2}" '
                 f'text-anchor="end">{v:.1f}</text>')
    # bars
    x = left + inner / 2
    group_spans = {}
    for i, (s, g) in enumerate(scen):
        if i and g != scen[i - 1][1]:
            x += sep
        gx0 = x
        for j, (m, lab) in enumerate(MODELS):
            v = get.get((s, g, m), "")
            if v == "":
                continue
            bx = x + j * (bw + gap)
            o.append(f'<path d="{bar_path(bx, y(0), bw, H_plot * float(v))}" fill="{COLORS[m]}">'
                     f'<title>{esc(s)} ({esc(g)}), {esc(lab)}: {float(v):.2f}</title></path>')
        ov = get.get((s, g, "oracle"), "")
        if ov != "":
            o.append(f'<line x1="{x - 3:.1f}" y1="{y(float(ov)):.1f}" x2="{x + gw + 3:.1f}" '
                     f'y2="{y(float(ov)):.1f}" stroke="{TEXT}" stroke-width="2">'
                     f'<title>{esc(s)} ({esc(g)}), oracle: {float(ov):.2f}</title></line>')
        cx = x + gw / 2
        o.append(f'<text transform="translate({cx:.1f},{y(0) + 12:.1f}) rotate(-40)" font-size="11" '
                 f'fill="{TEXT}" text-anchor="end">{esc(s)}</text>')
        group_spans.setdefault(g, [gx0, x + gw])[1] = x + gw
        x += gw + inner
    o.append(f'<line x1="{left}" y1="{y(0):.1f}" x2="{W - right}" y2="{y(0):.1f}" stroke="{TEXT2}" '
             f'stroke-width="1"/>')
    for g, (a, b) in group_spans.items():
        yy = H - 18
        o.append(f'<line x1="{a:.1f}" y1="{yy - 12}" x2="{b:.1f}" y2="{yy - 12}" stroke="{TEXT2}" stroke-width="1"/>')
        o.append(f'<text x="{(a + b) / 2:.1f}" y="{yy + 2}" font-size="12" fill="{TEXT}" '
                 f'text-anchor="middle">{esc("Truth: " + g.lower())}</text>')
    o.append("</svg>")
    return "\n".join(o)


def main():
    rows = collect()
    with open(L / "outputs_benchmark.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (L / "figures").mkdir(exist_ok=True)
    for n in ("50", "200"):
        (L / "figures" / f"benchmark_N{n}.svg").write_text(svg(rows, n))
    print(f"-> {L / 'outputs_benchmark.csv'}, {L / 'figures'}/benchmark_N50.svg, benchmark_N200.svg "
          f"({len({r['scenario'] + r['group'] for r in rows})} scenarios)")


if __name__ == "__main__":
    main()
