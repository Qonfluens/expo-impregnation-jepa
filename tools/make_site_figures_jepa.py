"""SVG figures of the logbook entries for RESULTS.md sections 8-17 (docs/figures/).

Reads learn/outputs_benchmark.csv (tools/make_benchmark.py) and the summaries of the
jc-region / jc-exact block CVs (learn/eval_seeds.py, learn/fit_stan_hier.R).
Same palette and helpers as tools/make_site_figures.py; only numpy is needed.

    .venv/bin/python tools/make_site_figures_jepa.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_site_figures import (ACCENT, DEEP, INK_SOFT, LINE, MINT, OUT, ROOT, SEA, SOFT, TEAL,  # noqa: E402
                               nice_ticks, read_csv, svg, text)

L = ROOT / "learn"
GREY = "#9AA9AE"
MODELS = [("mind", "MIND buffers (+ substance buffers)", MINT),
          ("jepa", "JEPA ensemble + GLM", TEAL),
          ("cnn", "supervised CNN", ACCENT)]


# ------------------------------------------------------------ dot rows by scenario
def scenario_rows(group, ns, title_of_n, scenarios=None, W=760, lw=210):
    """One row per scenario, one panel per label budget; dots = model means, tick = oracle."""
    rows = [r for r in read_csv(L / "outputs_benchmark.csv") if r["group"] == group]
    if scenarios is None:
        scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    val = {(r["scenario"], r["model"], int(r["n_labels"])): float(r["spearman_within_substance_mean"])
           for r in rows}
    gap, mt, rowh = 26, 54, 30
    pw = (W - lw - 20 - gap * (len(ns) - 1)) / len(ns)
    H = mt + rowh * len(scenarios) + 46
    body = ['<rect width="100%" height="100%" fill="#FFFFFF"/>']
    for k, (_, lab, col) in enumerate(MODELS):
        body.append(f'<circle cx="{26 + k * 215}" cy="12" r="5" fill="{col}"/>')
        body.append(text(35 + k * 215, 16, lab, size=11.5))
    body.append(f'<line x1="{26 + 3 * 215 - 10}" y1="6" x2="{26 + 3 * 215 - 10}" y2="18" stroke="{DEEP}" stroke-width="2.5"/>')
    body.append(text(26 + 3 * 215 - 3, 16, "oracle", size=11.5))
    for p, n in enumerate(ns):
        x0 = lw + p * (pw + gap)
        X = lambda v: x0 + v * pw
        body.append(text(x0 + pw / 2, mt - 10, title_of_n(n), "middle", 12, weight=500))
        for t in nice_ticks(0, 1, 5):
            body.append(f'<line x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt + rowh * len(scenarios)}" stroke="{SOFT}"/>')
            body.append(text(X(t), mt + rowh * len(scenarios) + 15, f"{t:g}", "middle", 10.5, INK_SOFT))
        for i, sc in enumerate(scenarios):
            y = mt + rowh * i + rowh / 2
            if p == 0:
                body.append(text(lw - 14, y + 4, sc, "end", 12.5))
            pts = [(val.get((sc, m, n)), col, lab) for m, lab, col in MODELS]
            pts = [q for q in pts if q[0] is not None]
            if pts:
                lo, hi = min(q[0] for q in pts), max(q[0] for q in pts)
                body.append(f'<line x1="{X(lo):.1f}" y1="{y}" x2="{X(hi):.1f}" y2="{y}" stroke="{LINE}" stroke-width="3"/>')
            orc = val.get((sc, "oracle", n)) or val.get((sc, "oracle", 200))
            if orc is not None:
                body.append(f'<line x1="{X(orc):.1f}" y1="{y - 8}" x2="{X(orc):.1f}" y2="{y + 8}" stroke="{DEEP}" stroke-width="2.5"/>')
            for v, col, lab in pts:
                body.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="5" fill="{col}" fill-opacity="0.9">'
                            f'<title>{lab}: {v:.2f}</title></circle>')
    body.append(text(lw + (W - lw - 20) / 2, H - 8, "within-substance Spearman, held-out blocks (mean of 8 folds)",
                     "middle", 12, INK_SOFT))
    return svg(W, int(H), "\n".join(body))


# ------------------------------------------------------------ label-budget curves
def summary(path, model, head, metric, mcol="model", hcol="head"):
    out = []
    for r in read_csv(path):
        if r[mcol] == model and r[hcol] == head:
            n = int(r["n_labels"])
            v = r.get(metric + "_mean", r.get(metric))
            out.append((n, float(v)))
    return sorted(out)


def curves(panels, series_legend, W=700, ph=200):
    """panels: [(title, ylabel, (lo, hi), hline, [(key, points), ...])]; series_legend: [(key, label, colour, dash)]."""
    style = {k: (c, d) for k, _, c, d in series_legend}
    ml, gap, mt = 46, 40, 34
    pw = (W - ml - 16 - gap * (len(panels) - 1)) / len(panels)
    nleg = len(series_legend)
    H = mt + ph + 46 + 18 * ((nleg + 1) // 2) + 6
    ns_all = [50, 100, 200, 400, 800, 1500]
    body = ['<rect width="100%" height="100%" fill="#FFFFFF"/>']
    for p, (title, ylab, (lo, hi), hline, series) in enumerate(panels):
        x0 = ml + p * (pw + gap)
        lx = lambda n: x0 + (np.log(n) - np.log(50)) / (np.log(1500) - np.log(50)) * pw
        Y = lambda v: mt + ph - (min(max(v, lo), hi) - lo) / (hi - lo) * ph
        body.append(f'<rect x="{x0:.1f}" y="{mt}" width="{pw:.1f}" height="{ph}" fill="none" stroke="{LINE}"/>')
        body.append(text(x0, mt - 12, title, size=12.5, weight=500))
        for t in nice_ticks(lo, hi, 5):
            body.append(f'<line x1="{x0:.1f}" y1="{Y(t):.1f}" x2="{x0 + pw:.1f}" y2="{Y(t):.1f}" stroke="{SOFT}"/>')
            body.append(text(x0 - 5, Y(t) + 4, f"{t:g}", "end", 10, INK_SOFT))
        if hline is not None:
            body.append(f'<line x1="{x0:.1f}" y1="{Y(hline):.1f}" x2="{x0 + pw:.1f}" y2="{Y(hline):.1f}" '
                        f'stroke="{DEEP}" stroke-dasharray="2 3"/>')
        for n in ns_all:
            body.append(text(lx(n), mt + ph + 14, f"{n:,}", "middle", 10, INK_SOFT))
        body.append(text(x0 + pw / 2, mt + ph + 30, ylab, "middle", 11, INK_SOFT))
        for key, pts in series:
            col, dash = style[key]
            pts = [(n if n > 0 else 1500, v) for n, v in pts]
            pts = sorted((min(n, 1500), v) for n, v in pts)
            da = ' stroke-dasharray="5 3"' if dash else ""
            body.append(f'<polyline points="{" ".join(f"{lx(n):.1f},{Y(v):.1f}" for n, v in pts)}" fill="none" '
                        f'stroke="{col}" stroke-width="2.2"{da}/>')
            for n, v in pts:
                off = v < lo or v > hi
                body.append(f'<circle cx="{lx(n):.1f}" cy="{Y(v):.1f}" r="{4 if off else 2.8}" '
                            f'fill="{"#FFFFFF" if off else col}" stroke="{col}"><title>N = {n}: {v:.2f}</title></circle>')
                if off:
                    body.append(text(lx(n) + 8, Y(v) - 8, f"{v:.0f} (off scale)", size=10, color=col))
    for k, (_, lab, col, dash) in enumerate(series_legend):
        x = ml + (k % 2) * 330
        y = mt + ph + 52 + (k // 2) * 18
        da = ' stroke-dasharray="5 3"' if dash else ""
        body.append(f'<line x1="{x}" y1="{y}" x2="{x + 20}" y2="{y}" stroke="{col}" stroke-width="2.5"{da}/>')
        body.append(text(x + 26, y + 4, lab, size=11.5))
    return svg(W, int(H), "\n".join(body))


def stan_mean(d, model, metric="spearman_within_substance"):
    """Mean over folds of a fit_stan_cv.R model, by label budget (the full pool counts as 1,500)."""
    by = {}
    for f in sorted(d.glob("fold_*/stan_results.csv")):
        for r in read_csv(f):
            if r["model"] == model:
                n = int(r["n_labels"])
                by.setdefault(1500 if n > 800 else n, []).append(float(r[metric]))
    return sorted((n, float(np.mean(v))) for n, v in by.items())


def jc(scen):
    return L / f"outputs_cv_jc-{scen}-2026-12-08"


def fig_pairing():
    sw = "spearman_within_substance"
    leg = [("mind", "MIND + substance buffers (Stan)", MINT, False),
           ("cnn", "supervised CNN", ACCENT, False),
           ("hon", "JEPA, honest target, linear head", GREY, False),
           ("cro", "JEPA, crop-resolved target, common slope", "#7FA3AE", True),
           ("hier", "JEPA, crop-resolved target, per-substance slopes (Stan)", TEAL, False),
           ("honst", "JEPA, honest target, common slope (Stan)", DEEP, True)]
    panels = []
    for scen, title in [("region", "Analyst map: regional use only"), ("exact", "Analyst map: exact crop calendar")]:
        d = jc(scen)
        s = d / "seeds_summary.csv"
        ser = [("mind", stan_mean(d, "stan_mind_sub")), ("cnn", summary(s, "cnn", "own", sw))]
        orc = np.mean([v for _, v in stan_mean(d, "stan_oracle_exposure")])
        if scen == "region":
            ser += [("hon", summary(s, "jepa_ensemble", "linear", sw)),
                    ("cro", summary(d / "stan_hier_crops_summary.csv", "jepacrops_ensemble", "pooled", sw))]
        else:
            ser += [("honst", summary(d / "stan_hier_honest_summary.csv", "jepahonest_ensemble", "pooled", sw))]
        ser += [("hier", summary(d / "stan_hier_crops_summary.csv", "jepacrops_ensemble", "hier", sw))]
        panels.append((title, "labelled individuals N (log scale)", (0.3, 1.0), orc, ser))
    return curves(panels, leg)


def fig_calibration():
    s = jc("region") / "seeds_summary.csv"
    h = jc("region") / "stan_hier_crops_summary.csv"
    leg = [("map", "per-substance slopes, single best fit (MAP)", GREY, True),
           ("hier", "per-substance slopes, full Bayesian fit (Stan)", TEAL, False),
           ("cnn", "supervised CNN", ACCENT, False)]
    panels = [("Does the 90 % interval hold the true value?", "labelled individuals N", (0.3, 1.0), 0.9,
               [("map", summary(s, "jepacrops_ensemble", "inter", "coverage90_true")),
                ("hier", summary(h, "jepacrops_ensemble", "hier", "coverage90_true")),
                ("cnn", summary(s, "cnn", "own", "coverage90_true"))]),
              ("Log predictive density (higher is better)", "labelled individuals N", (-3.2, -1.2), None,
               [("map", summary(s, "jepacrops_ensemble", "inter", "lpd_mean")),
                ("hier", summary(h, "jepacrops_ensemble", "hier", "lpd_mean")),
                ("cnn", summary(s, "cnn", "own", "lpd_mean"))])]
    return curves(panels, leg)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    crop_level = ["No substance map", "Exact calendar", "Dates unknown", "Date error 10 d", "Dose error",
                  "30 % parcels missing", "Regional use only", "Combined degradations"]
    (OUT / "maps.svg").write_text(scenario_rows("Crop-level practice", [50, 200],
                                                lambda n: f"{n} labelled individuals", crop_level))
    farm = ["No substance map", "Crop calendar", "Sales downscaled", "True parcel practice"]
    (OUT / "farms.svg").write_text(scenario_rows("Farm-level practice", [50, 200],
                                                 lambda n: f"{n} labelled individuals", farm))
    (OUT / "pairing.svg").write_text(fig_pairing())
    (OUT / "calibration.svg").write_text(fig_calibration())
    print("figures ->", OUT, "maps.svg farms.svg pairing.svg calibration.svg")


if __name__ == "__main__":
    main()
