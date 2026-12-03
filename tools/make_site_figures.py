"""Build the SVG figures of the GitHub Pages logbook (docs/figures/).

Reads data/ (generator outputs) and learn/outputs*/ (JEPA + Stan results).
Only numpy is needed: rasters are embedded in the SVG as base64 PNG.

    .venv/bin/python tools/make_site_figures.py
"""
import base64
import csv
import json
import struct
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

DEEP, TEAL, SEA, MINT = "#0C3542", "#135568", "#208A8B", "#8ECBB4"
INK_SOFT, LINE, SOFT = "#46606A", "#D6E0DE", "#EEF2F1"
ACCENT = "#C9732B"  # warm accent, used sparingly (deposit, ablation)
FONT = 'font-family="Jost, system-ui, sans-serif"'


# ---------------------------------------------------------------- helpers
def png_b64(rgb):
    """uint8 [H, W, 3] -> base64 PNG."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def ramp(v, stops):
    """v in [0,1] -> rgb using colour stops."""
    cols = np.array([hex2rgb(s) for s in stops])
    x = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    t = (x - i)[..., None]
    return (cols[i] * (1 - t) + cols[i + 1] * t).astype(np.uint8)


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'width="{w}" height="{h}" {FONT} font-size="13" fill="{DEEP}">\n{body}\n</svg>\n')


def text(x, y, s, anchor="start", size=13, color=DEEP, weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}" font-weight="{weight}">{s}</text>')


def nice_ticks(lo, hi, n=5):
    step = 10 ** np.floor(np.log10((hi - lo) / n))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    return np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- figure 1
def fig_individuals():
    meta = read_csv(ROOT / "data" / "metadata.csv")
    P = np.load(ROOT / "data" / "patches.npy", mmap_mode="r")
    T = np.load(ROOT / "data" / "trajectories.npy", mmap_mode="r")
    # one female and one male of block 0, observed, with a typical nightly distance
    # (within 20 % of the median of their sex) and the most structured surroundings
    picks = []
    for sex in ("F", "M"):
        rows = [r for r in meta if r["sex"] == sex and r["block"] == "0" and r["is_censored"] == "0"]
        d = np.array([float(r["mean_dist_night_m"]) for r in rows])
        ok = [r for r, di in zip(rows, d) if abs(di - np.median(d)) < 0.2 * np.median(d)]
        score = [float(np.std(P[int(r["id"]), 0])) + float(np.mean(P[int(r["id"]), 1])) for r in ok]
        picks.append(ok[int(np.argmax(score))])

    S, pad, gap = 230, 16, 40
    W = pad * 2 + 2 * S + gap
    rowh = S + 70
    body = []
    for k, r in enumerate(picks):
        i = int(r["id"])
        y0 = 24 + k * rowh
        hs = P[i, 0].astype(float)
        hedge = P[i, 1].astype(float)
        ppp = P[i, 2].astype(float)
        rgb_hs = ramp((hs - 0.3) / 0.7, ["#FFFFFF", "#D3EBE2", MINT, SEA])
        rgb_hs[hedge > 0.5] = hex2rgb(DEEP).astype(np.uint8)
        rgb_pp = ramp(np.log1p(ppp) / np.log1p(np.percentile(P[:200, 2], 99.5)),
                      ["#FFFFFF", "#F3DCC6", ACCENT, "#7A3E12"])
        sex = "female" if r["sex"] == "F" else "male"
        body.append(text(pad, y0 - 6, f"Individual {i} ({sex}, {r['substance']}) — "
                         f"{float(r['mean_dist_night_m']):.0f} m per night, "
                         f"home range {float(r['home_range_ha']):.2f} ha", weight=500))
        xy = np.asarray(T[i, :, :2], float)
        act = np.asarray(T[i, :, 4], float) > 0
        pts = xy[act]
        for j, (img, lab) in enumerate([(rgb_hs, "habitat suitability (dark: hedge, white: road)"),
                                        (rgb_pp, "observed pesticide deposit")]):
            x0 = pad + j * (S + gap)
            body.append(f'<image x="{x0}" y="{y0}" width="{S}" height="{S}" '
                        f'style="image-rendering:pixelated" href="data:image/png;base64,{png_b64(img)}"/>')
            sc = S / 128.0
            for px, py in pts:
                body.append(f'<circle cx="{x0 + (64 + px) * sc:.1f}" cy="{y0 + (64 + py) * sc:.1f}" r="1.6" '
                            f'fill="{DEEP}" fill-opacity="0.55"/>')
            body.append(f'<circle cx="{x0 + S / 2}" cy="{y0 + S / 2}" r="4" fill="#FFFFFF" '
                        f'stroke="{DEEP}" stroke-width="2"/>')
            body.append(f'<rect x="{x0}" y="{y0}" width="{S}" height="{S}" fill="none" stroke="{LINE}"/>')
            body.append(text(x0, y0 + S + 18, lab, size=12, color=INK_SOFT))
        # scale bar 50 m
        sb = 50 * S / 128
        xs = pad + 2 * S + gap - sb - 8
        body.append(f'<line x1="{xs}" y1="{y0 + S - 10}" x2="{xs + sb}" y2="{y0 + S - 10}" '
                    f'stroke="{DEEP}" stroke-width="3"/>')
        body.append(text(xs + sb / 2, y0 + S - 15, "50 m", "middle", 11))
    body.insert(0, '<rect width="100%" height="100%" fill="#FFFFFF"/>')
    return svg(W, 24 + 2 * rowh - 20, "\n".join(body)), picks


# ---------------------------------------------------------------- figure 2
def fig_hair(picks):
    T = np.load(ROOT / "data" / "trajectories.npy", mmap_mode="r")
    W, H, ml, mr, mt, mb = 520, 230, 56, 16, 16, 40
    pw, ph = W - ml - mr, H - mt - mb
    series = []
    for r, col in zip(picks, (SEA, TEAL)):
        i = int(r["id"])
        series.append((np.asarray(T[i, :, 7], float), np.asarray(T[i, :, 5], float), col, r))
    n = series[0][0].size
    lo_ = np.log10(max(min(s[0][s[0] > 0].min() for s in series), 1e-3))
    hi_ = np.log10(max(s[0].max() for s in series)) + 0.1
    Y = lambda v: mt + ph - (np.log10(max(v, 10 ** lo_)) - lo_) / (hi_ - lo_) * ph
    body = [f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="{LINE}"/>']
    for d in range(0, 31, 5):
        x = ml + d * 24 / n * pw
        body.append(f'<line x1="{x:.1f}" y1="{mt + ph}" x2="{x:.1f}" y2="{mt + ph + 4}" stroke="{INK_SOFT}"/>')
        body.append(text(x, mt + ph + 17, str(d), "middle", 11, INK_SOFT))
    body.append(text(ml + pw / 2, H - 4, "days since 1 May", "middle", 12, INK_SOFT))
    for e in range(int(np.ceil(lo_)), int(np.floor(hi_)) + 1):
        y = Y(10.0 ** e)
        body.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="{SOFT}"/>')
        body.append(text(ml - 6, y + 4, f"{10.0 ** e:g}", "end", 11, INK_SOFT))
    body.append(f'<text transform="translate(14,{mt + ph / 2}) rotate(-90)" text-anchor="middle" '
                f'font-size="12" fill="{INK_SOFT}">hair concentration (a.u., log)</text>')
    for k, (c, dep, col, r) in enumerate(series):
        pts = " ".join(f"{ml + t / (n - 1) * pw:.1f},{Y(v):.1f}" for t, v in enumerate(c))
        body.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        lab = f"individual {r['id']} ({'F' if r['sex'] == 'F' else 'M'}, {r['substance']})"
        body.append(f'<line x1="{ml + pw - 210}" y1="{mt + ph - 36 + k * 18}" x2="{ml + pw - 190}" y2="{mt + ph - 36 + k * 18}" '
                    f'stroke="{col}" stroke-width="2"/>')
        body.append(text(ml + pw - 184, mt + ph - 32 + k * 18, lab, size=12))
    body.insert(0, '<rect width="100%" height="100%" fill="#FFFFFF"/>')
    return svg(W, H, "\n".join(body))


# ---------------------------------------------------------------- figure 3
def fig_results():
    main = read_csv(ROOT / "learn" / "outputs_single_privileged" / "results_table.csv")
    abl = read_csv(ROOT / "learn" / "outputs_single_honest" / "results_table.csv")

    def pick(rows, prefix):
        return [float(r["spearman_true"]) for r in rows if r["model"].startswith(prefix)]

    groups = [
        ("Chemistry + sex only", pick(main, "Stan: chem"), MINT),
        ("MIND buffers + chemistry", pick(main, "Stan: MIND"), SEA),
        ("JEPA ŝ + chemistry (full target view)", pick(main, "Stan: JEPA"), TEAL),
        ("JEPA ŝ + chemistry (ablation: no internal conc.)", pick(abl, "Stan: JEPA"), ACCENT),
        ("Supervised CNN, Tobit (1 500 labels)", pick(main, "CNN supervised, Tobit"), DEEP),
    ]
    W, lw, mr, rowh, mt = 620, 300, 24, 34, 14
    pw = W - lw - mr
    lo, hi = 0.4, 0.85
    H = mt + rowh * len(groups) + 44
    X = lambda v: lw + (v - lo) / (hi - lo) * pw
    body = ['<rect width="100%" height="100%" fill="#FFFFFF"/>']
    for t in nice_ticks(lo, hi, 5):
        body.append(f'<line x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt + rowh * len(groups)}" stroke="{SOFT}"/>')
        body.append(text(X(t), mt + rowh * len(groups) + 16, f"{t:.1f}", "middle", 11, INK_SOFT))
    body.append(text(lw + pw / 2, H - 6, "Spearman correlation with true log concentration (test block)",
                     "middle", 12, INK_SOFT))
    for k, (lab, vals, col) in enumerate(groups):
        y = mt + rowh * k + rowh / 2
        body.append(text(lw - 12, y + 4, lab, "end", 13))
        if len(vals) > 1:
            body.append(f'<line x1="{X(min(vals)):.1f}" y1="{y}" x2="{X(max(vals)):.1f}" y2="{y}" '
                        f'stroke="{col}" stroke-width="2" stroke-opacity="0.5"/>')
        for v in vals:
            body.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="5" fill="{col}"><title>{v:.3f}</title></circle>')
        m = float(np.mean(vals))
        body.append(f'<line x1="{X(m):.1f}" y1="{y - 9}" x2="{X(m):.1f}" y2="{y + 9}" stroke="{DEEP}" stroke-width="2"/>')
    return svg(W, H, "\n".join(body))


# ---------------------------------------------------------------- figure 4
def fig_rank():
    j = json.load(open(ROOT / "learn" / "outputs_single_privileged" / "jepa_metrics.json"))["jepa"]
    W, H, ml, mr, mt, mb = 520, 220, 44, 16, 14, 40
    pw, ph = W - ml - mr, H - mt - mb
    ne = len(j["0"]["history"])
    X = lambda e: ml + (e - 1) / (ne - 1) * pw
    Y = lambda v: mt + ph - v / 8 * ph
    body = ['<rect width="100%" height="100%" fill="#FFFFFF"/>',
            f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="{LINE}"/>']
    for t in range(0, 9, 2):
        body.append(f'<line x1="{ml}" y1="{Y(t):.1f}" x2="{ml + pw}" y2="{Y(t):.1f}" stroke="{SOFT}"/>')
        body.append(text(ml - 6, Y(t) + 4, str(t), "end", 11, INK_SOFT))
    for e in (1, 5, 10, 15, 20, 25):
        body.append(text(X(e), mt + ph + 16, str(e), "middle", 11, INK_SOFT))
    body.append(text(ml + pw / 2, H - 4, "epoch", "middle", 12, INK_SOFT))
    body.append(text(ml + 6, Y(8) + 14, "isotropic use of the 8 dimensions = 8, collapse = 1", size=11, color=INK_SOFT))
    for s, col in zip(("0", "1", "2"), (MINT, SEA, TEAL)):
        h = j[s]["history"]
        pts = " ".join(f"{X(r['epoch']):.1f},{Y(r['val_eff_rank_shat']):.1f}" for r in h)
        body.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        k = int(s)
        body.append(f'<line x1="{ml + 12 + k * 70}" y1="{Y(6.6):.1f}" x2="{ml + 32 + k * 70}" y2="{Y(6.6):.1f}" '
                    f'stroke="{col}" stroke-width="2"/>')
        body.append(text(ml + 37 + k * 70, Y(6.6) + 4, f"seed {s}", size=11))
    return svg(W, H, "\n".join(body))


# ------------------------------------------------- entry 2: cross-validation
CV = ROOT / "learn" / "outputs_cv"
CURVE = [("stan_chem", "chemistry + sex", MINT), ("stan_mind", "MIND buffers", SEA),
         ("stan_jepa_honest_s0", "JEPA ŝ, seed 0", TEAL), ("stan_jepa_honest_s1", "JEPA ŝ, seed 1", "#7FA3AE"),
         ("cnn_tobit", "supervised CNN (Tobit)", ACCENT)]


def cv_rows():
    rows = read_csv(CV / "cv_results.csv")
    for r in rows:
        r["model_group"] = r["model"]
    return rows


def fold_means(rows, group, n, metric):
    """Per-fold value (JEPA seeds averaged within a fold)."""
    by = {}
    for r in rows:
        if r["model_group"] == group and int(r["n_labels"]) == n:
            by.setdefault(r["fold"], []).append(float(r[metric]))
    return [float(np.mean(v)) for v in by.values()]


def fig_budget():
    rows = cv_rows()
    ns = sorted({int(r["n_labels"]) for r in rows if r["model_group"] == "stan_mind"})
    panels = [("spearman_within_substance", "within-substance Spearman", (0.0, 1.0)),
              ("rmse_true", "RMSE (log scale)", None),
              ("width90", "width of the 90 % interval", None)]
    pw_, ph, ml, gap, mt, mb = 200, 170, 44, 34, 30, 80
    W = ml + len(panels) * (pw_ + gap)
    H = mt + ph + mb
    lx = lambda n, x0: x0 + (np.log(n) - np.log(ns[0])) / (np.log(ns[-1]) - np.log(ns[0])) * pw_
    body = ['<rect width="100%" height="100%" fill="#FFFFFF"/>']
    for p, (metric, title, rng) in enumerate(panels):
        x0 = ml + p * (pw_ + gap)
        stats = {g: [(n, fold_means(rows, g, n, metric)) for n in ns] for g, _, _ in CURVE}
        vals = [v for g in stats for _, vv in stats[g] for v in vv]
        lo, hi = rng if rng else (min(vals) * 0.9, max(vals) * 1.05)
        Y = lambda v: mt + ph - (v - lo) / (hi - lo) * ph
        body.append(f'<rect x="{x0}" y="{mt}" width="{pw_}" height="{ph}" fill="none" stroke="{LINE}"/>')
        body.append(text(x0, mt - 10, title, size=12, weight=500))
        for t in nice_ticks(lo, hi, 4):
            body.append(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x0 + pw_}" y2="{Y(t):.1f}" stroke="{SOFT}"/>')
            body.append(text(x0 - 5, Y(t) + 4, f"{t:g}", "end", 10, INK_SOFT))
        for n in ns:
            body.append(text(lx(n, x0), mt + ph + 14, str(n), "middle", 10, INK_SOFT))
        body.append(text(x0 + pw_ / 2, mt + ph + 30, "labelled individuals N", "middle", 11, INK_SOFT))
        for g, _, col in CURVE:
            m = [(n, np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0) for n, v in stats[g] if v]
            if not m:
                continue
            band = [f"{lx(n, x0):.1f},{Y(a + s):.1f}" for n, a, s in m] + \
                   [f"{lx(n, x0):.1f},{Y(a - s):.1f}" for n, a, s in reversed(m)]
            body.append(f'<polygon points="{" ".join(band)}" fill="{col}" fill-opacity="0.12"/>')
            body.append(f'<polyline points="{" ".join(f"{lx(n, x0):.1f},{Y(a):.1f}" for n, a, _ in m)}" '
                        f'fill="none" stroke="{col}" stroke-width="2"/>')
            for n, a, _ in m:
                body.append(f'<circle cx="{lx(n, x0):.1f}" cy="{Y(a):.1f}" r="2.6" fill="{col}"/>')
    for k, (_, lab, col) in enumerate(CURVE):
        x = ml + (k % 3) * 220
        yl = H - 30 + (k // 3) * 18
        body.append(f'<line x1="{x}" y1="{yl}" x2="{x + 18}" y2="{yl}" stroke="{col}" stroke-width="2.5"/>')
        body.append(text(x + 23, yl + 4, lab, size=11))
    return svg(W, H, "\n".join(body))


def dot_rows(groups, xlabel, lo, hi, W=640, lw=300, legend=None):
    mr, rowh, mt = 24, 28, 10
    pw = W - lw - mr
    H = mt + rowh * len(groups) + 40
    X = lambda v: lw + (v - lo) / (hi - lo) * pw
    body = ['<rect width="100%" height="100%" fill="#FFFFFF"/>']
    for t in nice_ticks(lo, hi, 5):
        body.append(f'<line x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt + rowh * len(groups)}" stroke="{SOFT}"/>')
        body.append(text(X(t), mt + rowh * len(groups) + 15, f"{t + 0:g}", "middle", 11, INK_SOFT))
    body.append(text(lw + pw / 2, H - 6, xlabel, "middle", 12, INK_SOFT))
    if legend:
        for k, (lab, col) in enumerate(legend):
            body.append(f'<circle cx="{lw + 8 + k * 150}" cy="{mt + 8}" r="4" fill="{col}"/>')
            body.append(text(lw + 16 + k * 150, mt + 12, lab, size=11.5))
    for k, (lab, vals, col) in enumerate(groups):
        y = mt + rowh * k + rowh / 2
        if lab.startswith("—"):
            body.append(text(12, y + 5, lab[1:].strip(), size=12, color=INK_SOFT, weight=500))
            continue
        body.append(text(lw - 16, y + 4, lab, "end", 12.5))
        series = vals if vals and isinstance(vals[0], tuple) else [(vals, col)]
        for vv, cc in series:
            if not vv:
                continue
            body.append(f'<line x1="{X(min(vv)):.1f}" y1="{y}" x2="{X(max(vv)):.1f}" y2="{y}" '
                        f'stroke="{cc}" stroke-width="2" stroke-opacity="0.35"/>')
            for v in vv:
                body.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="3.5" fill="{cc}" fill-opacity="0.75"/>')
            m = float(np.mean(vv))
            body.append(f'<line x1="{X(m):.1f}" y1="{y - 8}" x2="{X(m):.1f}" y2="{y + 8}" stroke="{DEEP}" '
                        f'stroke-width="2.2"><title>{m:.3f}</title></line>')
    return svg(W, H, "\n".join(body))


def fig_controls(n=200, metric="spearman_within_substance"):
    rows = cv_rows()
    g = lambda m: fold_means(rows, m, n, metric)
    groups = [("— references", [], None),
              ("chemistry + sex", g("stan_chem"), MINT),
              ("substance identity + sex", g("stan_substance"), MINT),
              ("— landscape representations (+ chemistry)", [], None),
              ("MIND 20 / 100 m (local extent)", g("stan_mind_local"), SEA),
              ("MIND 20 / 100 / 500 m", g("stan_mind"), SEA),
              ("JEPA ŝ, 128 m patch, seed 0", g("stan_jepa_honest_s0"), TEAL),
              ("JEPA ŝ, 128 m patch, seed 1", g("stan_jepa_honest_s1"), "#7FA3AE"),
              ("JEPA ŝ, 128 m + 512 m patches, seed 0", g("stan_jepa_multiscale"), TEAL),
              ("MIND + JEPA ŝ (seed 0)", g("stan_mind_plus_jepa_honest"), TEAL),
              (f"supervised CNN, {n} labels", g("cnn_tobit"), ACCENT),
              ("— controls and ceilings (not usable in the field)", [], None),
              ("JEPA ŝ, leaky target view (c_hair), seed 0", g("stan_jepa_privileged"), "#9AA9AE"),
              ("oracle: true mean external exposure", g("stan_oracle_exposure"), DEEP),
              ("oracle: exposure + true TK rates", g("stan_oracle_exposure_tk"), DEEP)]
    return dot_rows(groups, f"within-substance Spearman, held-out block (N = {n}, dot = fold)", -0.2, 1.0,
                    W=660, lw=320)


def fig_design():
    rows = read_csv(ROOT / "learn" / "outputs_design" / "design_results.csv")
    design = json.load(open(ROOT / "config" / "design_oat.json"))
    groups = [("— baseline (default configuration)", [], None)]

    def vals(factor, level, model):
        return [float(r["spearman_within_substance"]) for r in rows
                if r["factor"] == factor and r["level"] == level and r["model"] == model]

    pair = lambda f, lv: [(vals(f, lv, "mind"), SEA), (vals(f, lv, "oracle_exp"), DEEP)]
    groups[0] = ("— baseline", [], None)
    groups.append((f"default", pair("base", "base"), None))
    for key, f in design["factors"].items():
        groups.append((f"— {f['label']}", [], None))
        for lv in f["levels"]:
            groups.append((f"{lv}", pair(key, str(lv)), None))
    return dot_rows(groups, "within-substance Spearman (N = 200, dot = fold × replicate)", 0.0, 1.0, W=640, lw=150,
                    legend=[("MIND buffers", SEA), ("oracle exposure", DEEP)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f1, picks = fig_individuals()
    (OUT / "individuals.svg").write_text(f1)
    (OUT / "hair_kinetics.svg").write_text(fig_hair(picks))
    (OUT / "spearman.svg").write_text(fig_results())
    (OUT / "effective_rank.svg").write_text(fig_rank())
    if (CV / "cv_results.csv").exists():
        (OUT / "cv_budget.svg").write_text(fig_budget())
        (OUT / "cv_controls.svg").write_text(fig_controls())
    if (ROOT / "learn" / "outputs_design" / "design_results.csv").exists():
        (OUT / "design.svg").write_text(fig_design())
    print("figures ->", OUT, [p.name for p in sorted(OUT.glob("*.svg"))])


if __name__ == "__main__":
    main()
