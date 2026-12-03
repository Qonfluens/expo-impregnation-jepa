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
    main = read_csv(ROOT / "learn" / "outputs" / "results_table.csv")
    abl = read_csv(ROOT / "learn" / "outputs_ablation" / "results_table.csv")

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
    j = json.load(open(ROOT / "learn" / "outputs" / "jepa_metrics.json"))["jepa"]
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f1, picks = fig_individuals()
    (OUT / "individuals.svg").write_text(f1)
    (OUT / "hair_kinetics.svg").write_text(fig_hair(picks))
    (OUT / "spearman.svg").write_text(fig_results())
    (OUT / "effective_rank.svg").write_text(fig_rank())
    print("figures ->", OUT, [p.name for p in sorted(OUT.glob("*.svg"))])


if __name__ == "__main__":
    main()
