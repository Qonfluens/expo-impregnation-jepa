#!/usr/bin/env python3
"""Draw the model diagrams of learn/MODELS.md (English) and of the site (French) as SVG.

Style of the JEPA papers: data at the bottom, flow upwards, encoders as trapezoids
(wide on the input side), embeddings as small boxes, the training cost at the top.
Colours by role (see legend.svg), not by model.

Usage:  .venv/bin/python tools/make_model_diagrams.py
Writes: learn/figures/models/<name>.svg (English), docs/figures/models/<name>.svg (French).
"""
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = {"en": ROOT / "learn/figures/models", "fr": ROOT / "docs/figures/models"}
LANG = "en"


def T(en, fr):
    return en if LANG == "en" else fr


# --------------------------------------------------------------------------- text metrics
try:
    from PIL import ImageFont
    _FD = "/usr/share/fonts/truetype/liberation/"
    _FONTS = {}

    def _font(size, bold):
        key = (size, bold)
        if key not in _FONTS:
            _FONTS[key] = ImageFont.truetype(_FD + ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"), size)
        return _FONTS[key]

    def text_width(s, size, bold=False):
        return _font(round(size), bold).getlength(s)
except Exception:  # no PIL or no font: rough estimate
    def text_width(s, size, bold=False):
        return len(s) * size * (0.6 if bold else 0.55)

MARK = re.compile(r"([_^])\{([^}]*)\}")


def plain(s):
    return MARK.sub(lambda m: m.group(2), s)


def line_width(s, size, bold):
    # sub/superscripts are drawn at 75 % size
    w, pos = 0.0, 0
    for m in MARK.finditer(s):
        w += text_width(s[pos:m.start()], size, bold) + text_width(m.group(2), size * 0.75, bold)
        pos = m.end()
    return w + text_width(s[pos:], size, bold)


def tspans(s):
    out, pos = [], 0
    for m in MARK.finditer(s):
        out.append(escape(s[pos:m.start()]))
        shift = "sub" if m.group(1) == "_" else "super"
        out.append(f'<tspan baseline-shift="{shift}" font-size="75%">{escape(m.group(2))}</tspan>')
        pos = m.end()
    out.append(escape(s[pos:]))
    return "".join(out)


# --------------------------------------------------------------------------- styles
INK, MUTED = "#1f2328", "#4a4f57"
STY = {
    "data":   ("#f1f1ef", "#77736b"),   # data / observed variables (rounded)
    "proc":   ("#ffffff", "#8c8c8c"),   # fixed computation
    "enc":    ("#d5e5f6", "#2b6cb0"),   # trained encoder (context / input)
    "tgt":    ("#d6efdc", "#2f855a"),   # target encoder / hair encoder
    "pred":   ("#e8dcf5", "#6b46c1"),   # predictor / decoder / token
    "stat":   ("#fcefcd", "#b7791f"),   # statistical model (Stan, GLM)
    "cost":   ("#fadcd3", "#c0392b"),   # cost / training loss
    "emb":    ("#ffffff", "#3d4148"),   # embedding
    "out":    ("#ffffff", "#1f2328"),   # output
    "frozen": ("#e4e7eb", "#2b6cb0"),   # frozen encoder
    "panel":  ("#fafaf8", "#b5b1a8"),
    "panel_stat": ("#fffaf0", "#d9b46a"),
    "panel_enc":  ("#f5f9fd", "#9dbfe3"),
}
FONT = "Helvetica, Arial, 'Liberation Sans', sans-serif"
FS, FS2 = 13.0, 11.5     # first line, other lines
LH1, LH2 = 17.0, 15.0


class Node:
    def __init__(self, d, kind, x, y, text, w=0, h=0, shape="rect", dashed=False, style=None):
        self.d, self.kind, self.x, self.y, self.shape, self.dashed = d, kind, x, y, shape, dashed
        self.style = style or STY[kind]
        self.lines = text.split("\n")
        tw = max(line_width(l, FS if i == 0 else FS2, i == 0) for i, l in enumerate(self.lines))
        th = LH1 + LH2 * (len(self.lines) - 1)
        padx = 14 if shape != "pill" else 18
        if shape == "trap":
            tw = tw / 0.74 + 8
        if shape == "trapR":
            padx += 26
        self.w = max(w, tw + 2 * padx)
        self.h = max(h, th + 16 + (10 if shape in ("trap",) else 0))
        d.nodes.append(self)

    # ports
    def top(self, dx=0):
        return (self.x + dx, self.y - self.h / 2)

    def bottom(self, dx=0):
        return (self.x + dx, self.y + self.h / 2)

    def left(self, dy=0):
        inset = self.w * 0.065 if self.shape == "trap" else 0
        return (self.x - self.w / 2 + inset, self.y + dy)

    def right(self, dy=0):
        inset = self.w * 0.065 if self.shape == "trap" else 13 if self.shape == "trapR" else 0
        return (self.x + self.w / 2 - inset, self.y + dy)

    def svg(self):
        fill, stroke = self.style
        x0, y0, w, h = self.x - self.w / 2, self.y - self.h / 2, self.w, self.h
        dash = ' stroke-dasharray="5 4"' if self.dashed else ""
        sw = 1.6 if self.kind in ("cost", "out") else 1.3
        if self.shape == "trap":      # wide at the bottom (input side)
            k = w * 0.13
            pts = f"{x0},{y0+h} {x0+w},{y0+h} {x0+w-k},{y0} {x0+k},{y0}"
            g = f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"{dash}/>'
        elif self.shape == "trapR":   # wide on the left (input side)
            k = h * 0.22
            pts = f"{x0},{y0} {x0+w},{y0+k} {x0+w},{y0+h-k} {x0},{y0+h}"
            g = f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"{dash}/>'
        else:
            rx = min(h / 2, 18) if self.shape == "pill" else 7
            g = f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        n = len(self.lines)
        th = LH1 + LH2 * (n - 1)
        cy = self.y - th / 2 + 12.5 + (4 if self.shape == "trap" else 0)
        cx = self.x - (6 if self.shape == "trapR" else 0)
        parts = [g]
        for i, l in enumerate(self.lines):
            if i == 0:
                parts.append(f'<text x="{cx:.1f}" y="{cy:.1f}" font-size="{FS}" font-weight="600" fill="{INK}" text-anchor="middle">{tspans(l)}</text>')
                cy += LH1
            else:
                parts.append(f'<text x="{cx:.1f}" y="{cy:.1f}" font-size="{FS2}" fill="{MUTED}" text-anchor="middle">{tspans(l)}</text>')
                cy += LH2
        return "\n".join(parts)


class Diagram:
    def __init__(self, name, w, h):
        self.name, self.w, self.h = name, w, h
        self.nodes, self.arrows, self.panels, self.extra = [], [], [], []
        self.colors = set()

    def node(self, *a, **k):
        return Node(self, *a, **k)

    def data(self, x, y, text, **k):
        return Node(self, "data", x, y, text, shape="pill", **k)

    def trap(self, kind, x, y, text, **k):
        return Node(self, kind, x, y, text, shape="trap", **k)

    def panel(self, x0, y0, x1, y1, label, kind="panel", dashed=True):
        fill, stroke = STY[kind]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.panels.append(
            f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.2"{dash}/>'
            f'<text x="{x0+12}" y="{y0+18}" font-size="11.5" font-weight="600" fill="{stroke if kind != "panel" else "#77736b"}" letter-spacing="0.04em">{escape(label.upper())}</text>')

    def text(self, x, y, s, size=11.5, color=MUTED, anchor="middle", italic=False, bold=False):
        st = ' font-style="italic"' if italic else ""
        b = ' font-weight="600"' if bold else ""
        self.extra.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}"{st}{b}>{tspans(s)}</text>')

    def line(self, x0, y0, x1, y1, color="#b5b1a8", dashed=True):
        dash = ' stroke-dasharray="4 4"' if dashed else ""
        self.panels.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="1.2"{dash}/>')

    def rect(self, x, y, w, h, fill, stroke, sw=1.2):
        self.extra.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def arrow(self, p, q, kind="v", color="#5b5f66", dashed=False, label=None, lxy=None, width=1.4):
        (x0, y0), (x1, y1) = p, q
        if kind == "s":
            path = f"M{x0:.1f},{y0:.1f} L{x1:.1f},{y1:.1f}"
            mid = ((x0 + x1) / 2, (y0 + y1) / 2)
        elif kind == "v":
            my = (y0 + y1) / 2
            path = f"M{x0:.1f},{y0:.1f} C{x0:.1f},{my:.1f} {x1:.1f},{my:.1f} {x1:.1f},{y1:.1f}"
            mid = ((x0 + x1) / 2, my)
        elif kind == "h":
            mx = (x0 + x1) / 2
            path = f"M{x0:.1f},{y0:.1f} C{mx:.1f},{y0:.1f} {mx:.1f},{y1:.1f} {x1:.1f},{y1:.1f}"
            mid = (mx, (y0 + y1) / 2)
        elif kind == "hv":   # horizontal, then vertical
            r = min(12, abs(x1 - x0), abs(y1 - y0))
            sx = 1 if x1 > x0 else -1
            sy = 1 if y1 > y0 else -1
            path = (f"M{x0:.1f},{y0:.1f} L{x1 - sx*r:.1f},{y0:.1f} Q{x1:.1f},{y0:.1f} {x1:.1f},{y0 + sy*r:.1f} L{x1:.1f},{y1:.1f}")
            mid = (x1, (y0 + y1) / 2)
        elif kind == "vh":   # vertical, then horizontal
            r = min(12, abs(x1 - x0), abs(y1 - y0))
            sx = 1 if x1 > x0 else -1
            sy = 1 if y1 > y0 else -1
            path = (f"M{x0:.1f},{y0:.1f} L{x0:.1f},{y1 - sy*r:.1f} Q{x0:.1f},{y1:.1f} {x0 + sx*r:.1f},{y1:.1f} L{x1:.1f},{y1:.1f}")
            mid = ((x0 + x1) / 2, y1)
        self.colors.add(color)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        mid_id = color.lstrip("#")
        s = f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}"{dash} marker-end="url(#ah{mid_id})"/>'
        if label:
            lx, ly = lxy or mid
            s += (f'<text x="{lx:.1f}" y="{ly + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="middle" font-style="italic" '
                  f'stroke="#ffffff" stroke-width="4" paint-order="stroke" stroke-linejoin="round">{tspans(label)}</text>')
        self.arrows.append(s)

    def svg(self):
        defs = "".join(
            f'<marker id="ah{c.lstrip("#")}" viewBox="0 0 10 10" refX="9.5" refY="5" markerWidth="8" markerHeight="8" '
            f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0.5 L10,5 L0,9.5 z" fill="{c}"/></marker>'
            for c in sorted(self.colors))
        body = "\n".join(self.panels + self.arrows + [n.svg() for n in self.nodes] + self.extra)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
                f'font-family="{FONT}" role="img">\n<defs>{defs}</defs>\n'
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n{body}\n</svg>\n')


# --------------------------------------------------------------------------- diagrams
ACC = "#c0392b"   # arrows into the cost


def legend():
    d = Diagram("legend", 940, 92)
    items = [
        ("data", "pill", T("Data", "Donnée")),
        ("proc", "rect", T("Fixed computation", "Calcul fixe")),
        ("enc", "trap", T("Trained encoder", "Encodeur entraîné")),
        ("tgt", "trap", T("Target encoder", "Encodeur cible")),
        ("pred", "rect", T("Predictor, decoder", "Prédicteur, décodeur")),
        ("stat", "rect", T("Statistical model", "Modèle statistique")),
        ("cost", "rect", T("Training cost", "Coût d'entraînement")),
    ]
    x, y, xmax = 16, 30, 0
    for i, (kind, shape, lab) in enumerate(items):
        if i == 4:
            x, y = 16, 80
        n = Node(d, kind, 0, y, lab, shape=shape)
        n.x = x + n.w / 2
        x += n.w + 12
        xmax = max(xmax, x)
    d.arrow((24, 122), (70, 122), kind="s", dashed=True)
    d.text(78, 126, T("training only, or optional", "entraînement seulement, ou optionnel"), anchor="start")
    d.arrow((330, 122), (376, 122), kind="s")
    d.text(384, 126, T("information flow (bottom to top in the model diagrams)", "sens de l'information (de bas en haut dans les schémas de modèles)"), anchor="start")
    d.w, d.h = int(max(xmax + 4, 780)), 140
    return d


def overview():
    d = Diagram("overview", 1000, 440)
    sim = d.node("proc", 90, 220, T("Simulator\ngenerate.py", "Simulateur\ngenerate.py"))
    inp = d.data(320, 95, T("Field inputs\npatches, buffers,\nchemistry, sex", "Entrées de terrain\ncartes, cercles,\nchimie, sexe"))
    trk = d.data(320, 220, T("Simulated tracks\nJEPA target, training only", "Trajectoires simulées\ncible du JEPA, entraînement seul"), dashed=True)
    y = d.data(320, 345, T("Hair concentration\ncensored at the LOD", "Concentration dans le poil\ncensurée sous le seuil"))
    M = [("#0072B2", "#e3f0f8", T("MIND GLM\nbuffers (+ per crop), censored GLM", "GLM MIND\ncercles (+ par culture), GLM censuré")),
         ("#D55E00", "#fbe8dc", T("JEPA + Stan head\npre-trained on the tracks", "JEPA + tête Stan\npré-entraîné sur les trajectoires")),
         ("#CC8800", "#fbf1d9", T("Supervised CNN\nlabels only", "CNN supervisé\nmesures seules")),
         ("#332288", "#e6e3f3", T("Two-encoder model\nlandscape + hair panel", "Modèle à deux encodeurs\npaysage + panel de poils"))]
    ms = []
    for i, (c, f, lab) in enumerate(M):
        ms.append(d.node("proc", 600, 60 + i * 107, lab, w=262, style=(f, c)))
    ev = d.node("out", 880, 220, T("Block cross-validation\nheld-out landscape,\ntrue log concentration", "Validation croisée\npaysage mis de côté,\nvraie concentration"))
    for n in (inp, trk, y):
        d.arrow(sim.right(), n.left(), kind="h")
    for m in ms:
        d.arrow(inp.right(), m.left(-8), kind="h")
        d.arrow(y.right(), m.left(8), kind="h", color="#b7791f")
        d.arrow(m.right(), ev.left(), kind="h")
    d.arrow(trk.right(), ms[1].left(0), kind="h", dashed=True)
    d.text(470, 432, T("brown arrows: measured hair concentrations (labels)", "flèches brunes : concentrations mesurées dans le poil (étiquettes)"), italic=True)
    return d


def simulator():
    d = Diagram("simulator", 1060, 600)
    d.panel(14, 14, 1046, 345, T("Simulated truth (hidden)", "Réalité simulée (cachée)"))
    d.panel(14, 362, 1046, 588, T("What the analyst observes", "Ce que l'analyste observe"), kind="panel_enc")
    L = d.node("proc", 125, 95, T("Landscape at 1 m\nparcels, crops, organic share,\nhedges, roads", "Paysage au mètre\nparcelles, cultures, bio,\nhaies, routes"))
    S = d.node("proc", 125, 205, T("Synthetic substances\nlogKow, logKoa, DT50,\ncrop × substance calendar", "Substances synthétiques\nlogKow, logKoa, DT50,\ncalendrier culture × substance"))
    F = d.node("proc", 125, 300, T("Farms (optional)\nuse, dose, dates per farm", "Exploitations (option)\nusage, dose, dates par ferme"), dashed=True)
    N = d.node("proc", 360, 75, T("Nests\nhabitat suitability", "Nids\nqualité de l'habitat"))
    D = d.node("proc", 360, 235, T("Deposit field\ndrift footprint × load(t)\n+ background", "Dépôt au sol\nempreinte de dérive × charge(t)\n+ fond"))
    MV = d.node("proc", 590, 75, T("Nightly movement\nsimplified MULOT, 10-min steps", "Déplacement nocturne\nMULOT simplifié, pas de 10 min"))
    SP = d.node("proc", 830, 75, T("Species (optional)\nrange, intake, ke, khair", "Espèce (option)\ndomaine, ingestion, ke, khair"), dashed=True)
    EX = d.node("proc", 590, 235, T("External exposure\nalong the track", "Exposition externe\nle long du trajet"))
    PB = d.node("proc", 830, 235, T("PBK model\ngut → blood → hair\nindividual ke, khair", "Modèle PBK\nintestin → sang → poil\nke, khair individuels"))
    H = d.node("out", 980, 160, T("Hair\nday 30", "Poil\njour 30"))
    d.arrow(L.right(-20), N.left(), kind="h")
    d.arrow(L.right(20), D.left(-20), kind="h")
    d.arrow(S.right(), D.left(0), kind="h")
    d.arrow(F.right(), D.left(20), kind="h", dashed=True)
    d.arrow(N.right(), MV.left(), kind="h")
    d.arrow(MV.bottom(), EX.top(), kind="v")
    d.arrow(D.right(), EX.left(), kind="h")
    d.arrow(EX.right(), PB.left(), kind="h")
    d.arrow(SP.bottom(), PB.top(), kind="v", dashed=True)
    d.arrow(SP.left(), MV.right(), kind="s", dashed=True)
    d.arrow(PB.right(), H.bottom(), kind="hv")
    ME = d.node("proc", 960, 430, T("Lab analysis\nnoise, LOD censoring", "Analyse\nbruit, seuil de détection"))
    Y = d.data(960, 530, T("Label y", "Mesure y"))
    MP = d.node("proc", 360, 430, T("Analyst maps\nbias + noise, degraded,\nor downscaled from sales", "Cartes de l'analyste\nbiais + bruit, dégradées,\nou tirées des ventes"))
    PA = d.data(200, 535, T("Patch 128 × 128 m", "Carte 128 × 128 m"))
    BU = d.data(420, 535, T("Buffers 20 / 100 / 500 m", "Cercles 20 / 100 / 500 m"))
    TR = d.data(700, 470, T("Hourly tracks (JEPA target)\nposition, habitat, activity,\ndeposit read on the analyst map", "Trajectoires horaires (cible JEPA)\nposition, habitat, activité,\ndépôt lu sur la carte de l'analyste"), dashed=True)
    d.arrow((H.x, H.y + H.h / 2), ME.top(), kind="v")
    d.arrow(ME.bottom(), Y.top(), kind="s")
    d.arrow(D.bottom(), MP.top(), kind="s")
    d.arrow(MP.bottom(-40), PA.top(), kind="v")
    d.arrow(MP.bottom(40), BU.top(), kind="v")
    d.arrow(MV.bottom(100), TR.top(), kind="v", dashed=True)
    d.arrow(MP.right(), TR.left(), kind="h")
    return d


def mind():
    d = Diagram("mind", 780, 470)
    ne = d.data(140, 425, T("Nest position", "Position du nid"))
    mp = d.data(370, 425, T("Analyst maps\nhabitat, hedges, observed deposit", "Cartes de l'analyste\nhabitat, haies, dépôt observé"))
    bu = d.node("proc", 250, 330, T("Disc buffers\n20, 100, 500 m", "Cercles autour du nid\n20, 100, 500 m"))
    cv = d.node("proc", 250, 228, T("12 covariates (15 with substance buffers)\nhabitat area, hedge length, organic share,\nmean observed deposit; log1p, standardised",
                                    "12 variables (15 avec la carte de la substance)\nhabitat, haies, part de bio, dépôt moyen\nobservé ; log1p, standardisées"))
    ch = d.data(560, 330, T("Chemistry + sex", "Chimie + sexe"))
    lab = d.data(650, 228, T("N labels\ncensored at the LOD", "N mesures\ncensurées sous le seuil"))
    g = d.node("stat", 400, 125, T("Censored Bayesian GLM (Stan)\ny ~ Normal(α + Xβ, σ), fixed effects only\ncensored: P(y < log LOD)",
                                   "GLM bayésien censuré (Stan)\ny ~ Normale(α + Xβ, σ), effets fixes seulement\ncensure : P(y < log seuil)"))
    o = d.node("out", 400, 35, T("Prediction + 90 % interval", "Prédiction + intervalle à 90 %"))
    d.arrow(ne.top(), bu.bottom(-40), kind="v")
    d.arrow(mp.top(), bu.bottom(40), kind="v")
    d.arrow(bu.top(), cv.bottom(), kind="s")
    d.arrow(cv.top(), g.bottom(-90), kind="v")
    d.arrow(ch.top(), g.bottom(60), kind="v")
    d.arrow(lab.top(), g.bottom(150), kind="v", color="#b7791f")
    d.arrow(g.top(), o.bottom(), kind="s")
    return d


def jepa():
    d = Diagram("jepa_pretraining", 940, 590)
    d.line(452, 135, 452, 560)
    xc = d.data(85, 505, T("Coarse patch\n512 m (option)", "Carte large\n512 m (option)"), dashed=True)
    x = d.data(280, 505, T("Patch C × 128 × 128 m\n+ chemistry + sex", "Carte C × 128 × 128 m\n+ chimie + sexe"))
    enc = d.trap("enc", 250, 400, T("Context encoder\n3 × Conv2d + MLP", "Encodeur de contexte\n3 × Conv2d + MLP"), w=250)
    sx = d.node("emb", 250, 312, "s_{x}   (d = 8)")
    pr = d.node("pred", 250, 232, T("Predictor\nMLP 8 → 32 → 8", "Prédicteur\nMLP 8 → 32 → 8"))
    sh = d.node("emb", 250, 158, "ŝ_{y}")
    y = d.data(690, 505, T("Simulated hourly track, 30 days\nposition, habitat, activity, deposit from the analyst map\n(+ footprint of each crop: variant crops)",
                           "Trajectoire horaire simulée, 30 jours\nposition, habitat, activité, dépôt lu sur la carte\n(+ empreinte de chaque culture : variante crops)"), dashed=True)
    ey = d.trap("tgt", 585, 395, T("Target encoder E_{y}\nConv1d per day → pool → MLP", "Encodeur cible E_{y}\nConv1d par jour → moyenne → MLP"))
    em = d.trap("tgt", 850, 395, T("EMA copy\nmomentum 0.99", "Copie EMA\nmoment 0,99"), dashed=True)
    sy = d.node("emb", 585, 312, "s_{y}")
    se = d.node("emb", 850, 312, "s_{y}^{EMA}")
    c = d.node("cost", 500, 58, T("Training cost (energy)\n25 × [ MSE(ŝ_{y}, s_{y}^{EMA}) + MSE(s_{y}, ŝ_{y}) ]\n+ VICReg variance and covariance terms (no collapse)",
                                  "Coût d'entraînement (énergie)\n25 × [ MSE(ŝ_{y}, s_{y}^{EMA}) + MSE(s_{y}, ŝ_{y}) ]\n+ termes VICReg de variance et covariance (anti-effondrement)"))
    d.arrow(x.top(), enc.bottom(20), kind="v")
    d.arrow(xc.top(), enc.bottom(-80), kind="v", dashed=True)
    d.arrow(enc.top(), sx.bottom(), kind="s")
    d.arrow(sx.top(), pr.bottom(), kind="s")
    d.arrow(pr.top(), sh.bottom(), kind="s")
    d.arrow(sh.top(), c.bottom(-150), kind="v", color=ACC)
    d.arrow(y.top(-105), ey.bottom(), kind="v")
    d.arrow(y.top(160), em.bottom(), kind="v")
    d.arrow(ey.top(), sy.bottom(), kind="s")
    d.arrow(em.top(), se.bottom(), kind="s")
    d.arrow(ey.right(), em.left(), kind="s", dashed=True, label="EMA", lxy=(745, 380))
    d.arrow(sy.top(), c.bottom(80), kind="v", color=ACC)
    d.arrow(se.top(), c.bottom(200), kind="v", color=ACC, dashed=True, label=T("no gradient", "sans gradient"), lxy=(850, 200))
    d.text(250, 580, T("available in the field", "disponible sur le terrain"), italic=True)
    d.text(690, 580, T("simulated, training only (no hair measurement)", "simulé, entraînement seulement (aucune mesure de poil)"), italic=True)
    return d


def jepa_head():
    d = Diagram("jepa_head", 1010, 440)
    x = d.data(80, 190, T("Patch\n+ chemistry\n+ sex", "Carte\n+ chimie\n+ sexe"))
    fz = d.node("frozen", 255, 190, T("Frozen encoder\none per seed", "Encodeur figé\nun par graine"), shape="trapR", h=92)
    s = d.node("emb", 400, 190, T("ŝ\n8 features\nper seed", "ŝ\n8 variables\npar graine"))
    d.panel(470, 30, 672, 352, T("Seeds", "Graines"), kind="panel_enc")
    o1 = d.node("proc", 571, 100, T("Selected seed\nlargest effective rank,\nno label", "Graine choisie\nrang effectif le plus\ngrand, sans étiquette"), w=180)
    o2 = d.node("proc", 571, 200, T("Ensemble\nmean of the per-seed\npredictions", "Ensemble\nmoyenne des prédictions\ndes 6 graines"), w=180)
    o3 = d.node("proc", 571, 296, T("Concatenation\n6 × 8 features", "Concaténation\n6 × 8 variables"), w=180)
    d.panel(712, 30, 1000, 352, T("Head on N labels", "Tête sur N mesures"), kind="panel_stat")
    h1 = d.node("stat", 856, 100, T("Censored GLM (Stan)\nor Tobit MAP\ncommon slope, few labels", "GLM censuré (Stan)\nou Tobit MAP\npente commune, peu de mesures"), w=260)
    h2 = d.node("stat", 856, 200, T("Hierarchical GLMM (Stan)\none slope per substance,\nshrunk to a common slope (τ)", "GLMM hiérarchique (Stan)\nune pente par substance,\nrapprochée d'une pente commune (τ)"), w=260)
    h3 = d.node("stat", 856, 296, T("Tobit MLP\n16 hidden units, many labels", "MLP Tobit\n16 neurones, beaucoup de mesures"), w=260)
    d.arrow(x.right(), fz.left(), kind="s")
    d.arrow(fz.right(), s.left(), kind="s")
    d.arrow(s.right(), (470, 190), kind="s")
    d.arrow((672, 190), (712, 190), kind="s", width=2.2)
    ft = d.trap("enc", 255, 380, T("Supervised CNN", "CNN supervisé"), w=180)
    d.arrow(fz.bottom(), ft.top(), kind="s", dashed=True, label=T("fine-tuning: initialises", "réglage fin : initialise"), lxy=(255, 290))
    d.text(855, 380, T("+ chemistry + sex in every head", "+ chimie + sexe dans chaque tête"), italic=True)
    return d


def cnn():
    d = Diagram("cnn", 760, 470)
    x = d.data(230, 425, T("Patch C × 128 × 128 m\n+ chemistry + sex", "Carte C × 128 × 128 m\n+ chimie + sexe"))
    e = d.trap("enc", 230, 320, T("Context encoder\nsame architecture as the JEPA,\ntrained from scratch", "Encodeur de contexte\nmême architecture que le JEPA,\nentraîné de zéro"), w=290)
    h = d.node("pred", 230, 218, T("Linear head\n→ μ, learned σ", "Tête linéaire\n→ μ, σ appris"))
    lab = d.data(560, 218, T("N labels\n80 % fit, 20 % early stopping", "N mesures\n80 % ajustement, 20 % arrêt précoce"))
    c = d.node("cost", 390, 105, T("Tobit loss\nobserved: Normal density\ncensored: Normal CDF at log LOD", "Perte Tobit\nmesurée : densité normale\ncensurée : P(y < log seuil)"))
    d.arrow(x.top(), e.bottom(), kind="s")
    d.arrow(e.top(), h.bottom(), kind="s")
    d.arrow(h.top(), c.bottom(-90), kind="v", color=ACC)
    d.arrow(lab.top(), c.bottom(90), kind="v", color=ACC)
    d.text(390, 30, T("At test time: prediction μ, interval from σ", "En test : prédiction μ, intervalle tiré de σ"), italic=True)
    return d


def oracles():
    d = Diagram("oracles", 780, 240)
    e = d.data(150, 50, T("True mean external exposure", "Vraie exposition externe moyenne"))
    tk = d.data(150, 125, T("True ke, khair (second oracle)", "Vrais ke, khair (second oracle)"), dashed=True)
    ch = d.data(150, 195, T("Chemistry + sex", "Chimie + sexe"))
    g = d.node("stat", 430, 125, T("Censored GLM", "GLM censuré"))
    r = d.node("out", 640, 125, T("Ceiling\nwhat a perfect exposure\ncovariate would explain", "Plafond\nce qu'une variable d'exposition\nparfaite expliquerait"))
    d.arrow(e.right(), g.left(-12), kind="h")
    d.arrow(tk.right(), g.left(0), kind="h", dashed=True)
    d.arrow(ch.right(), g.left(12), kind="h")
    d.arrow(g.right(), r.left(), kind="s")
    return d


def downscaling():
    d = Diagram("downscaling", 1010, 530)
    d.panel(14, 14, 790, 196, T("Simulated truth", "Réalité simulée"))
    f = d.node("proc", 150, 110, T("Farms\nseat in a municipality,\nparcels around the seat,\nsome in neighbouring ones", "Exploitations\nsiège dans une commune,\nparcelles autour du siège,\ncertaines dans les voisines"))
    pr = d.node("proc", 410, 110, T("Farm practice\ncrop × substance: used or not,\ndose factor, date shift", "Pratique de la ferme\nculture × substance : oui ou non,\nfacteur de dose, décalage de date"))
    ld = d.node("proc", 665, 110, T("True load\nper parcel and time", "Vraie charge\npar parcelle et date"))
    rpg = d.data(150, 262, T("Crop type of every parcel\n(farm unknown)", "Culture de chaque parcelle\n(ferme inconnue)"))
    sa = d.data(410, 262, T("Sales per buyer municipality\n× substance, one year", "Ventes par commune d'achat\n× substance, une année"))
    au = d.data(665, 262, T("Authorised uses\ncrop × substance, applications", "Usages autorisés\nculture × substance, applications"))
    d.panel(14, 318, 996, 516, T("Downscaling by the analyst, 16 draws", "Désagrégation par l'analyste, 16 tirages"), kind="panel_stat")
    pi = d.node("stat", 140, 425, T("Prior draw\nkernel range ~ log-U(200, 3000 m)\nuse share u ~ Beta(2, 2)", "Tirage a priori\nportée ~ log-U(200, 3000 m)\npart d'usage u ~ Beta(2, 2)"))
    w = d.node("stat", 420, 425, T("Parcel weight\narea × authorised × applications × u\n× exp(−distance / range)", "Poids de chaque parcelle\nsurface × autorisé × applications × u\n× exp(−distance / portée)"))
    mc = d.node("stat", 680, 425, T("Mass conservation\nsales spread by weight\nwithin each municipality", "Conservation de la masse\nventes réparties selon le poids\ndans chaque commune"))
    en = d.node("out", 890, 425, T("Parcel loads\nensemble mean →\nmaps and buffers", "Charges par parcelle\nmoyenne des tirages →\ncartes et cercles"))
    d.arrow(f.right(), pr.left(), kind="s")
    d.arrow(pr.right(), ld.left(), kind="s")
    d.arrow(pr.bottom(), sa.top(), kind="s")
    d.arrow(rpg.bottom(), w.top(-110), kind="v")
    d.arrow(sa.bottom(), w.top(0), kind="v")
    d.arrow(au.bottom(), w.top(110), kind="v")
    d.arrow(pi.right(), w.left(), kind="s")
    d.arrow(w.right(), mc.left(), kind="s")
    d.arrow(mc.right(), en.left(), kind="s")
    return d


def two_encoders():
    d = Diagram("two_encoders", 1000, 620)
    x = d.data(195, 560, T("Patch\nhabitat, hedges, roads, footprint of each crop\n(substance-blind) + sex, species", "Carte\nhabitat, haies, routes, empreinte de chaque\nculture (sans pesticide) + sexe, espèce"))
    ei = d.trap("enc", 195, 450, T("Input encoder\nCNN + MLP", "Encodeur d'entrée\nCNN + MLP"), w=220)
    zi = d.node("emb", 195, 360, "z_{in}")
    ch = d.data(500, 560, T("Chemistry\nlogKow, logKoa, log DT50", "Chimie\nlogKow, logKoa, log DT50"))
    et = d.trap("pred", 500, 450, T("Substance token\nMLP", "Jeton substance\nMLP"), w=180)
    es = d.node("emb", 500, 360, "e_{s}")
    y = d.data(805, 560, T("Measured hair panel (training only)\none value per substance, censored flags,\nsome entries masked", "Panel mesuré dans le poil (entraînement)\nune valeur par substance, censure,\ncertaines valeurs masquées"), dashed=True)
    eo = d.trap("tgt", 805, 450, T("Hair encoder\nper-entry MLP → mean → MLP", "Encodeur de poils\nMLP par valeur → moyenne → MLP"))
    zo = d.node("emb", 805, 360, "z_{out}")
    dec = d.node("pred", 500, 250, T("Decoder Dec(z, e_{s})\nMLP on [z, e_{s}, z × W e_{s}]\n→ μ_{s}, σ_{s}", "Décodeur Dec(z, e_{s})\nMLP sur [z, e_{s}, z × W e_{s}]\n→ μ_{s}, σ_{s}"))
    c = d.node("cost", 500, 78, T("Training cost\nTobit on the panel, from z_{in} (prediction) and z_{out} (reconstruction)\n+ alignment of z_{in} on z_{out} + variance term",
                                  "Coût d'entraînement\nTobit sur le panel, depuis z_{in} (prédiction) et z_{out} (reconstruction)\n+ alignement de z_{in} sur z_{out} + terme de variance"))
    d.arrow(x.top(), ei.bottom(), kind="s")
    d.arrow(ei.top(), zi.bottom(), kind="s")
    d.arrow(ch.top(), et.bottom(), kind="s")
    d.arrow(et.top(), es.bottom(), kind="s")
    d.arrow(y.top(), eo.bottom(), kind="s")
    d.arrow(eo.top(), zo.bottom(), kind="s")
    d.arrow(es.right(), eo.left(-8), kind="h", dashed=True)
    d.arrow(zi.top(), dec.left(-8), kind="v")
    d.arrow(es.top(), dec.bottom(), kind="s")
    d.arrow(zo.top(), dec.right(-8), kind="v", dashed=True)
    d.arrow(dec.top(), c.bottom(), kind="s", color=ACC)
    d.arrow((zi.x, zi.y - zi.h / 2), c.bottom(-230), kind="v", color=ACC)
    d.arrow((zo.x, zo.y - zo.h / 2), c.bottom(230), kind="v", color=ACC, dashed=True)
    d.text(500, 612, T("At test time only the input encoder, the substance token and the decoder are used.",
                       "En test, seuls l'encodeur d'entrée, le jeton substance et le décodeur servent."), italic=True)
    return d


def cv():
    d = Diagram("cv", 1010, 380)
    d.text(30, 34, T("8 independent landscapes (blocks), fold k = 3 shown", "8 paysages indépendants (blocs), pli k = 3 montré"), anchor="start", bold=True, color=INK, size=12.5)
    cols = {"test": ("#fadcd3", "#c0392b"), "val": ("#e4e7eb", "#8c8c8c"), "train": ("#d5e5f6", "#2b6cb0")}
    for i in range(8):
        role = "test" if i == 2 else "val" if i == 3 else "train"
        d.rect(30 + i * 46, 50, 38, 38, *cols[role])
        d.text(30 + i * 46 + 19, 74, str(i + 1), size=12, color=INK)
    leg = [("test", T("test: block k (250 animals)", "test : bloc k (250 animaux)")),
           ("val", T("validation: block k+1, JEPA diagnostics, no label", "validation : bloc k+1, diagnostic JEPA, sans mesure")),
           ("train", T("training pool: 6 blocks", "réserve d'entraînement : 6 blocs"))]
    for j, (role, lab) in enumerate(leg):
        d.rect(30, 108 + j * 22, 13, 13, *cols[role])
        d.text(50, 119 + j * 22, lab, anchor="start")
    tr = d.node("proc", 140, 270, T("Training pool\n6 blocks, 1,500 animals", "Réserve d'entraînement\n6 blocs, 1 500 animaux"), style=cols["train"])
    pt = d.trap("enc", 420, 205, T("JEPA pre-training\nwhole pool, no label", "Pré-entraînement JEPA\ntoute la réserve, sans mesure"))
    ls = d.data(420, 320, T("Nested label subsets\nN = 50, 100, 200, 400, 800, all\nthe same for every model", "Sous-ensembles emboîtés\nN = 50, 100, 200, 400, 800, tout\nles mêmes pour tous les modèles"))
    fit = d.node("stat", 665, 270, T("Fit\nheads, GLMs, CNN", "Ajustement\ntêtes, GLM, CNN"))
    te = d.data(665, 120, T("Test block k", "Bloc test k"), style=cols["test"])
    sc = d.node("out", 880, 270, T("Scores on block k\nwithin-substance Spearman,\nRMSE, 90 % coverage, lpd", "Scores sur le bloc k\ncorrélation de rang par substance,\nRMSE, couverture 90 %, lpd"))
    d.arrow((140, 172), tr.top(), kind="s")
    d.arrow(tr.right(-12), pt.left(), kind="h")
    d.arrow(tr.right(12), ls.left(), kind="h")
    d.arrow(pt.right(), fit.left(-10), kind="h")
    d.arrow(ls.right(), fit.left(10), kind="h")
    d.arrow(fit.right(), sc.left(), kind="s")
    d.arrow(te.right(), sc.top(), kind="hv")
    return d


def architecture():
    """Target architecture of the project (French only, site figure docs/figures/architecture_projet.svg).

    Left to right: shared inputs, three lanes (MIND GLM reference, JEPA pre-training on
    simulations, field prediction without track), field validation. Parts planned but not
    yet in the prototype carry a "à venir" tag."""
    W, H = 1320, 800
    d = Diagram("architecture_projet", W, H)
    STY.setdefault("panel_val", ("#f3f8f4", "#7fb08f"))

    def soon(n):
        bw, bh = 54, 16
        x, y = n.x + n.w / 2 - bw - 6, n.y - n.h / 2 - bh / 2
        d.extra.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{bh}" rx="8" fill="#ffffff" '
                       f'stroke="#8c8c8c" stroke-width="1" stroke-dasharray="3 2"/>'
                       f'<text x="{x + bw / 2:.1f}" y="{y + 11.5:.1f}" font-size="10" font-style="italic" '
                       f'fill="{MUTED}" text-anchor="middle">à venir</text>')

    # ---- shared inputs
    d.panel(16, 40, 206, 716, "Données d'entrée")
    inputs = [
        (130, "Paysage\noccupation du sol,\nhaies, parcelles,\nbio, habitats"),
        (290, "Pratiques agricoles\nventes, calendriers,\ndérive → dépôts\ncartographiés (1–5 m)"),
        (445, "Substances\nlogKow, logKoa, DT50"),
        (612, "Espèces\nmulot sylvestre,\nmusaraigne musette"),
    ]
    for y, t in inputs:
        d.data(111, y, t, w=170)

    # ---- lane 1: MIND GLM reference
    d.panel(226, 40, 1090, 180, "1. Référence : GLM MIND (modèle existant)")
    bu = d.node("proc", 360, 115, "Cercles autour du nid\n20 à 1 000 m : habitat, haies,\nventes, part de bio")
    gm = d.node("stat", 620, 115, "GLM MIND\nbayésien (MCMC), censuré\nsous le seuil de détection")
    d.arrow((206, 115), bu.left(), kind="s")
    d.arrow(bu.right(), gm.left(), kind="s")
    d.arrow(gm.right(), (1110, 115), kind="s")
    d.text(905, 88, "limite : trajectoire et", italic=True)
    d.text(905, 103, "topologie du paysage perdues", italic=True)

    # ---- lane 2: JEPA pre-training on simulations
    d.panel(226, 198, 1090, 482, "2. Pré-entraînement JEPA sur simulations (aucune mesure de poil)")
    sim = d.node("proc", 345, 346, "Simulateur\nMULOT : déplacements\nnocturnes\nPBK : sang → poil")
    rows = (262, 346, 430)
    xe = d.data(520, rows[0], "Trajectoire x_{E}\nexposition nocturne\nsimulation seule", dashed=True, w=176)
    xb = d.data(520, rows[1], "État interne x_{B}\nconcentrations PBK\nsimulation seule", dashed=True, w=176)
    xl = d.data(520, rows[2], "Paysage x_{L}\ncarte fine + substance\naussi sur le terrain", w=176)
    fe = d.node("tgt", 700, rows[0], "Encodeur f_{E}\nconvolutions\ntemporelles", shape="trapR", w=176, h=64)
    fb = d.node("tgt", 700, rows[1], "Encodeur f_{B}\nMLP", shape="trapR", w=176, h=56)
    fl = d.node("enc", 700, rows[2], "Encodeur f_{L}\nCNN + MLP", shape="trapR", w=176, h=56)
    ze = d.node("emb", 832, rows[0], "z_{E}")
    zb = d.node("emb", 832, rows[1], "z_{B}")
    zl = d.node("emb", 832, rows[2], "z_{L}")
    c = d.node("cost", 985, rows[1], "Coût JEPA\nprédire z_{E} et z_{B}\ndepuis z_{L}\n+ VICReg\n(SIGReg à tester)", w=160)
    for v in (xe, xb, xl):
        d.arrow(sim.right(), v.left(), kind="h")
    for v, f, z in ((xe, fe, ze), (xb, fb, zb), (xl, fl, zl)):
        d.arrow(v.right(), f.left(), kind="s")
        d.arrow(f.right(), z.left(), kind="s")
    d.arrow(ze.right(), c.left(-26), kind="h", color=ACC)
    d.arrow(zb.right(), c.left(0), kind="s", color=ACC)
    d.arrow(zl.right(), c.left(26), kind="h", color=ACC)
    d.arrow((206, 346), sim.left(), kind="s")
    soon(xb)
    soon(fb)

    # ---- lane 3: field prediction without track
    d.panel(226, 500, 1090, 716, "3. Prédiction terrain")
    fz = d.node("frozen", 372, 612, "Encodeur f_{L} figé\npaysage réel\n+ substance,\nsans trajectoire", shape="trapR", w=176, h=96)
    z3 = d.node("emb", 505, 612, "z_{L}")
    br = d.node("proc", 640, 556, "Voie 1 : pont → TK\nz_{L} → k_{a}, k_{e} : linéaire\nou ODE neuronale")
    tk = d.node("stat", 850, 556, "Tête TK bayésienne\nStan, censure,\ncalée sur les poils")
    hd = d.node("stat", 742, 670, "Voie 2 : tête statistique (Stan)\nGLM ou GLMM censuré sur z_{L},\nensemble de graines")
    out = d.node("out", 995, 640, "Imprégnation prédite\ndans le poil\n+ intervalles\nà 50 et 90 %", w=150)
    d.arrow((206, 612), fz.left(), kind="s")
    d.arrow(fz.right(), z3.left(), kind="s")
    d.arrow(z3.right(), br.left(), kind="h", color="#2b6cb0")
    d.arrow(br.right(), tk.left(), kind="s", color="#2b6cb0")
    d.arrow(tk.right(), out.top(), kind="hv", color="#2b6cb0")
    d.arrow(z3.right(), hd.left(), kind="h", color="#2f855a")
    d.arrow(hd.right(), out.left(10), kind="h", color="#2f855a")
    d.arrow(out.right(), (1110, 640), kind="s")
    soon(br)
    soon(tk)
    # frozen weights: f_L (lane 2) -> f_L frozen (lane 3), routed through the gap between the lanes
    x0, y0 = fl.x, fl.y + fl.h / 2
    x1 = fz.x + 62                      # right of the lane title
    y1 = fz.y - fz.h / 2 + fz.h * 0.22 * (x1 - (fz.x - fz.w / 2)) / fz.w - 2   # slanted top edge of the trapezoid
    ym = 491
    r = 10
    path = (f"M{x0:.1f},{y0:.1f} L{x0:.1f},{ym - r:.1f} Q{x0:.1f},{ym:.1f} {x0 - r:.1f},{ym:.1f} "
            f"L{x1 + r:.1f},{ym:.1f} Q{x1:.1f},{ym:.1f} {x1:.1f},{ym + r:.1f} L{x1:.1f},{y1:.1f}")
    d.colors.add("#2b6cb0")
    d.arrows.append(f'<path d="{path}" fill="none" stroke="#2b6cb0" stroke-width="1.6" stroke-dasharray="5 4" '
                    f'marker-end="url(#ah2b6cb0)"/>')
    d.extra.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{ym + 4:.1f}" font-size="11" fill="#2b6cb0" text-anchor="middle" '
                   f'font-style="italic" stroke="#ffffff" stroke-width="4" paint-order="stroke">poids appris puis figés</text>')

    # ---- 4. field validation
    d.panel(1110, 40, 1304, 716, "4. Validation terrain", kind="panel_val")
    v1 = d.data(1207, 140, "Poils de terrain\nmicromammifères\npiégés en zone\natelier agricole", w=170)
    v2 = d.node("proc", 1207, 290, "Protocole fixé\nà l'avance\nvalidation hors ligne\nde piégeage", w=170)
    v3 = d.node("out", 1207, 450, "Scores\ncorrélation de rang,\nerreur à un facteur\n2, 5 ou 10,\ncouverture 50 / 90 %", w=170)
    v4 = d.node("proc", 1207, 615, "Comparateurs\nGLM MIND,\nCNN supervisé,\nsimulateur seul", w=170)
    d.arrow(v1.bottom(), v2.top(), kind="s")
    d.arrow(v2.bottom(), v3.top(), kind="s")
    d.arrow(v4.top(), v3.bottom(), kind="s")
    d.text(1207, 84, "(à venir)", italic=True, color=MUTED)

    # ---- legend
    ly = 752
    d.arrow((30, ly), (72, ly), kind="s", color=ACC)
    d.text(80, ly + 4, "vers le coût d'entraînement", anchor="start")
    d.arrow((265, ly), (307, ly), kind="s", dashed=True)
    d.text(315, ly + 4, "pointillés : simulation seulement, ou transfert de poids", anchor="start")
    bx = 655
    d.extra.append(f'<rect x="{bx}" y="{ly - 8}" width="54" height="16" rx="8" fill="#ffffff" stroke="#8c8c8c" '
                   f'stroke-width="1" stroke-dasharray="3 2"/><text x="{bx + 27}" y="{ly + 3.5}" font-size="10" '
                   f'font-style="italic" fill="{MUTED}" text-anchor="middle">à venir</text>')
    d.text(bx + 62, ly + 4, "prévu, pas encore dans le prototype ; le reste est testé sur données simulées", anchor="start")
    d.text(W / 2, ly + 34, "Formes et couleurs : voir la légende des schémas de modèles (encodeur entraîné en bleu, encodeurs cibles en vert, modèles statistiques en jaune).",
           italic=True)
    return d


ALL = [legend, overview, simulator, mind, jepa, jepa_head, cnn, oracles, downscaling, two_encoders, cv]

if __name__ == "__main__":
    for lang in ("en", "fr"):
        LANG = lang
        OUT[lang].mkdir(parents=True, exist_ok=True)
        for f in ALL:
            d = f()
            (OUT[lang] / f"{d.name}.svg").write_text(d.svg())
        print("wrote", len(ALL), "diagrams to", OUT[lang].relative_to(ROOT))
    LANG = "fr"
    (ROOT / "docs/figures/architecture_projet.svg").write_text(architecture().svg())
    print("wrote docs/figures/architecture_projet.svg")
