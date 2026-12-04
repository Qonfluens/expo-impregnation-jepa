"""Agricultural landscapes at 1 m (one square tile per spatial block).

Compact representation (a 2.2 km tile at 1 m holds ~5 M cells): one uint8
land-cover CODE per cell, and look-up tables for habitat suitability (HS)
and resistance. Codes, for G crops:
    0..G-1      crop g, conventional farming (treated)
    G..2G-1     crop g, organic farming (untreated)
    2G          grassland
    2G+1        wood
    2G+2        hedge
    2G+3        road
Other layers: hedge_axis (centre line of hedges, for lengths), drift
(deposit footprint of one treatment, 1 in treated fields and exp(-d/lambda)
outside, from the NEAREST treated field), near_crop (crop of that field),
ppp_obs (the deposit map as an analyst sees it), two distractors.

Habitat suitability follows MULOT (Qonfluens, in preparation): a
crop cell has HS' = HS_bare + (HS_cover - HS_bare) min(1, h / 0.30 m) with
the crop height h of the night (linear over the simulated window), and a
hedge cell takes at least 0.95. An external HS raster (spacemodR) replaces
the class values when given.

Tile size: a central square holding n_per_block nests at density_per_ha
(1.7 ind/ha in MULOT), plus a margin (500 m) so that the 500 m buffers and
the paths stay inside the tile.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage


@dataclass
class Landscape:
    cell_m: float
    G: int
    code: np.ndarray          # (B,H,W) uint8
    hedge_axis: np.ndarray    # (B,H,W) bool
    drift: np.ndarray         # (B,H,W) float16
    near_crop: np.ndarray     # (B,H,W) int8 (-1: no treated field)
    hs_raster: np.ndarray | None   # (B,H,W) float16, external HS, or None
    res_raster: np.ndarray | None  # (B,H,W) float16, external resistance, or None
    hs_table: np.ndarray      # (n_codes,) HS per code at full cover
    res_table: np.ndarray     # (n_codes,)
    crop_height: np.ndarray   # (nights, G) crop height (m) each night
    hs_cfg: dict
    central: tuple            # (lo_m, hi_m) of the nest square, tile coordinates
    blocks: list = field(default_factory=list)
    ppp_obs: np.ndarray | None = None      # (B,H,W) float16
    ppp_bias: np.ndarray | None = None     # (B,H,W) float16, local log-normal bias of the observed maps
    distractors: np.ndarray | None = None  # (B,2,H,W) float16
    origin: list = field(default_factory=list)  # per block (xmin, ymax) in the CRS, or None

    @property
    def shape(self):
        return self.code.shape

    @property
    def extent_m(self):
        return self.code.shape[1] * self.cell_m

    # codes
    @property
    def c_grass(self):
        return 2 * self.G

    @property
    def c_wood(self):
        return 2 * self.G + 1

    @property
    def c_hedge(self):
        return 2 * self.G + 2

    @property
    def c_road(self):
        return 2 * self.G + 3

    def hs_codes(self, night: int) -> np.ndarray:
        """HS per code for one night (crop height applied)."""
        h = self.hs_cfg
        t = self.hs_table.copy()
        f = np.minimum(1.0, self.crop_height[min(night, len(self.crop_height) - 1)] / h["cover_height_m"])
        crop_hs = h["bare"] + (h["cover"] - h["bare"]) * f
        t[:self.G] = crop_hs
        t[self.G:2 * self.G] = crop_hs
        return t

    def hs_at_flat(self, flat, night: int, codes=None):
        """HS at flat indices (into B*H*W) for a night."""
        c = self.code.reshape(-1)[flat] if codes is None else codes
        if self.hs_raster is None:
            return self.hs_codes(night)[c]
        h = self.hs_cfg
        base = self.hs_raster.reshape(-1)[flat].astype(np.float32)
        hgt = self.crop_height[min(night, len(self.crop_height) - 1)]
        is_crop = c < 2 * self.G
        f = np.minimum(1.0, hgt[np.where(is_crop, c % self.G, 0)] / h["cover_height_m"])
        crop = np.where(base > h["bare"], h["bare"] + (base - h["bare"]) * f, base)
        out = np.where(is_crop, crop, base)
        return np.where(c == self.c_hedge, np.maximum(out, h["hedge_floor"]), out)

    def log_res_at_flat(self, flat):
        if self.res_raster is None:
            return np.log(np.maximum(1.0, self.res_table))[self.code.reshape(-1)[flat]]
        return np.log(np.maximum(1.0, self.res_raster.reshape(-1)[flat].astype(np.float32)))


# --------------------------------------------------------------------------
def _interp_matrix(n_out, n_in, f):
    """Sparse (n_out x n_in) linear interpolation from a grid of step f."""
    from scipy import sparse
    pos = np.arange(n_out) / f
    i0 = np.clip(np.floor(pos).astype(int), 0, n_in - 2)
    w = pos - i0
    rows = np.repeat(np.arange(n_out), 2)
    cols = np.stack([i0, i0 + 1], 1).ravel()
    vals = np.stack([1 - w, w], 1).ravel()
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_out, n_in))


def gaussian_field(rng, shape, scale_cells):
    """Standardised Gaussian random field: smoothed white noise on a coarse
    grid (step ~ scale/4), then bilinear interpolation by two sparse products,
    so that large fields stay cheap at 1 m."""
    f = max(1, int(scale_cells // 4))
    cs = (int(np.ceil(shape[0] / f)) + 2, int(np.ceil(shape[1] / f)) + 2)
    z = ndimage.gaussian_filter(rng.standard_normal(cs), sigma=max(scale_cells / f, 0.5), mode="wrap")
    if f > 1:
        Ay = _interp_matrix(shape[0], cs[0], f)
        Ax = _interp_matrix(shape[1], cs[1], f)
        z = np.asarray((Ay @ (Ax @ z.T).T))
    z = z[:shape[0], :shape[1]]
    return ((z - z.mean()) / (z.std() + 1e-12)).astype(np.float32)


def _split(rng, x0, y0, x1, y1, lo, hi, out):
    w, h = x1 - x0, y1 - y0
    if w <= hi and h <= hi and (rng.random() < 0.5 or (w < 2 * lo and h < 2 * lo)):
        out.append((x0, y0, x1, y1))
        return
    if (w >= h and w >= 2 * lo) or h < 2 * lo:
        if w < 2 * lo:
            out.append((x0, y0, x1, y1))
            return
        c = int(rng.integers(x0 + lo, x1 - lo + 1))
        _split(rng, x0, y0, c, y1, lo, hi, out)
        _split(rng, c, y0, x1, y1, lo, hi, out)
    else:
        c = int(rng.integers(y0 + lo, y1 - lo + 1))
        _split(rng, x0, y0, x1, c, lo, hi, out)
        _split(rng, x0, c, x1, y1, lo, hi, out)


def _road(mask, p0, p1, width):
    """Rasterise a straight road of `width` cells (distance to the segment)."""
    H, W = mask.shape
    n = int(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) + 2
    xs, ys = np.linspace(p0[0], p1[0], n), np.linspace(p0[1], p1[1], n)
    r = width / 2.0
    for dx in np.arange(-r, r + 0.5):
        for dy in np.arange(-r, r + 0.5):
            if dx * dx + dy * dy <= r * r:
                ix = np.clip(np.round(xs + dx).astype(int), 0, W - 1)
                iy = np.clip(np.round(ys + dy).astype(int), 0, H - 1)
                mask[iy, ix] = True


def tile_geometry(cfg):
    L = cfg["landscape"]
    side = np.sqrt(cfg["n_per_block"] / L["density_per_ha"] * 1e4)
    side = 10 * int(np.ceil(side / 10))
    size_m = side + 2 * L["margin_m"]
    size = int(5 * np.ceil(size_m / L["cell_m"] / 5))     # multiple of 5 cells
    lo = (size * L["cell_m"] - side) / 2
    return size, (lo, lo + side)


def synth_block(rng, cfg, S):
    L = cfg["landscape"]
    cell = L["cell_m"]
    G = len(L["crops"])
    lo, hi = int(L["parcel_min_m"] / cell), int(L["parcel_max_m"] / cell)
    organic_share = rng.uniform(*L["organic_share_range"])
    p_hedge = rng.uniform(*L["hedge_edge_prob_range"])
    n_roads = int(rng.integers(L["n_roads_range"][0], L["n_roads_range"][1] + 1))
    parcels = []
    _split(rng, 0, 0, S, S, lo, hi, parcels)
    code = np.empty((S, S), np.uint8)
    hedge = np.zeros((S, S), bool)
    axis = np.zeros((S, S), bool)
    p_crop = 1.0 - L["p_grassland"] - L["p_wood"]
    w0, w1 = L["hedge_width_m"]
    for (x0, y0, x1, y1) in parcels:
        u = rng.random()
        if u < p_crop:
            g = rng.choice(G, p=np.asarray(L["crop_share"]))
            code[y0:y1, x0:x1] = g + (G if rng.random() < organic_share else 0)
        elif u < p_crop + L["p_grassland"]:
            code[y0:y1, x0:x1] = 2 * G
        else:
            code[y0:y1, x0:x1] = 2 * G + 1
        # hedges along the parcel edges, inside the parcel, 2-4 m wide
        for side in range(4):
            if rng.random() >= p_hedge:
                continue
            w = max(1, int(round(rng.integers(w0, w1 + 1) / cell)))
            if side == 0:
                hedge[y0:y0 + w, x0:x1] = True
                axis[y0 + w // 2, x0:x1] = True
            elif side == 1:
                hedge[y1 - w:y1, x0:x1] = True
                axis[y1 - 1 - w // 2, x0:x1] = True
            elif side == 2:
                hedge[y0:y1, x0:x0 + w] = True
                axis[y0:y1, x0 + w // 2] = True
            else:
                hedge[y0:y1, x1 - w:x1] = True
                axis[y0:y1, x1 - 1 - w // 2] = True
    road = np.zeros((S, S), bool)
    rw = L["road_width_m"] / cell
    for _ in range(n_roads):
        if rng.random() < 0.5:
            ya, yb = rng.uniform(0.1, 0.9, 2) * S
            _road(road, (0, ya), (S - 1, yb), rw)
        else:
            xa, xb = rng.uniform(0.1, 0.9, 2) * S
            _road(road, (xa, 0), (xb, S - 1), rw)
    code[hedge] = 2 * G + 2
    code[road] = 2 * G + 3
    axis &= ~road
    info = {"organic_share_target": round(float(organic_share), 3),
            "hedge_edge_prob": round(float(p_hedge), 3), "n_roads": n_roads, "n_parcels": len(parcels)}
    return code, axis, info


def drift_layers(code, G, cell, lam):
    """Footprint of one treatment: 1 in conventional fields, exp(-d/lam) outside,
    d the distance to the nearest treated cell; near_crop = its crop."""
    treated = code < G
    if not treated.any():
        return np.zeros(code.shape, np.float16), np.full(code.shape, -1, np.int8)
    d, (iy, ix) = ndimage.distance_transform_edt(~treated, return_indices=True)
    drift = np.exp(-d * (cell / lam)).astype(np.float16)
    near = code[iy, ix].astype(np.int8)
    del iy, ix
    return drift, near


# --------------------------------------------------------------------------
def load_external_block(folder, cell_m, G):
    """Read a block written by R/export_spacemodR_layers.R or
    tools/mulot_site_to_block.py. Coarser cells (integer multiple of cell_m)
    are repeated to cell_m."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    H, W = meta["nrow"], meta["ncol"]
    k = meta["cell_m"] / cell_m
    if abs(k - round(k)) > 1e-6 or k < 1:
        raise ValueError(f"{folder}: cell {meta['cell_m']} m is not a multiple of {cell_m} m")
    k = int(round(k))

    def rd(name):
        a = np.fromfile(folder / meta["layers"][name], dtype="<f4").reshape(H, W)
        return np.repeat(np.repeat(a, k, 0), k, 1) if k > 1 else a

    lc, crop = rd("landclass"), rd("crop")
    org, hedge, road = rd("organic") > 0.5, rd("hedge") > 0.5, rd("road") > 0.5
    code = np.where(lc == 1, 2 * G, 2 * G + 1).astype(np.uint8)
    c = crop.astype(int)
    isc = (lc == 0) & (c >= 0) & (c < G)
    code[isc] = (c[isc] + np.where(org[isc], G, 0)).astype(np.uint8)
    code[(lc == 0) & ~isc] = 2 * G          # crop without a known crop: grass-like
    code[hedge] = 2 * G + 2
    code[road] = 2 * G + 3
    if "hedge_axis" in meta["layers"]:
        raw_axis = np.fromfile(folder / meta["layers"]["hedge_axis"], dtype="<f4").reshape(H, W) > 0.5
    else:
        raw_axis = (np.fromfile(folder / meta["layers"]["hedge"], dtype="<f4").reshape(H, W) > 0.5)
    if k > 1:
        # one line of k cells per coarse hedge cell, so that lengths stay right
        axis = np.zeros((H * k, W * k), bool)
        axis[k // 2::k, :] = np.repeat(raw_axis, k, 1)
    else:
        axis = raw_axis
    hs = rd("hs").astype(np.float16) if "hs" in meta["layers"] else None
    res = rd("resistance").astype(np.float16) if "resistance" in meta["layers"] else None
    info = {"source": str(folder), **meta.get("info", {})}
    origin = (meta.get("xmin"), meta.get("ymax"))
    return code, axis, hs, res, info, origin


def build_landscape(rng, cfg, external_dirs=None) -> Landscape:
    L = cfg["landscape"]
    cell = L["cell_m"]
    G = len(L["crops"])
    codes, axes, hss, ress, infos, origins = [], [], [], [], [], []
    if external_dirs:
        for d in external_dirs:
            c, a, h, r, info, o = load_external_block(d, cell, G)
            codes.append(c), axes.append(a), hss.append(h), ress.append(r)
            infos.append(info), origins.append(o)
        shapes = {c.shape for c in codes}
        if len(shapes) > 1:
            raise ValueError("external blocks must have the same size")
        S = codes[0].shape[0]
        central = (0.0, S * cell)                          # nests: anywhere (or given)
    else:
        S, central = tile_geometry(cfg)
        for _ in range(cfg["n_blocks"]):
            c, a, info = synth_block(rng, cfg, S)
            codes.append(c), axes.append(a), infos.append(info), origins.append(None)
    drift, near = zip(*[drift_layers(c, G, cell, L["drift_length_m"]) for c in codes])

    hsv = L["hs"]
    n_codes = 2 * G + 4
    hs_table = np.zeros(n_codes, np.float32)
    hs_table[:2 * G] = hsv["cover"]
    hs_table[2 * G] = hsv["grassland"]
    hs_table[2 * G + 1] = hsv["wood"]
    hs_table[2 * G + 2] = max(hsv["hedge_floor"], hsv["cover"])
    hs_table[2 * G + 3] = hsv["road"]
    res_table = np.full(n_codes, L["resistance"]["default"], np.float32)
    res_table[2 * G + 3] = L["resistance"]["road"]
    n = cfg["nights"]
    hgt = np.array([np.interp(np.arange(n), [0, max(n - 1, 1)], L["crop_height_m"][c])
                    for c in L["crops"]]).T                          # (nights, G)

    blocks = []
    for b, (c, a, info) in enumerate(zip(codes, axes, infos)):
        cropc = c < 2 * G
        info = dict(info)
        info["block"] = b
        info["organic_share"] = round(float((cropc & (c >= G)).sum() / max(cropc.sum(), 1)), 3)
        info["hedge_density_m_per_ha"] = round(float(a.sum() * cell / (c.size * cell ** 2 / 1e4)), 2)
        blocks.append(info)
    return Landscape(
        cell_m=cell, G=G, code=np.stack(codes), hedge_axis=np.stack(axes),
        drift=np.stack(drift), near_crop=np.stack(near),
        hs_raster=None if any(h is None for h in hss) or not hss else np.stack(hss),
        res_raster=None if any(r is None for r in ress) or not ress else np.stack(ress),
        hs_table=hs_table, res_table=res_table, crop_height=hgt, hs_cfg=hsv,
        central=central, blocks=blocks, origin=origins)


def add_observed_layers(rng, land: Landscape, intensity_g, cfg):
    """ppp_obs (true intensity x local log-normal bias + Gaussian noise) and the
    two distractors (random fields independent of everything)."""
    L = cfg["landscape"]
    B, H, W = land.shape
    inten = np.concatenate([np.asarray(intensity_g, np.float32), [0.0]])   # index -1 -> 0
    obs = np.empty((B, H, W), np.float16)
    bias_all = np.empty((B, H, W), np.float16)
    dis = np.empty((B, 2, H, W), np.float16)
    sc = [s / land.cell_m for s in L["distractor_scale_m"]]
    for b in range(B):
        ti = land.drift[b].astype(np.float32) * inten[land.near_crop[b]]
        bias = np.exp(L["ppp_obs_bias_sd"] * gaussian_field(rng, (H, W), L["ppp_obs_bias_scale_m"] / land.cell_m))
        noise = L["ppp_obs_noise_sd"] * ti.mean() * rng.standard_normal((H, W), dtype=np.float32)
        obs[b] = np.clip(ti * bias + noise, 0.0, None)
        bias_all[b] = bias
        dis[b, 0] = gaussian_field(rng, (H, W), sc[0])
        dis[b, 1] = gaussian_field(rng, (H, W), sc[1])
    land.ppp_obs, land.distractors, land.ppp_bias = obs, dis, bias_all
