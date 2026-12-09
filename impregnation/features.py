"""Inputs of the predictors: 1 m patches (CNN) and fixed buffers (MIND GLM).

Patch: size_px x size_px pixels of res_m (default 128 x 1 m) centred on the
nest, read directly from the 1 m layers (zero outside the tile). Channels:
 0 hs          habitat suitability (night in the middle of the window)
 1 hedge       hedge cell (0/1)
 2 ppp_obs     observed PPP deposit (noise + local bias)
 3 log_resist  ln(resistance) (roads)
 4 distract_1  smooth random field, independent of everything (artefact)
 5 distract_2  fine random texture, independent of everything (artefact)
 6 ppp_sub_obs  optional (patch.substance_channel): observed deposit of the
               individual's OWN substance, see SubstanceMaps

Buffers: discs of 20, 100 and 500 m around the nest, on the same layers and
the same nest position, computed at buffer_res_m (1 m for 20 and 100 m,
5 m aggregates for 500 m). They extend beyond the patch (the 500 m disc is
1 km wide): with 1 m pixels the patch covers the home range, the buffers
cover the landscape context of the MIND GLM.
    habitat_area_m2_r  semi-natural habitat (grassland, wood, hedge)
    hedge_length_m_r   length of hedge centre lines
    ppp_obs_mean_r     mean observed PPP deposit
    organic_ratio_r    organic crop area / crop area (0 without crops)
    ppp_sub_mean_r     optional: mean of the substance-specific map (SubstanceMaps)
"""
from __future__ import annotations

import numpy as np

CHANNELS = ["hs", "hedge", "ppp_obs", "log_resist", "distract_1", "distract_2"]
SUB_CHANNEL = "ppp_sub_obs"


class SubstanceMaps:
    """Substance-specific deposit map, as an analyst could build it from
    crop x substance x date records (which crop received which substance, when):

        map_s = (drift footprint x mean load of substance s on the nearest
                 treated crop over the exposure window + regional background_s)
                x the same local log-normal bias as ppp_obs + Gaussian noise.

    The mean load comes from Substances.analyst_mean_load: by default the true
    calendar and dissipation (best case); config patch.substance_map degrades it
    (date errors, unknown dates, regional use only, dose errors) and can blank
    out a share of the treated area (missing_share, parcel-scale patches).
    The bias field is the one of ppp_obs (same map quality); the noise has its
    own generator per (block, substance), so the landscape, the tracks and the
    hair values are unchanged with or without this channel."""

    def __init__(self, land, load_gs, background, noise_sd, seed, missing=None, index="crop"):
        """load_gs: (G, S) table indexed by the nearest crop (index="crop"), or
        (P+1, S) table indexed by the nearest parcel, row 0 = none (index="parcel")."""
        self.land = land
        self.index = index
        self.missing = missing          # (B,H,W) bool: treated area absent from the analyst's records
        if index == "parcel":
            self.load = np.asarray(load_gs, np.float32)
        else:
            self.load = np.vstack([np.asarray(load_gs, np.float32),
                                   np.zeros((1, load_gs.shape[1]), np.float32)])   # row -1 -> 0
        self.bg = np.asarray(background, np.float32)
        self.noise_sd = noise_sd
        self.seed = seed
        self._key, self._map = None, None

    def __call__(self, b, s):
        if self._key != (b, s):
            L = self.land
            idx = L.near_parcel[b] if self.index == "parcel" else L.near_crop[b]
            ti = L.drift[b].astype(np.float32) * self.load[idx, s]
            if self.missing is not None:
                ti[self.missing[b]] = 0.0
            ti += self.bg[s]
            rng = np.random.default_rng([self.seed, 7, b, s])
            noise = self.noise_sd * ti.mean() * rng.standard_normal(ti.shape, dtype=np.float32)
            self._map = np.clip(ti * L.ppp_bias[b].astype(np.float32) + noise, 0.0, None)
            self._key = (b, s)
        return self._map

    def stack(self, n_sub, dtype=np.float16):
        """All maps (B, S, H, W), for point lookups along tracks (analyst_deposit)."""
        B, H, W = self.land.shape
        out = np.empty((B, n_sub, H, W), dtype)
        for b in range(B):
            for s in range(n_sub):
                out[b, s] = self(b, s)
        return out


def analyst_deposit(land, maps, block, x, y, sub_idx):
    """Deposit read from the analyst's map at (x, y): maps (B, S, H, W) from
    SubstanceMaps.stack, or None to use ppp_obs (substance-blind map)."""
    B, H, W = land.shape
    ix = np.clip((x / land.cell_m).astype(np.int64), 0, W - 1)
    iy = np.clip((y / land.cell_m).astype(np.int64), 0, H - 1)
    inside = (x >= 0) & (x < W * land.cell_m) & (y >= 0) & (y < H * land.cell_m)
    if maps is None:
        v = land.ppp_obs[block, iy, ix]
    else:
        v = maps[block, sub_idx, iy, ix]
    return np.where(inside, v.astype(np.float64), 0.0)


def _window(a, cy, cx, half):
    """a[cy-half:cy+half, cx-half:cx+half] with zero padding outside."""
    H, W = a.shape
    out = np.zeros((2 * half, 2 * half), a.dtype)
    y0, y1, x0, x1 = cy - half, cy + half, cx - half, cx + half
    sy0, sx0 = max(y0, 0), max(x0, 0)
    sy1, sx1 = min(y1, H), min(x1, W)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
    return out


def extract_patches(land, nest_xy, block, size_px, res_m, night, dtype="float16", sub_maps=None, sub_idx=None,
                    crop_channels=False):
    """Patches [N, C, size_px, size_px]; C = 6, + 1 with sub_maps (SubstanceMaps)
    and sub_idx (substance of each individual), + G with crop_channels: drift
    footprint of each conventional crop (drift x [nearest treated crop = g]),
    substance-blind; the model has to learn which crop matters for which substance."""
    f = int(round(res_m / land.cell_m))
    if f < 1 or abs(f * land.cell_m - res_m) > 1e-6:
        raise ValueError("patch resolution must be a multiple of the cell size")
    half = size_px * f // 2
    n = len(block)
    n_ch = len(CHANNELS) + (sub_maps is not None) + (land.G if crop_channels else 0)
    out = np.empty((n, n_ch, size_px, size_px), dtype)
    hs_tab = land.hs_codes(night)
    lres = np.log(np.maximum(1.0, land.res_table))
    ix = (nest_xy[:, 0] / land.cell_m).astype(int)
    iy = (nest_xy[:, 1] / land.cell_m).astype(int)
    hedge = land.c_hedge
    B, H, W = land.shape
    def crop_fp(b):
        dr = _window(land.drift[b], iy[i], ix[i], half).astype(np.float32)
        nc = _window(land.near_crop[b], iy[i], ix[i], half)
        return [dr * (nc == g) for g in range(land.G)]

    # block, then substance: the substance map is computed once per (block, substance)
    order = np.lexsort((sub_idx, block)) if sub_maps is not None else range(n)
    for i in order:
        b = block[i]
        code = _window(land.code[b], iy[i], ix[i], half)
        inside = _window(np.ones((H, W), bool), iy[i], ix[i], half) if (
            iy[i] < half or ix[i] < half or iy[i] + half > H or ix[i] + half > W) else True
        if land.hs_raster is None:
            hs = np.where(inside, hs_tab[code], 0.0)
        else:
            # HS from the external raster, crop height applied (flat indices of the window)
            yy, xx = np.mgrid[iy[i] - half:iy[i] + half, ix[i] - half:ix[i] + half]
            okw = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            flat = (b * H + np.clip(yy, 0, H - 1)) * W + np.clip(xx, 0, W - 1)
            hs = np.where(okw, land.hs_at_flat(flat, night), 0.0)
        if land.res_raster is None:
            lr = np.where(inside, lres[code], 0.0)
        else:
            lr = np.log(np.maximum(1.0, _window(land.res_raster[b], iy[i], ix[i], half).astype(np.float32)))
        stack = np.stack([hs, (code == hedge) & inside, _window(land.ppp_obs[b], iy[i], ix[i], half), lr,
                          _window(land.distractors[b, 0], iy[i], ix[i], half),
                          _window(land.distractors[b, 1], iy[i], ix[i], half)]
                         + ([_window(sub_maps(b, sub_idx[i]), iy[i], ix[i], half)] if sub_maps is not None else [])
                         + (crop_fp(b) if crop_channels else [])
                         ).astype(np.float32)
        if f > 1:
            stack = stack.reshape(n_ch, size_px, f, size_px, f).mean(axis=(2, 4))
        out[i] = stack
    return out


def _disc(radius_cells):
    r = int(np.ceil(radius_cells))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2 <= radius_cells ** 2), r


def mind_buffers(land, nest_xy, block, radii_m, res_by_radius, crop_names=None):
    """MIND-style covariates in discs around each nest (see module doc).
    Block by block, so that only one block's layers are in memory.
    crop_names: also crop_fp_mean_<crop>_<r>, the mean drift footprint of each conventional
    crop in the disc (drift x [nearest treated crop = g], the layer of the crop channels of
    the patch): the buffer version of the crop-resolved information the JEPA and the CNN see."""
    G = land.G
    B, H, W = land.shape
    cell = land.cell_m
    n_codes = 2 * G + 4
    is_semi = np.zeros(n_codes, np.float32)
    is_semi[[land.c_grass, land.c_wood, land.c_hedge]] = 1
    is_org = np.zeros(n_codes, np.float32)
    is_org[G:2 * G] = 1
    is_crop = np.zeros(n_codes, np.float32)
    is_crop[:2 * G] = 1
    facs = {r: max(1, int(round(float(res_by_radius.get(str(r), cell)) / cell))) for r in radii_m}
    n_l = 5 + (G if crop_names is not None else 0)
    v = {r: np.zeros((len(block), n_l + 1)) for r in radii_m}
    for b in range(B):
        sel = np.flatnonzero(block == b)
        if sel.size == 0:
            continue
        c = land.code[b]
        L1 = [is_semi[c], land.hedge_axis[b].astype(np.float32),
              land.ppp_obs[b].astype(np.float32), is_org[c], is_crop[c]]
        if crop_names is not None:
            dr = land.drift[b].astype(np.float32)
            L1 += [dr * (land.near_crop[b] == g) for g in range(G)]
        L1 = np.stack(L1)
        layers = {}
        for r in radii_m:
            f = facs[r]
            if f not in layers:
                if f == 1:
                    layers[f] = L1
                else:
                    Hf, Wf = H // f, W // f
                    layers[f] = L1[:, :Hf * f, :Wf * f].reshape(n_l, Hf, f, Wf, f).mean(axis=(2, 4))
            Lf = layers[f]
            Hf, Wf = Lf.shape[1:]
            mask, rr = _disc(r / (cell * f))
            for i in sel:
                cy, cx = int(nest_xy[i, 1] / (cell * f)), int(nest_xy[i, 0] / (cell * f))
                if rr <= cy < Hf - rr and rr <= cx < Wf - rr:
                    win = Lf[:, cy - rr:cy + rr + 1, cx - rr:cx + rr + 1]
                    v[r][i, n_l] = mask.sum()
                else:                                   # disc crossing the tile edge
                    win = np.stack([_window(Lf[k], cy, cx, rr + 1)[1:, 1:] for k in range(n_l)])
                    ins = np.zeros((Hf, Wf), bool)
                    ins[max(cy - rr, 0):cy + rr + 1, max(cx - rr, 0):cx + rr + 1] = True
                    v[r][i, n_l] = (_window(ins, cy, cx, rr + 1)[1:, 1:] & mask).sum()
                v[r][i, :n_l] = win[:, mask].sum(axis=1)
        del L1, layers
    cols = {}
    for r in radii_m:
        f = facs[r]
        a = (cell * f) ** 2
        cols[f"habitat_area_m2_{r}"] = v[r][:, 0] * a
        cols[f"hedge_length_m_{r}"] = v[r][:, 1] * a / cell          # axis cells (1 cell wide) -> metres
        cols[f"ppp_obs_mean_{r}"] = v[r][:, 2] / np.maximum(v[r][:, n_l], 1.0)
        cols[f"organic_ratio_{r}"] = np.where(v[r][:, 4] > 0, v[r][:, 3] / np.maximum(v[r][:, 4], 1e-9), 0.0)
        for g, name in enumerate(crop_names or []):
            cols[f"crop_fp_mean_{name}_{r}"] = v[r][:, 5 + g] / np.maximum(v[r][:, n_l], 1.0)
    return cols


def substance_buffers(land, nest_xy, block, sub_idx, radii_m, res_by_radius, sub_maps):
    """ppp_sub_mean_r: mean of the individual's substance map in the disc of radius r
    (same discs and resolutions as mind_buffers)."""
    cell = land.cell_m
    B, H, W = land.shape
    facs = {r: max(1, int(round(float(res_by_radius.get(str(r), cell)) / cell))) for r in radii_m}
    out = {r: np.zeros(len(block)) for r in radii_m}
    for b in range(B):
        for s in np.unique(sub_idx[block == b]):
            sel = np.flatnonzero((block == b) & (sub_idx == s))
            L1 = sub_maps(b, s)
            for r in radii_m:
                f = facs[r]
                if f == 1:
                    Lf = L1
                else:
                    Hf, Wf = H // f, W // f
                    Lf = L1[:Hf * f, :Wf * f].reshape(Hf, f, Wf, f).mean(axis=(1, 3))
                Hf, Wf = Lf.shape
                mask, rr = _disc(r / (cell * f))
                ins = np.ones((Hf, Wf), bool)
                for i in sel:
                    cy, cx = int(nest_xy[i, 1] / (cell * f)), int(nest_xy[i, 0] / (cell * f))
                    win = _window(Lf, cy, cx, rr + 1)[1:, 1:]
                    m = _window(ins, cy, cx, rr + 1)[1:, 1:] & mask
                    out[r][i] = win[m].sum() / max(m.sum(), 1)
    return {f"ppp_sub_mean_{r}": out[r] for r in radii_m}
