"""Inputs of the predictors: 1 m patches (CNN) and fixed buffers (MIND GLM).

Patch: size_px x size_px pixels of res_m (default 128 x 1 m) centred on the
nest, read directly from the 1 m layers (zero outside the tile). Channels:
 0 hs          habitat suitability (night in the middle of the window)
 1 hedge       hedge cell (0/1)
 2 ppp_obs     observed PPP deposit (noise + local bias)
 3 log_resist  ln(resistance) (roads)
 4 distract_1  smooth random field, independent of everything (artefact)
 5 distract_2  fine random texture, independent of everything (artefact)

Buffers: discs of 20, 100 and 500 m around the nest, on the same layers and
the same nest position, computed at buffer_res_m (1 m for 20 and 100 m,
5 m aggregates for 500 m). They extend beyond the patch (the 500 m disc is
1 km wide): with 1 m pixels the patch covers the home range, the buffers
cover the landscape context of the MIND GLM.
    habitat_area_m2_r  semi-natural habitat (grassland, wood, hedge)
    hedge_length_m_r   length of hedge centre lines
    ppp_obs_mean_r     mean observed PPP deposit
    organic_ratio_r    organic crop area / crop area (0 without crops)
"""
from __future__ import annotations

import numpy as np

CHANNELS = ["hs", "hedge", "ppp_obs", "log_resist", "distract_1", "distract_2"]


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


def extract_patches(land, nest_xy, block, size_px, res_m, night, dtype="float16"):
    f = int(round(res_m / land.cell_m))
    if f < 1 or abs(f * land.cell_m - res_m) > 1e-6:
        raise ValueError("patch resolution must be a multiple of the cell size")
    half = size_px * f // 2
    n = len(block)
    out = np.empty((n, len(CHANNELS), size_px, size_px), dtype)
    hs_tab = land.hs_codes(night)
    lres = np.log(np.maximum(1.0, land.res_table))
    ix = (nest_xy[:, 0] / land.cell_m).astype(int)
    iy = (nest_xy[:, 1] / land.cell_m).astype(int)
    hedge = land.c_hedge
    B, H, W = land.shape
    for i in range(n):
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
                          _window(land.distractors[b, 1], iy[i], ix[i], half)]).astype(np.float32)
        if f > 1:
            stack = stack.reshape(len(CHANNELS), size_px, f, size_px, f).mean(axis=(2, 4))
        out[i] = stack
    return out


def _disc(radius_cells):
    r = int(np.ceil(radius_cells))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2 <= radius_cells ** 2), r


def mind_buffers(land, nest_xy, block, radii_m, res_by_radius):
    """MIND-style covariates in discs around each nest (see module doc).
    Block by block, so that only one block's layers are in memory."""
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
    v = {r: np.zeros((len(block), 6)) for r in radii_m}
    for b in range(B):
        sel = np.flatnonzero(block == b)
        if sel.size == 0:
            continue
        c = land.code[b]
        L1 = np.stack([is_semi[c], land.hedge_axis[b].astype(np.float32),
                       land.ppp_obs[b].astype(np.float32), is_org[c], is_crop[c]])
        layers = {}
        for r in radii_m:
            f = facs[r]
            if f not in layers:
                if f == 1:
                    layers[f] = L1
                else:
                    Hf, Wf = H // f, W // f
                    layers[f] = L1[:, :Hf * f, :Wf * f].reshape(5, Hf, f, Wf, f).mean(axis=(2, 4))
            Lf = layers[f]
            Hf, Wf = Lf.shape[1:]
            mask, rr = _disc(r / (cell * f))
            for i in sel:
                cy, cx = int(nest_xy[i, 1] / (cell * f)), int(nest_xy[i, 0] / (cell * f))
                if rr <= cy < Hf - rr and rr <= cx < Wf - rr:
                    win = Lf[:, cy - rr:cy + rr + 1, cx - rr:cx + rr + 1]
                    v[r][i, 5] = mask.sum()
                else:                                   # disc crossing the tile edge
                    win = np.stack([_window(Lf[k], cy, cx, rr + 1)[1:, 1:] for k in range(5)])
                    ins = np.zeros((Hf, Wf), bool)
                    ins[max(cy - rr, 0):cy + rr + 1, max(cx - rr, 0):cx + rr + 1] = True
                    v[r][i, 5] = (_window(ins, cy, cx, rr + 1)[1:, 1:] & mask).sum()
                v[r][i, :5] = win[:, mask].sum(axis=1)
        del L1, layers
    cols = {}
    for r in radii_m:
        f = facs[r]
        a = (cell * f) ** 2
        cols[f"habitat_area_m2_{r}"] = v[r][:, 0] * a
        cols[f"hedge_length_m_{r}"] = v[r][:, 1] * a / cell          # axis cells (1 cell wide) -> metres
        cols[f"ppp_obs_mean_{r}"] = v[r][:, 2] / np.maximum(v[r][:, 5], 1.0)
        cols[f"organic_ratio_{r}"] = np.where(v[r][:, 4] > 0, v[r][:, 3] / np.maximum(v[r][:, 4], 1e-9), 0.0)
    return cols
