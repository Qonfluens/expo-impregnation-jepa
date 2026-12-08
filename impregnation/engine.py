"""Exposure -> PBK -> hourly recording, shared by the simulated movement
(movement.MulotLite) and the replay of real MULOT trajectories (mulot_io).

Time is counted in integer MINUTES since noon of the start day; trajectory
bins are clock hours from that noon (T = 24 x nights). A movement source
calls `step(t, dt, ...)` for each 10-min step with the position reached;
between steps (day, nest) the kinetics go on with no intake.
"""
from __future__ import annotations

import numpy as np

TRAJ_CHANNELS = ["x_rel_m", "y_rel_m", "hs", "hedge", "active",
                 "ext_deposit", "c_central", "c_hair", "ext_deposit_obs"]
# ext_deposit_obs: the deposit an analyst's map gives at the same positions (substance map
# if patch.substance_channel, else ppp_obs; time-averaged). It does not drive the PBK: it is
# what a movement simulator fed with real inputs would record, for the JEPA target view.
# Optional extra channels (config tracks.crop_channels): crop_fp_<crop>, the drift footprint of
# each conventional crop at the position (substance-blind; the crop register is public).


class Engine:
    def __init__(self, n, n_bins, pbk, conc_scale, record_ids=(), panel=None, extra=()):
        """panel: optional PBK of n x S (individual, substance) pairs, flattened
        i * S + s, driven by the deposit of every substance at the same positions.
        extra: names of extra time-averaged channels, appended after TRAJ_CHANNELS."""
        self.n, self.T = n, n_bins
        self.channels = list(TRAJ_CHANNELS) + list(extra)
        self.pbk, self.scale = pbk, conc_scale
        self.panel = panel
        self.r_panel = None
        self.ext_panel = None
        self.traj = np.zeros((n, n_bins, len(self.channels)), np.float32)
        self.cnt = np.zeros(n_bins, np.int64)
        self.t = 0
        self.ext_tot = np.zeros(n)
        self.profiles = {i: [] for i in record_ids}

    def _advance(self, r, t1):
        """Kinetics from self.t to t1 (minutes) with intake r, split at hours."""
        while self.t < t1:
            nxt = min(t1, (self.t // 60 + 1) * 60)
            self.pbk.step(r, (nxt - self.t) / 60.0)
            if self.panel is not None:
                rp = self.r_panel if self.r_panel is not None else np.zeros(self.panel.C.shape[0])
                self.panel.step(rp, (nxt - self.t) / 60.0)
            b = min((nxt - 1) // 60, self.T - 1)
            self.traj[:, b, 6] = self.pbk.C[:, 1] * self.scale
            self.traj[:, b, 7] = self.pbk.C[:, 2] * self.scale
            self.t = nxt

    def zero_until(self, t1):
        if t1 > self.t:
            for i, p in self.profiles.items():
                if not p or p[-1][1] != 0.0:
                    p.append((self.t / 60.0, 0.0))
            self._advance(np.zeros(self.n), t1)

    def step(self, t, dt, rel_xy, hs, hedge, moving, dep, contact=1.0, dep_obs=None, dep_panel=None, extra=None):
        """One step [t, t+dt) at the position reached; dep = external deposit;
        dep_panel (n, S) = deposit of every substance (panel only); extra (n, k) = extra channels."""
        self.zero_until(t)
        r = contact * dep
        if self.panel is not None:
            cp = np.asarray(contact, float)
            self.r_panel = ((cp[:, None] if cp.ndim == 1 else cp) * dep_panel).reshape(-1)
            if self.ext_panel is None:
                self.ext_panel = np.zeros(dep_panel.shape)
            self.ext_panel += dep_panel * dt / 60.0
        for i, p in self.profiles.items():
            p.append((t / 60.0, float(r[i])))
        b = min(t // 60, self.T - 1)
        self.traj[:, b, 0:2] = rel_xy
        self.traj[:, b, 2] += hs
        self.traj[:, b, 3] += hedge
        self.traj[:, b, 4] += moving
        self.traj[:, b, 5] += dep
        if dep_obs is not None:
            self.traj[:, b, 8] += dep_obs
        if extra is not None:
            self.traj[:, b, 9:] += extra
        self.cnt[b] += 1
        self.ext_tot += dep * dt / 60.0
        self._advance(r, t + dt)
        self.r_panel = None

    def finish(self, t_end, hs_nest, hedge_nest):
        self.zero_until(t_end)
        tr = self.traj
        has = self.cnt > 0
        tr[:, has, 2:6] /= self.cnt[has][None, :, None]
        tr[:, has, 8:] /= self.cnt[has][None, :, None]
        tr[:, ~has, 0:2] = 0.0
        tr[:, ~has, 2] = hs_nest[:, None]
        tr[:, ~has, 3] = hedge_nest[:, None]
        tr[:, ~has, 4:6] = 0.0
        tr[:, ~has, 8:] = 0.0
        return tr


def deposit(land, block, x, y, load_gs, sub_idx, background):
    """External deposit at (x, y): drift footprint of the nearest treated field
    x load of its crop for the individual's substance, + regional background."""
    B, H, W = land.shape
    ix = np.clip((x / land.cell_m).astype(np.int64), 0, W - 1)
    iy = np.clip((y / land.cell_m).astype(np.int64), 0, H - 1)
    flat = (block * H + iy) * W + ix
    dr = land.drift.reshape(-1)[flat].astype(np.float64)
    if getattr(land, "near_parcel", None) is not None:
        # farms (impregnation/farms.py): load table per parcel, row 0 = no parcel
        ld = load_gs[land.near_parcel.reshape(-1)[flat], sub_idx]
    else:
        g = land.near_crop.reshape(-1)[flat]
        ld = np.where(g >= 0, load_gs[np.maximum(g, 0), sub_idx], 0.0)
    inside = (x >= 0) & (x < W * land.cell_m) & (y >= 0) & (y < H * land.cell_m)
    return np.where(inside, dr * ld, 0.0) + background


def crop_footprint(land, block, x, y):
    """Drift footprint of each conventional crop at (x, y): (n, G), drift x [nearest treated crop = g]."""
    B, H, W = land.shape
    ix = np.clip((x / land.cell_m).astype(np.int64), 0, W - 1)
    iy = np.clip((y / land.cell_m).astype(np.int64), 0, H - 1)
    flat = (block * H + iy) * W + ix
    dr = land.drift.reshape(-1)[flat].astype(np.float32)
    g = land.near_crop.reshape(-1)[flat]
    inside = (x >= 0) & (x < W * land.cell_m) & (y >= 0) & (y < H * land.cell_m)
    fp = dr[:, None] * (g[:, None] == np.arange(land.G)[None, :])
    return np.where(inside[:, None], fp, 0.0).astype(np.float32)
