"""Farms, municipalities and sales records (config "farms"; off by default).

Truth. Conventional crop parcels are the connected patches of each crop code
(adjacent fields of the same crop merge, like land-register blocks). Each tile
is split into municipalities (Voronoi cells of random seeds). Farms have a
seat (a point, hence a municipality) and receive parcels with a probability
that decays with the distance to the seat, so a farm can work parcels in a
neighbouring municipality. For every crop it grows and every substance
authorised on that crop (Substances.use), a farm uses the substance or not
(p_use), with its own dose factor and its own dates (crop calendar + farm
shift). The deposit of a parcel therefore depends on its farm, not only on its
crop.

Observation. Sales of each substance are recorded per municipality of the
buying farm (its seat): sum over its parcels of area x dose x number of
applications. Parcel crops are known; the farm of a parcel is not.

Downscaling (analyst). The sold mass of a municipality is spread over the
conventional parcels whose crop admits the substance, with weights
    area x applications per season x use share u[crop, substance]
    x exp(-distance(parcel, municipality) / range)
and mass conservation per municipality. range and u are unknown: each member
of the ensemble draws them from their priors, which gives an ensemble of
parcel loads; its mean (and spread) is the analyst's parcel table. Dates are
unknown: the time profile is that of one application at a date uniform over
the season (Substances.analyst_mean_load, dates_known=false).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


class Farms:
    def __init__(self, rng, cfg, land, subst):
        F = cfg["farms"]
        self.cfg = F
        B, H, W = land.shape
        G, cell = land.G, land.cell_m
        S = subst.n
        self.subst = subst
        # ---------------------------------------------------------------- parcels
        labels = np.zeros((B, H, W), np.int32)           # global parcel id, 0 = none
        p_block, p_crop, p_area, p_cx, p_cy = [], [], [], [], []
        nxt = 1
        for b in range(B):
            for g in range(G):
                lab, n = ndimage.label(land.code[b] == g)
                if n == 0:
                    continue
                m = lab > 0
                labels[b][m] = lab[m] + (nxt - 1)
                idx = np.arange(1, n + 1)
                area = ndimage.sum_labels(m, lab, idx)
                cy, cx = np.array(ndimage.center_of_mass(m, lab, idx)).T
                p_block += [b] * n
                p_crop += [g] * n
                p_area += list(area * cell ** 2)
                p_cx += list((cx + 0.5) * cell)
                p_cy += list((cy + 0.5) * cell)
                nxt += n
        self.P = nxt - 1
        self.p_block, self.p_crop = np.array(p_block, int), np.array(p_crop, int)
        self.p_area, self.p_xy = np.array(p_area), np.stack([p_cx, p_cy], 1)
        # nearest conventional parcel of every cell (same rule as drift_layers)
        near = np.zeros((B, H, W), np.int32)
        for b in range(B):
            treated = labels[b] > 0
            if treated.any():
                _, (iy, ix) = ndimage.distance_transform_edt(~treated, return_indices=True)
                near[b] = labels[b][iy, ix]
        land.near_parcel = near
        del labels
        # ---------------------------------------------------------- municipalities
        side = H * cell
        k_per = max(1, int(round(side ** 2 / (F["commune_area_km2"] * 1e6))))
        self.k_per = k_per
        self.seeds = rng.uniform(0, side, (B, k_per, 2))          # (B, K, 2) metres
        self.n_communes = B * k_per
        # ------------------------------------------------------------------ farms
        f_block, f_xy = [], []
        p_farm = np.empty(self.P, int)
        for b in range(B):
            sel = np.flatnonzero(self.p_block == b)
            nf = max(1, int(np.ceil(len(sel) / F["parcels_per_farm"])))
            xy = rng.uniform(0, side, (nf, 2))
            d = np.hypot(*(self.p_xy[sel][:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
            w = np.exp(-d / F["farm_range_m"])
            w /= w.sum(1, keepdims=True)
            u = rng.random(len(sel))
            p_farm[sel] = len(f_block) + (w.cumsum(1) < u[:, None]).sum(1)
            f_block += [b] * nf
            f_xy.append(xy)
        self.f_block, self.f_xy = np.array(f_block), np.concatenate(f_xy)
        self.nF = len(f_block)
        self.p_farm = p_farm
        self.f_commune = np.array([self.commune_of(self.f_block[f], self.f_xy[f]) for f in range(self.nF)])
        self.p_commune = np.array([self.commune_of(self.p_block[p], self.p_xy[p]) for p in range(self.P)])
        # --------------------------------------------------------------- practice
        A = subst.app_days.shape[2]
        self.uses = (rng.random((self.nF, G, S)) < F["p_use"]) & subst.use[None]
        self.dose = np.exp(rng.normal(0.0, F["dose_log_sd"], (self.nF, G, S)))
        shift = rng.normal(0.0, F["date_sd_days"], (self.nF, G, S, 1))
        self.app = subst.app_days[None] + shift                   # (F, G, S, A), NaN kept
        # per parcel (+ row 0 = no parcel)
        f, g = self.p_farm, self.p_crop
        self.pp_amp = np.zeros((self.P + 1, S))
        self.pp_amp[1:] = self.uses[f, g] * self.dose[f, g]      # (P, S)
        self.pp_app = np.full((self.P + 1, S, A), np.nan)
        self.pp_app[1:] = self.app[f, g]
        # ------------------------------------------------------------------ sales
        napp = subst.n_app                                         # (G, S)
        q = self.p_area[:, None] * self.pp_amp[1:] * napp[g]       # (P, S)
        self.sales = np.zeros((self.n_communes, S))
        np.add.at(self.sales, self.f_commune[self.p_farm], q)

    # ------------------------------------------------------------------ helpers
    def commune_of(self, b, xy):
        d = np.hypot(*(self.seeds[b] - np.asarray(xy)[None, :]).T)
        return b * self.k_per + int(np.argmin(d))

    def load(self, t_day):
        """True load (P+1, S) at t_day (row 0 = no parcel): sum over the farm's
        applications of exp(-k_diss x age), x use x dose."""
        age = t_day - self.pp_app
        past = age >= 0
        v = np.where(past, np.exp(-self.subst.k_diss[None, :, None] * np.where(past, age, 0.0)), 0.0)
        return self.pp_amp * v.sum(axis=2)

    def true_mean_load(self, nights):
        return np.mean([self.load(d + 1.0) for d in range(nights)], axis=0)

    def _dist_to_commune(self):
        """(P, K) distance from each parcel centroid to each municipality of its
        block (0 inside; else distance to the bisector with its own cell)."""
        K = self.k_per
        out = np.zeros((self.P, K))
        for p in range(self.P):
            b = self.p_block[p]
            s = self.seeds[b]
            d2 = ((s - self.p_xy[p]) ** 2).sum(1)
            own = int(np.argmin(d2))
            sep = np.hypot(*(s - s[own]).T)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[p] = np.where(sep > 0, (d2 - d2[own]) / (2 * sep), 0.0)
        return np.maximum(out, 0.0)

    def downscale(self, rng, cfg, M):
        """Analyst's ensemble of parcel loads from sales (see module doc).
        Returns (mean, sd), each (P+1, S), time-averaged loads."""
        Sc = M.get("sales", {})
        n_mem = Sc.get("n_members", 16)
        r_lo, r_hi = np.log(Sc.get("range_m", [200.0, 3000.0]))
        a_b = Sc.get("use_beta", [2.0, 2.0])
        G, S = self.subst.use.shape
        napp = self.subst.n_app.astype(float)
        auth = self.subst.use.astype(float)
        # time profile of one application at a date uniform over the season
        one = self.subst.analyst_mean_load(rng, cfg, {"dates_known": False})       # n_app x one(s)
        with np.errstate(divide="ignore", invalid="ignore"):
            per_app = np.where(napp > 0, one / np.maximum(napp, 1), 0.0).max(axis=0)  # (S,)
        D = self._dist_to_commune()                                # (P, K)
        g = self.p_crop
        base = self.p_area[:, None] * auth[g] * napp[g]            # (P, S)
        mem = np.zeros((n_mem, self.P + 1, S))
        for m in range(n_mem):
            lam = np.exp(rng.uniform(r_lo, r_hi))
            u = rng.beta(a_b[0], a_b[1], (G, S))
            w0 = base * u[g]                                       # (P, S)
            K = np.exp(-D / lam)                                   # (P, K)
            mass = np.zeros((self.P, S))
            for b in range(len(self.seeds)):
                sel = np.flatnonzero(self.p_block == b)
                Q = self.sales[b * self.k_per:(b + 1) * self.k_per]   # (K, S)
                for s in range(S):
                    W = w0[sel, s][:, None] * K[sel]               # (p, K)
                    tot = W.sum(0)
                    ok = tot > 0
                    mass[sel, s] = (W[:, ok] / tot[ok] * Q[ok, s]).sum(1)
            # load per parcel = applications per area (mass / area / dose 1) x time profile per application
            mem[m, 1:] = mass / self.p_area[:, None] * per_app[None, :]
        return mem.mean(0), mem.std(0)

    def summary(self):
        return {"n_parcels": int(self.P), "n_farms": int(self.nF), "n_communes": int(self.n_communes),
                "communes_per_block": int(self.k_per),
                "share_parcels_outside_seat_commune": round(float(np.mean(
                    self.p_commune != self.f_commune[self.p_farm])), 3)}
