"""Synthetic plant-protection substances and their application calendars.

The substances are SYNTHETIC (named SUB01, SUB02...): logKow, logKoa and the
soil DT50 are drawn in plausible ranges, not taken from a database, so that
no value can be mistaken for a real property. To use real substances, replace
`make_substances` by a table (e.g. from PPDB) with the same fields.

Roles of the properties in the prototype (deliberately simple):
- DT50: first-order dissipation of the deposit after each application;
- logKoa: volatilisation (low Koa = faster loss from the deposit, but more
  regional atmospheric background);
- logKow: toxicokinetics (see pbk.py: slower elimination and more hair
  incorporation for lipophilic substances).
"""
from __future__ import annotations

import numpy as np

LN2 = np.log(2.0)


class Substances:
    def __init__(self, rng, cfg, n_crops):
        S = cfg["substances"]
        n = S["n"]
        self.n = n
        self.names = [f"SUB{i + 1:02d}" for i in range(n)]
        self.logKow = rng.uniform(*S["logKow_range"], n)
        self.logKoa = rng.uniform(*S["logKoa_range"], n)
        lo, hi = np.log(S["dt50_days_range"])
        self.dt50 = np.exp(rng.uniform(lo, hi, n))
        # dissipation (1/day) = degradation + volatilisation
        self.k_vol = 0.1 * 10.0 ** (-(self.logKoa - 6.0))
        self.k_diss = LN2 / self.dt50 + self.k_vol
        # regional background (atmospheric), larger for volatile substances
        self.background = S["background_ref"] * 10.0 ** (-(self.logKoa - 8.0) / 2.0)

        # which crop uses which substance, and when (days; 0 = first night)
        use = rng.random((n_crops, n)) < S["p_use_per_crop"]
        for s in range(n):                       # each substance on >= 1 crop
            if not use[:, s].any():
                use[rng.integers(n_crops), s] = True
        a_lo, a_hi = S["apps_per_crop_range"]
        t0, t1 = S["season_start_day"], cfg["nights"]
        n_app = np.where(use, rng.integers(a_lo, a_hi + 1, (n_crops, n)), 0)
        A = int(n_app.max())
        app = np.full((n_crops, n, A), np.nan)
        for g in range(n_crops):
            for s in range(n):
                k = n_app[g, s]
                if k:
                    # applications in the daytime (no deposit during a night)
                    app[g, s, :k] = np.sort(np.floor(rng.uniform(t0, t1, k))) + 0.5
        self.use, self.n_app, self.app_days = use, n_app, app

    def load(self, t_day: float) -> np.ndarray:
        """Deposit load (G, S) at time t_day per unit footprint: sum over past
        applications of exp(-k_diss * age)."""
        age = t_day - self.app_days                       # (G,S,A)
        past = age >= 0
        val = np.where(past, np.exp(-self.k_diss[None, :, None] * np.where(past, age, 0.0)), 0.0)
        return val.sum(axis=2)

    def analyst_mean_load(self, rng, cfg, M) -> np.ndarray:
        """Mean load (G, S) over the exposure window as an analyst would compute it
        from imperfect records (config patch.substance_map, dict M):
          date_sd_days  Gaussian error on each application date;
          dates_known   false: only the number of applications per crop is known,
                        dates assumed uniform over the season;
          use           "crop": which crop receives which substance is known;
                        "region": only the regional total per substance (same load
                        on every crop);
          load_log_sd   log-normal error on the assumed dose per (crop, substance).
        With the defaults, the true mean load."""
        nights = cfg["nights"]
        t = np.arange(nights) + 1.0                                   # midnight of each night
        t0, t1 = cfg["substances"]["season_start_day"], nights
        k = self.k_diss[None, :, None, None]
        if M.get("dates_known", True):
            app = self.app_days.copy()
            sd = M.get("date_sd_days", 0.0)
            if sd > 0:
                app = app + rng.normal(0.0, sd, app.shape)            # NaN (no application) stays NaN
            age = t[None, None, None, :] - app[..., None]             # (G,S,A,T)
            past = age >= 0                                           # False for NaN
            val = np.where(past, np.exp(-k * np.where(past, age, 0.0)), 0.0)
            L = val.sum(axis=2).mean(axis=-1)                         # (G,S)
        else:
            grid = np.linspace(t0, t1, 400)[None, None, :, None]      # uniform application date
            age = t[None, None, None, :] - grid
            past = age >= 0
            one = np.where(past, np.exp(-k * np.where(past, age, 0.0)), 0.0).mean(axis=(2, 3))  # (1,S)
            L = self.n_app * one
        if M.get("use", "crop") == "region":
            L = np.broadcast_to(L.mean(axis=0, keepdims=True), L.shape).copy()
        lsd = M.get("load_log_sd", 0.0)
        if lsd > 0:
            L = L * np.exp(rng.normal(0.0, lsd, L.shape))
        return L

    def treatment_intensity(self) -> np.ndarray:
        """Number of applications per crop over the season (all substances):
        what an IFT- or sales-based map shows."""
        return self.n_app.sum(axis=1).astype(float)

    def table(self):
        return [dict(substance=self.names[s], logKow=round(float(self.logKow[s]), 3),
                     logKoa=round(float(self.logKoa[s]), 3), DT50_days=round(float(self.dt50[s]), 2),
                     crops_using=int(self.use[:, s].sum()))
                for s in range(self.n)]
