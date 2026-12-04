"""Fallback PBK model: gut -> central -> hair (one-way incorporation).

Same linear model and same conventions as rPBK (Qonfluens/rPBK), so that the
two can be swapped and cross-checked (R/pbk_rpbk.R):

    dC/dt = E C + b r(t)

- compartments, in this order: gut, central, hair;
- E[i, j] = rate from j to i (i <- j); E[i, i] = -ke[i] - sum_{j != i} k[j, i];
- r(t) = intake rate, piecewise constant, entering the gut (rPBK:
  `exposurePBK(time, value, compartment = "gut")`), so b = (1, 0, 0).

Rates (1/h):
- gut -> central: ka;
- central elimination: ke = ke_ref * 10^(ke_slope * (logKow - 3)) (metabolism, excretion);
- central -> hair: khair = khair_ref * 10^(khair_slope * (logKow - 3));
  ONE-WAY: nothing returns from the keratinised shaft to the blood;
- hair "elimination": kdil = ln 2 / hair_turnover (growth, moult, renewal of
  the sampled hair; 0 = the hair keeps everything).
Each individual has its own ke and khair (log-normal variability).

The solution is exact for a piecewise-constant intake: for a step dt,
C(t + dt) = Phi C(t) + Gamma r, with Phi = exp(E dt) and Gamma the last
column of exp([[E, b], [0, 0]] dt) (valid even when E is singular).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

COMPARTMENTS = ("gut", "central", "hair")


class PBK:
    def __init__(self, rng, cfg, logKow_ind):
        P = cfg["pbk"]
        n = len(logKow_ind)
        sd = P["iiv_sd"]
        self.ka = np.full(n, P["ka_per_h"])
        self.ke = P["ke_ref_per_h"] * 10.0 ** (P["ke_slope_logKow"] * (logKow_ind - 3.0)) \
            * np.exp(rng.normal(0, sd, n))
        self.khair = P["khair_ref_per_h"] * 10.0 ** (P["khair_slope_logKow"] * (logKow_ind - 3.0)) \
            * np.exp(rng.normal(0, sd, n))
        td = P["hair_turnover_days"]
        self.kdil = np.full(n, np.log(2.0) / (td * 24.0) if td > 0 else 0.0)
        self.E = self.matrix()
        self.C = np.zeros((n, 3))
        self._cache = {}

    def matrix(self):
        n = len(self.ka)
        E = np.zeros((n, 3, 3))
        E[:, 0, 0] = -self.ka
        E[:, 1, 0] = self.ka                       # central <- gut
        E[:, 1, 1] = -(self.ke + self.khair)
        E[:, 2, 1] = self.khair                    # hair <- central (one way)
        E[:, 2, 2] = -self.kdil
        return E

    def propagators(self, dt_h: float):
        if dt_h not in self._cache:
            n = self.E.shape[0]
            M = np.zeros((n, 4, 4))
            M[:, :3, :3] = self.E * dt_h
            M[:, 0, 3] = dt_h                      # b = (1, 0, 0)
            X = expm(M)
            self._cache[dt_h] = (X[:, :3, :3].copy(), X[:, :3, 3].copy())
        return self._cache[dt_h]

    def step(self, r, dt_h: float):
        """Advance every individual by dt_h hours with a constant intake r (N,)."""
        Phi, Gam = self.propagators(dt_h)
        self.C = np.einsum("nij,nj->ni", Phi, self.C) + Gam * r[:, None]
        return self.C

    @classmethod
    def panel(cls, rng, cfg, logKow_s, n):
        """n individuals x S substances, flattened as i * S + s. Individual
        variability of ke and khair = shared individual effect (share
        pbk.iiv_shared_share of the variance, same for every substance of an
        individual) + substance-specific effect."""
        S = len(logKow_s)
        P = cfg["pbk"]
        sd, rho = P["iiv_sd"], P.get("iiv_shared_share", 0.5)
        self = cls(rng, cfg, np.tile(np.asarray(logKow_s, float), n))
        lk = np.tile(np.asarray(logKow_s, float), n)

        def eff():
            u = np.repeat(rng.normal(0, 1, n), S)
            e = rng.normal(0, 1, n * S)
            return np.exp(sd * (np.sqrt(rho) * u + np.sqrt(1 - rho) * e))
        self.ke = P["ke_ref_per_h"] * 10.0 ** (P["ke_slope_logKow"] * (lk - 3.0)) * eff()
        self.khair = P["khair_ref_per_h"] * 10.0 ** (P["khair_slope_logKow"] * (lk - 3.0)) * eff()
        self.E = self.matrix()
        self._cache = {}
        return self

    def set_rates(self, ke, khair):
        self.ke, self.khair = np.asarray(ke, float), np.asarray(khair, float)
        self.E = self.matrix()
        self._cache = {}

    def rates_table(self, idx):
        return [dict(ka=self.ka[i], ke=self.ke[i], khair=self.khair[i], kdil=self.kdil[i])
                for i in idx]
