"""Simplified MULOT: nightly movement of adult wood mice, vectorised.

Rules and parameters follow the MULOT individual-based model (Qonfluens,
manuscript in preparation), simplified and vectorised:

- nights from civil dusk to civil dawn (twilight.py), 10-min steps;
- target distance per night D ~ lognormal(mean 340 m F / 1 000 m M, CV 0.4),
  drawn once; speed recomputed at each dusk so that D is reached despite
  pauses and nest halts:
      v = D / (T 3600 f_mobile),  f_mobile = (1 - s_pause) b / (b + h/60),
      s_pause = p Dp / (1 + p Dp),  Dp = 8 steps, b = 30 h, h = 31 min,
  bounded by [0.002, 0.10] m/s; step L = v 600 exp(eps - 0.125), eps ~ N(0, 0.5);
- heading: 11 headings in [-90, +90] deg, score
      w_pers cos d + w_hab HS(3 m ahead) + gamma N_F(arrival)
      - w_nest (max(0, d_nest - R)/R)^2 - w_res ln r(arrival)
  (w_pers 1, w_hab 2, gamma -1 F / +0.5 M, w_nest 45, w_res 0.5),
  R = 0.85 sqrt(A/pi) with A = 2 000 m2 F / 11 000 m2 M; softmax beta = 2;
  off-map headings excluded, all excluded = U-turn; heading home adds
  3 cos(heading - bearing to the nest);
- activity budget, four states: MOVING; PAUSE (hunger counter ~ Erlang(4,
  mean 1/p moving steps), p = 0.13 F / 0.05 M; pause ~ geometric, mean 80
  min, on the spot); HOME (start with probability 1/(6 b) per moving step,
  b = 30 h); AT NEST (reached within max(5 m, L): halt ~ geometric, mean
  31 min, then leaves with a random heading). In the last hour before dawn
  pauses end and every mouse heads home.

Simplifications kept (agreed): N_F counted on a 5 m grid in a 5 x 5 box
(25 m square, 625 m2, vs a 15 m disc, 707 m2); no nest change, no male
refuge, no rule A (no harvest in May), no mortality; nights start at the nest.
"""
from __future__ import annotations

import numpy as np

MOVING, PAUSE, HOME, NEST = 0, 1, 2, 3


class MulotLite:
    def __init__(self, rng, cfg, land, block, nest_xy, sex, dist_factor=1.0, home_range_factor=1.0):
        """dist_factor, home_range_factor: per-individual multipliers (species)."""
        M = cfg["movement"]
        self.rng, self.M, self.land = rng, M, land
        self.block = block
        self.nest = nest_xy.astype(np.float64)
        self.female = sex == "F"
        n = self.n = len(block)
        B, H, W = land.shape
        self.B, self.H, self.W = B, H, W
        self.cell = land.cell_m
        self.extent = W * self.cell
        self.dt = M["step_min"] * 60.0
        D = np.where(self.female, M["distance_night_F"], M["distance_night_M"])
        sig = np.sqrt(np.log(1 + M["cv_distance"] ** 2))
        self.D = D * np.exp(rng.normal(-sig ** 2 / 2, sig, n)) * dist_factor
        self.p_pause = np.where(self.female, M["p_pause_F"], M["p_pause_M"])
        Dp = M["pause_mean_steps"]
        s_pause = self.p_pause * Dp / (1 + self.p_pause * Dp)
        b, h = M["excursion_mean_h"], M["nest_halt_mean_min"]
        self.f_mobile = (1 - s_pause) * b / (b + h / 60.0)
        self.p_return = 1.0 / (6.0 * b)
        A = np.where(self.female, M["home_range_F_m2"], M["home_range_M_m2"]) * home_range_factor
        self.radius = M["k_radius"] * np.sqrt(A / np.pi)
        self.gamma = np.where(self.female, M["gamma_F"], M["gamma_M"])
        k = M["n_directions"]
        amax = np.deg2rad(M["angle_max_deg"])
        self.dang = -amax + np.arange(k) * (2 * amax / (k - 1))
        self.cos_dang = np.cos(self.dang)
        self._code = land.code.reshape(-1)
        self._hedge_code = land.c_hedge
        # social grid
        self.sc = M["social_cell_m"]
        self.SH = int(np.ceil(self.extent / self.sc))
        self.box = int(round(2 * M["social_radius_m"] / self.sc)) | 1     # odd: 5 for 15 m / 5 m
        r = self.box // 2
        P = self.SH + 2 * r
        self._grid = np.zeros(self.B * P * P, np.int32)
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        self._offs = (dy * P + dx).ravel()

    # -------------------------------------------------------------- lookups
    def flat(self, x, y, b):
        ix = np.clip((x / self.cell).astype(np.int64), 0, self.W - 1)
        iy = np.clip((y / self.cell).astype(np.int64), 0, self.H - 1)
        return (b * self.H + iy) * self.W + ix

    def inside(self, x, y):
        return (x >= 0) & (x < self.extent) & (y >= 0) & (y < self.extent)

    def hs_at(self, x, y, night):
        return self.land.hs_at_flat(self.flat(x, y, self.block), night)

    def hedge_at(self, x, y):
        return self._code[self.flat(x, y, self.block)] == self._hedge_code

    # -------------------------------------------------------------- nights
    def start_night(self, n_steps: int, night: int):
        rng, n = self.rng, self.n
        self.night = night
        self.n_steps = n_steps
        T = n_steps * self.dt / 3600.0
        self.speed = np.clip(self.D / (T * 3600.0 * self.f_mobile), self.M["speed_min"], self.M["speed_max"])
        self.x, self.y = self.nest[:, 0].copy(), self.nest[:, 1].copy()
        self.heading = rng.uniform(0, 2 * np.pi, n)
        self.state = np.full(n, MOVING, np.int8)
        self.hunger = self._draw_hunger(np.ones(n, bool))
        self.left = np.zeros(n, np.int64)      # remaining steps of a pause or nest halt
        self.dist_night = np.zeros(n)
        self.max_d_nest = np.zeros(n)
        self.n_moving = np.zeros(n)
        self.n_returns = np.zeros(n)
        self._hs_tab = self.land.hs_codes(night) if self.land.hs_raster is None else None

    def _draw_hunger(self, mask):
        k = self.M["meal_erlang_shape"]
        g = self.rng.gamma(k, 1.0 / (k * self.p_pause))
        return np.where(mask, np.round(g), getattr(self, "hunger", 0)).astype(np.int64)

    def _hs_flat(self, flat):
        if self._hs_tab is not None:
            return self._hs_tab[self._code[flat]]
        return self.land.hs_at_flat(flat, self.night)

    def _female_counts(self, gx, gy, b2):
        """Number of females in the box x box cells around each (gx, gy):
        females are added to a padded grid, the box is gathered, then removed."""
        f = self.female
        r = self.box // 2
        P = self.SH + 2 * r
        sx = np.clip((self.x[f] / self.sc).astype(np.int64), 0, self.SH - 1) + r
        sy = np.clip((self.y[f] / self.sc).astype(np.int64), 0, self.SH - 1) + r
        idx = (self.block[f] * P + sy) * P + sx
        np.add.at(self._grid, idx, 1)
        base = (b2 * P + gy + r) * P + gx + r
        cnt = self._grid[base[..., None] + self._offs].sum(axis=-1)
        np.add.at(self._grid, idx, -1)
        return cnt

    def step(self, k_step: int):
        """One 10-min step. Returns (moved, state) after the step."""
        M, rng, n = self.M, self.rng, self.n
        last_hour = k_step >= self.n_steps - 6
        st = self.state
        if last_hour:
            # last hour: pauses end, every mouse heads home; those at the nest stay
            st[:] = np.where(st == NEST, NEST, HOME)
        else:
            # pauses and nest halts run down
            busy = (st == PAUSE) | (st == NEST)
            self.left = np.where(busy, self.left - 1, self.left)
            end_pause = (st == PAUSE) & (self.left <= 0)
            end_halt = (st == NEST) & (self.left <= 0)
            st[end_pause] = MOVING
            self.hunger = np.where(end_pause, self._draw_hunger(end_pause), self.hunger)
            st[end_halt] = MOVING
            self.heading = np.where(end_halt, rng.uniform(0, 2 * np.pi, n), self.heading)
            # rare returns to the nest
            go = (st == MOVING) & (rng.random(n) < self.p_return)
            st[go] = HOME
            self.n_returns += go
        active = (st == MOVING) | (st == HOME)

        L = self.speed * self.dt * np.exp(rng.normal(0, 0.5, n) - 0.125)
        L = np.clip(L, M["speed_min"] * self.dt, M["speed_max"] * self.dt)
        h = self.heading[:, None] + self.dang[None, :]
        ch, sh = np.cos(h), np.sin(h)
        xv = self.x[:, None] + M["view_distance_m"] * ch
        yv = self.y[:, None] + M["view_distance_m"] * sh
        xa = self.x[:, None] + L[:, None] * ch
        ya = self.y[:, None] + L[:, None] * sh
        ok = self.inside(xv, yv) & self.inside(xa, ya)
        b2 = np.broadcast_to(self.block[:, None], h.shape)
        fa = self.flat(xa, ya, b2)
        s = M["w_persistence"] * self.cos_dang[None, :] + M["w_habitat"] * self._hs_flat(self.flat(xv, yv, b2))
        gx = np.clip((xa / self.sc).astype(np.int64), 0, self.SH - 1)
        gy = np.clip((ya / self.sc).astype(np.int64), 0, self.SH - 1)
        nf = self._female_counts(gx, gy, b2)
        sgx = np.clip((self.x / self.sc).astype(np.int64), 0, self.SH - 1)
        sgy = np.clip((self.y / self.sc).astype(np.int64), 0, self.SH - 1)
        r = self.box // 2
        own = self.female[:, None] & (np.abs(gx - sgx[:, None]) <= r) & (np.abs(gy - sgy[:, None]) <= r)
        s += self.gamma[:, None] * np.maximum(nf - own, 0)
        d_nest = np.hypot(xa - self.nest[:, :1], ya - self.nest[:, 1:])
        R = self.radius[:, None]
        s -= M["w_nest"] * (np.maximum(0.0, d_nest - R) / R) ** 2
        s -= M["w_resistance"] * self.land.log_res_at_flat(fa)
        home = st == HOME
        if home.any():
            bearing = np.arctan2(self.nest[:, 1] - self.y, self.nest[:, 0] - self.x)
            s += np.where(home[:, None], M["homing_weight"] * np.cos(h - bearing[:, None]), 0.0)
        s = np.where(ok, s, -1000.0)
        smax = s.max(axis=1)
        p = np.exp(M["beta_softmax"] * (s - smax[:, None]))
        p /= p.sum(axis=1, keepdims=True)
        kk = np.minimum((p.cumsum(axis=1) < rng.random(n)[:, None]).sum(axis=1), len(self.dang) - 1)
        stuck = smax <= -1000.0
        move = active & ~stuck
        idx = np.arange(n)
        nx = np.where(move, xa[idx, kk], self.x)
        ny = np.where(move, ya[idx, kk], self.y)
        disp = np.hypot(nx - self.x, ny - self.y)
        self.dist_night += disp
        self.x, self.y = nx, ny
        self.heading = np.where(move, h[idx, kk], np.where(active & stuck, self.heading + np.pi, self.heading))
        dn = np.hypot(self.x - self.nest[:, 0], self.y - self.nest[:, 1])
        self.max_d_nest = np.maximum(self.max_d_nest, dn)
        self.n_moving += disp > 5.0          # as in the field: an interval counts as moving if > 5 m

        # arrival at the nest
        arrive = home & (dn <= np.maximum(5.0, L))
        self.x = np.where(arrive, self.nest[:, 0], self.x)
        self.y = np.where(arrive, self.nest[:, 1], self.y)
        st[arrive] = NEST
        halt = rng.geometric(min(1.0, 10.0 / M["nest_halt_mean_min"]), n)
        self.left = np.where(arrive, halt, self.left)
        # meals: the hunger counter runs down while moving
        if not last_hour:
            mv = move & (st == MOVING)
            self.hunger = np.where(mv, self.hunger - 1, self.hunger)
            eat = mv & (self.hunger <= 0)
            st[eat] = PAUSE
            self.left = np.where(eat, rng.geometric(1.0 / M["pause_mean_steps"], n), self.left)
        self.state = st
        return move, st


def place_nests(rng, cfg, land, n_per_block, night=0):
    """Nests drawn in the central square and accepted with a probability equal
    to HS; female nests at least nest_exclusion_F_m apart (MULOT A5)."""
    M = cfg["movement"]
    B, H, W = land.shape
    lo, hi = land.central
    xy, blk, sex = [], [], []
    for b in range(B):
        sx = rng.permutation(np.array(["F"] * (n_per_block // 2) + ["M"] * (n_per_block - n_per_block // 2)))
        females = np.empty((0, 2))
        i = 0
        while i < n_per_block:
            c = rng.uniform(lo, hi, (4 * n_per_block, 2))
            flat = (b * H + (c[:, 1] / land.cell_m).astype(int)) * W + (c[:, 0] / land.cell_m).astype(int)
            acc = c[rng.random(len(c)) < land.hs_at_flat(flat, night)]
            for p in acc:
                if i >= n_per_block:
                    break
                if sx[i] == "F":
                    if len(females) and np.min(np.hypot(*(females - p).T)) < M["nest_exclusion_F_m"]:
                        continue
                    females = np.vstack([females, p])
                xy.append(p), blk.append(b), sex.append(sx[i])
                i += 1
    return np.array(xy), np.array(blk), np.array(sex)
