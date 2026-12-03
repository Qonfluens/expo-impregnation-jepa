"""Read trajectories written by the real MULOT (GAMA) model.

MULOT_VF2.gaml / MULOT_v3_expo.gaml write, with `sauver_trajectoires <- true`,
a CSV with columns  nuit, date, id, sexe, x_l93, y_l93, hs, haie
(one row per individual and 10-min step; the first line repeats the header
between quotes). This module turns it into per-individual arrays that the
exposure/PBK part of the prototype can use instead of movement.MulotLite:

    tr = read_mulot_trajectories("MULOT/04_gama/results/v3_trajectoires_v1_dev.csv")
    tr["mulot0"]["xy"]   # (T, 2) Lambert-93 metres
    tr["mulot0"]["t_h"]  # (T,) hours since the first record

The exposure along the track is then sum_g footprint_g(x) * load_g,s(t),
with the landscape layers exported on the SAME grid (Lambert-93) by
R/export_spacemodR_layers.R.
"""
from __future__ import annotations

import csv
from datetime import datetime

import numpy as np


def read_mulot_trajectories(path):
    rows = {}
    t0 = None
    with open(path, newline="") as fh:
        lines = (ln for ln in fh if not ln.startswith("'"))   # quoted header line
        for r in csv.DictReader(lines):
            t = datetime.fromisoformat(r["date"])
            t0 = t if t0 is None else min(t0, t)
            d = rows.setdefault(r["id"], {"sex": r["sexe"], "t": [], "xy": [], "night": [],
                                          "hs": [], "hedge": []})
            d["t"].append(t)
            d["xy"].append((float(r["x_l93"]), float(r["y_l93"])))
            d["night"].append(int(r["nuit"]))
            d["hs"].append(float(r["hs"]))
            d["hedge"].append(r["haie"].strip().lower() == "true")
    out = {}
    t0_clock_h = t0.hour + t0.minute / 60.0
    for k, d in rows.items():
        out[k] = {"sex": d["sex"], "t0_clock_h": t0_clock_h,
                  "t_h": np.array([(t - t0).total_seconds() / 3600 for t in d["t"]]),
                  "xy": np.array(d["xy"]), "night": np.array(d["night"]),
                  "hs": np.array(d["hs"]), "hedge": np.array(d["hedge"])}
    return out


def replay_arrays(tracks, origin, nests=None, step_min=10):
    """Put the tracks on a common time grid, in tile coordinates.

    origin = (xmin, ymax) of the landscape block (Lambert-93): tile x = x - xmin,
    tile y = ymax - y (rows run southwards). Times are minutes since noon of the
    day of the first record. nests: optional dict id -> (x_l93, y_l93); default
    = first recorded position of each mouse (it leaves its nest at dusk).
    Returns ids, sex (N,), nest (N,2), times (K,), xy (K,N,2), present (K,N), nights.
    """
    ids = sorted(tracks, key=lambda s: (len(s), s))
    xmin, ymax = origin
    # absolute clock of the first record, to align on noon
    t0_clock_h = tracks[ids[0]].get("t0_clock_h", 21.0)
    shift_min = int(round((t0_clock_h - 12.0) * 60))             # minutes from noon to the first record
    allt = sorted({int(round(t * 60)) + shift_min for i in ids for t in tracks[i]["t_h"]})
    tindex = {t: k for k, t in enumerate(allt)}
    K, N = len(allt), len(ids)
    xy = np.zeros((K, N, 2))
    present = np.zeros((K, N), bool)
    for j, i in enumerate(ids):
        k = [tindex[int(round(t * 60)) + shift_min] for t in tracks[i]["t_h"]]
        xy[k, j, 0] = tracks[i]["xy"][:, 0] - xmin
        xy[k, j, 1] = ymax - tracks[i]["xy"][:, 1]
        present[k, j] = True
    nest = np.zeros((N, 2))
    for j, i in enumerate(ids):
        if nests and i in nests:
            nest[j] = (nests[i][0] - xmin, ymax - nests[i][1])
        else:
            nest[j] = (tracks[i]["xy"][0, 0] - xmin, ymax - tracks[i]["xy"][0, 1])
    for k in range(K):                       # absent = at the nest
        xy[k, ~present[k]] = nest[~present[k]]
    sex = np.array([tracks[i]["sex"] for i in ids])
    night_of = np.zeros(K, int)
    n = 0
    for k in range(1, K):
        if allt[k] - allt[k - 1] > step_min:
            n += 1
        night_of[k] = n
    return ids, sex, nest, np.array(allt), xy, present, night_of
