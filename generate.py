#!/usr/bin/env python3
"""EXPO-IMPREGNATION-JEPA prototype data generator.

landscape at 1 m (synthetic, spacemodR export or MULOT site) -> nests ->
nightly movement (simplified MULOT, or replay of real MULOT/GAMA tracks) ->
external exposure -> PBK (gut, central, hair) -> hair concentration with
analytical censoring (LOD).

    python3 generate.py                       # default config, 2 000 individuals
    python3 generate.py --n-per-block 50 --nights 10 --out data/small
    python3 generate.py --pbk-backend rpbk    # hair values from rPBK (slower)
    python3 generate.py --external-blocks data/site_v1_dev \\
        --mulot-trajectories $MULOT/04_gama/results/v3_trajectoires_v1_dev.csv \\
        --out data/replay_v1_dev              # real MULOT tracks on their landscape

    python3 generate.py --set pbk.iiv_sd=0.5 measurement.censor_target=0.5 \
        --metadata-only --out data/design/x     # simulation-design scenario (see tools/run_design.py)

Outputs (in --out, default data/): patches.npy [N,6,128,128] (1 m pixels),
patches_coarse.npy [N,6,64,64] (8 m pixels, 512 m: same extent as the 500 m
buffers), trajectories.npy [N,24*nights,8], metadata.csv, plus JSON/CSV sidecars.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from impregnation import __version__                                   # noqa: E402
from impregnation.backends import detect                               # noqa: E402
from impregnation.engine import Engine, crop_footprint, deposit         # noqa: E402
from impregnation.farms import Farms                                    # noqa: E402
from impregnation.features import (CHANNELS, SUB_CHANNEL, SubstanceMaps, extract_patches,  # noqa: E402
                                   analyst_deposit, mind_buffers, substance_buffers)
from impregnation.landscape import add_observed_layers, build_landscape, gaussian_field  # noqa: E402
from impregnation.movement import NEST, MulotLite, place_nests  # noqa: E402
from impregnation.mulot_io import read_mulot_trajectories, replay_arrays  # noqa: E402
from impregnation.pbk import PBK                                       # noqa: E402
from impregnation.substances import Substances                         # noqa: E402
from impregnation.twilight import nights as civil_nights               # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(HERE / "config" / "default.json"))
    p.add_argument("--out", default=str(HERE / "data"))
    p.add_argument("--seed", type=int)
    p.add_argument("--n-blocks", type=int)
    p.add_argument("--n-per-block", type=int)
    p.add_argument("--nights", type=int)
    p.add_argument("--patch-px", type=int, help="patch side in pixels (default 128)")
    p.add_argument("--pbk-backend", choices=["auto", "python", "rpbk"], default="auto",
                   help="auto: Python model + rPBK cross-check on a few individuals if rPBK "
                        "is installed; python: Python only; rpbk: hair values from rPBK")
    p.add_argument("--pbk-check", type=int, help="individuals in the rPBK cross-check")
    p.add_argument("--external-blocks", nargs="+",
                   help="block folders (R/export_spacemodR_layers.R, tools/mulot_site_to_block.py)")
    p.add_argument("--mulot-trajectories",
                   help="CSV of real MULOT tracks (GAMA, sauver_trajectoires); needs one --external-blocks "
                        "folder of the same site, in Lambert-93")
    p.add_argument("--mulot-nests", help="optional CSV id,x_l93,y_l93 of the nests of the replayed mice")
    p.add_argument("--no-r", action="store_true", help="do not look for R / rPBK / spacemodR")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                   help="override config values, dotted keys, JSON values (e.g. pbk.iiv_sd=0.5)")
    p.add_argument("--metadata-only", action="store_true",
                   help="skip the patches and trajectories (metadata.csv only: fast, small; simulation design)")
    p.add_argument("--no-coarse", action="store_true", help="do not write the coarse 512 m patch")
    return p.parse_args()


def set_config(cfg, assignments):
    """Apply KEY=VALUE overrides (dotted keys into nested dicts; JSON values, else strings)."""
    for kv in assignments:
        key, _, val = kv.partition("=")
        if not _:
            sys.exit(f"--set expects KEY=VALUE, got {kv!r}")
        node = cfg
        parts = key.split(".")
        for k in parts[:-1]:
            if k not in node or not isinstance(node[k], dict):
                sys.exit(f"--set: unknown config section {key!r}")
            node = node[k]
        if parts[-1] not in node:
            sys.exit(f"--set: unknown config key {key!r}")
        try:
            node[parts[-1]] = json.loads(val)
        except json.JSONDecodeError:
            node[parts[-1]] = val


def load_config(a):
    cfg = json.loads(Path(a.config).read_text())
    for k, v in (("seed", a.seed), ("n_blocks", a.n_blocks),
                 ("n_per_block", a.n_per_block), ("nights", a.nights)):
        if v is not None:
            cfg[k] = v
    if a.patch_px:
        cfg["patch"]["size_px"] = a.patch_px
    if a.pbk_check is not None:
        cfg["pbk_check"]["n_individuals"] = a.pbk_check
    if a.external_blocks:
        cfg["n_blocks"] = len(a.external_blocks)
    set_config(cfg, a.set)
    return cfg


# --------------------------------------------------------------------------
def run_simulated(cfg, land, subst, mov, eng, sub_idx, nights, obs_maps=None, load_fn=None, contact=None,
                  crop_tracks=False):
    """Simplified MULOT, night after night (civil dusk to civil dawn)."""
    M = cfg["movement"]
    dtm = M["step_min"]
    n = mov.n
    if contact is None:
        contact = cfg["pbk"]["contact_rate"]
    bg = subst.background[sub_idx]
    st = {"dist": np.zeros(n), "dmax": np.zeros(n), "moving": np.zeros(n),
          "steps": 0, "returns": np.zeros(n), "pause": np.zeros(n)}
    load_fn = load_fn or subst.load
    hr_from = max(0, len(nights) - 7)          # home range: convex polygon of the last 7 nights
    pos = []
    for night, (dusk, dawn) in enumerate(nights):
        K = (dawn - dusk) // dtm
        mov.start_night(K, night)
        for k in range(K):
            moved, state = mov.step(k)
            if night >= hr_from:
                pos.append(np.stack([mov.x, mov.y], 1).astype(np.float32))
            t = dusk + k * dtm
            load = load_fn((t + 720 + dtm / 2) / 1440.0)          # day 0 = start day at 00:00
            out = state == NEST                                    # at the nest: not exposed
            dep = np.where(out, 0.0, deposit(land, mov.block, mov.x, mov.y, load, sub_idx, bg))
            dep_obs = np.where(out, 0.0, analyst_deposit(land, obs_maps, mov.block, mov.x, mov.y, sub_idx))
            dep_panel = None
            if eng.panel is not None:                              # every substance at the same positions
                dep_panel = np.stack([np.where(out, 0.0, deposit(land, mov.block, mov.x, mov.y, load,
                                                                 np.full(n, s), subst.background[s]))
                                      for s in range(subst.n)], 1)
            eng.step(t, dtm, np.stack([mov.x - mov.nest[:, 0], mov.y - mov.nest[:, 1]], 1),
                     mov.hs_at(mov.x, mov.y, night), mov.hedge_at(mov.x, mov.y), moved, dep, contact, dep_obs,
                     dep_panel,
                     np.where(out[:, None], 0.0, crop_footprint(land, mov.block, mov.x, mov.y)) if crop_tracks
                     else None)
            st["pause"] += state == 1
        st["dist"] += mov.dist_night
        st["dmax"] = np.maximum(st["dmax"], mov.max_d_nest)
        st["moving"] += mov.n_moving
        st["returns"] += mov.n_returns
        st["steps"] += K
    nn = len(nights)
    pos = np.stack(pos, 1)                                       # (N, steps, 2)
    hr = np.zeros(n)
    for i in range(n):
        try:
            hr[i] = ConvexHull(pos[i]).volume / 1e4              # 2-D "volume" = area (m2) -> ha
        except Exception:                                         # degenerate (immobile) track
            hr[i] = 0.0
    return {"mean_dist_night_m": st["dist"] / nn, "max_dist_nest_m": st["dmax"],
            "home_range_ha": hr, "mean_step_10min_m": st["dist"] / st["steps"],
            "share_steps_moving": st["moving"] / st["steps"],
            "share_steps_pause": st["pause"] / st["steps"],
            "returns_per_night": st["returns"] / nn}


def run_replay(cfg, land, subst, eng, sub_idx, times, xy, present, night_of, nest, obs_maps=None, load_fn=None,
               crop_tracks=False):
    """Replay of real MULOT tracks: each record = a 10-min step at its position."""
    dtm = cfg["movement"]["step_min"]
    n = xy.shape[1]
    block = np.zeros(n, int)
    contact = cfg["pbk"]["contact_rate"]
    bg = subst.background[sub_idx]
    load_fn = load_fn or subst.load
    code = land.code.reshape(-1)
    B, H, W = land.shape
    dist = np.zeros(n)
    dmax = np.zeros(n)
    moving = np.zeros(n)
    prev = nest.copy()
    for k, t in enumerate(times):
        x, y = xy[k, :, 0], xy[k, :, 1]
        if k == 0 or night_of[k] != night_of[k - 1]:
            prev = nest.copy()
        step = np.hypot(x - prev[:, 0], y - prev[:, 1])
        mv = present[k] & (step > 0)
        load = load_fn((t + 720 + dtm / 2) / 1440.0)
        dep = np.where(present[k], deposit(land, block, x, y, load, sub_idx, bg), 0.0)
        dep_obs = np.where(present[k], analyst_deposit(land, obs_maps, block, x, y, sub_idx), 0.0)
        ix = np.clip((x / land.cell_m).astype(int), 0, W - 1)
        iy = np.clip((y / land.cell_m).astype(int), 0, H - 1)
        flat = iy * W + ix
        night = int(night_of[k])
        eng.step(int(t), dtm, np.stack([x - nest[:, 0], y - nest[:, 1]], 1),
                 land.hs_at_flat(flat, night), code[flat] == land.c_hedge, mv, dep, contact, dep_obs, None,
                 np.where(present[k][:, None], crop_footprint(land, block, x, y), 0.0) if crop_tracks else None)
        dist += np.where(present[k], step, 0)
        dmax = np.maximum(dmax, np.where(present[k], np.hypot(x - nest[:, 0], y - nest[:, 1]), 0))
        moving += mv
        prev = np.stack([x, y], 1)
    nn = int(night_of.max()) + 1
    return {"mean_dist_night_m": dist / nn, "max_dist_nest_m": dmax,
            "share_steps_moving": moving / np.maximum(present.sum(0), 1),
            "share_steps_pause": np.full(n, np.nan), "returns_per_night": np.full(n, np.nan),
            "home_range_ha": np.full(n, np.nan), "mean_step_10min_m": dist / np.maximum(present.sum(0), 1)}


def run_rpbk(pbk, ids, profiles, t_end_h, workdir):
    """Hair concentration at t_end with rPBK for the individuals `ids`."""
    workdir = Path(workdir)
    with open(workdir / "rates.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "ka", "ke", "khair", "kdil"])
        for i in ids:
            w.writerow([i] + [repr(float(v[i])) for v in (pbk.ka, pbk.ke, pbk.khair, pbk.kdil)])
    with open(workdir / "profiles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "time", "value"])
        for i in ids:
            for t, v in profiles[i]:
                w.writerow([i, repr(float(t)), repr(float(v))])
    (workdir / "t_end.txt").write_text(f"{t_end_h}\n")
    out = workdir / "hair_rpbk.csv"
    res = subprocess.run(["Rscript", "--vanilla", str(HERE / "R" / "pbk_rpbk.R"), str(workdir), str(out)],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("rPBK run failed:\n" + res.stderr[-2000:])
    with open(out) as fh:
        return {int(r["id"]): float(r["hair"]) for r in csv.DictReader(fh)}


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.9g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


# --------------------------------------------------------------------------
def main():
    a = parse_args()
    cfg = load_config(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    timing = {}

    def tick(name, t=[t_start]):
        now = time.perf_counter()
        timing[name] = round(now - t[0], 2)
        t[0] = now

    # R detection (several seconds) runs in a thread while the landscape is built
    pool = ThreadPoolExecutor(max_workers=1)
    fut_back = pool.submit(detect, not a.no_r)
    if a.pbk_backend == "rpbk" and not fut_back.result()["rPBK"]["usable"]:
        sys.exit("--pbk-backend rpbk: rPBK is not installed in R")
    replay = a.mulot_trajectories is not None
    if replay and (not a.external_blocks or len(a.external_blocks) != 1):
        sys.exit("--mulot-trajectories needs exactly one --external-blocks folder of the same site")

    ss = np.random.SeedSequence(cfg["seed"])
    r_land, r_sub, r_nest, r_mov, r_pbk, r_meas, r_chk = (np.random.default_rng(s) for s in ss.spawn(7))

    tracks = None
    if replay:
        tracks = read_mulot_trajectories(a.mulot_trajectories)
        nights_n = max(int(d["night"].max()) for d in tracks.values()) - \
            min(int(d["night"].min()) for d in tracks.values()) + 1
        cfg["nights"] = nights_n
    land = build_landscape(r_land, cfg, a.external_blocks)
    subst = Substances(r_sub, cfg, n_crops=land.G)
    add_observed_layers(r_land, land, subst.treatment_intensity(), cfg)
    farms = None
    if cfg.get("farms", {}).get("enabled"):
        farms = Farms(np.random.default_rng([cfg["seed"], 9]), cfg, land, subst)   # own stream
    tick("landscape")

    P = cfg["patch"]
    if replay:
        nests_in = None
        if a.mulot_nests:
            with open(a.mulot_nests) as fh:
                nests_in = {r["id"]: (float(r["x_l93"]), float(r["y_l93"])) for r in csv.DictReader(fh)}
        origin = land.origin[0]
        if origin[0] is None:
            sys.exit("the external block has no xmin/ymax: cannot place Lambert-93 tracks")
        ids, sex, nest_xy, times, xy, present, night_of = replay_arrays(tracks, origin, nests_in,
                                                                        cfg["movement"]["step_min"])
        block = np.zeros(len(ids), int)
        names = ids
    else:
        nest_xy, block, sex = place_nests(r_nest, cfg, land, cfg["n_per_block"])
        names = None
    n = len(block)
    sub_idx = r_nest.integers(0, subst.n, n)
    mid = cfg["nights"] // 2
    sub_maps = None
    if P.get("substance_channel"):
        # mean load of each (crop, substance) over the exposure window, as the analyst knows it
        SM = P.get("substance_map", {})
        r_an = np.random.default_rng([cfg["seed"], 8])           # own stream: the truth is unchanged
        source = SM.get("source", "calendar")
        index = "crop"
        if source == "calendar":                                # crop x substance calendar (degraded)
            load_mean = subst.analyst_mean_load(r_an, cfg, SM)
        elif farms is None:
            sys.exit(f"patch.substance_map.source={source!r} needs farms.enabled=true")
        elif source == "parcel_truth":                          # the true farm practice, per parcel
            load_mean, index = farms.true_mean_load(cfg["nights"]), "parcel"
        elif source == "sales":                                 # downscaled sales records (ensemble mean)
            load_mean, index = farms.downscale(r_an, cfg, SM)[0], "parcel"
        else:
            sys.exit(f"unknown patch.substance_map.source {source!r}")
        missing = None
        if SM.get("missing_share", 0.0) > 0:
            sc = SM.get("missing_scale_m", 150.0) / land.cell_m
            missing = np.empty(land.shape, bool)
            for b in range(land.shape[0]):
                z = gaussian_field(r_an, land.shape[1:], sc)
                missing[b] = z > np.quantile(z, 1.0 - SM["missing_share"])
        sub_maps = SubstanceMaps(land, load_mean, subst.background, cfg["landscape"]["ppp_obs_noise_sd"], cfg["seed"],
                                 missing, index)
    crop_ch = bool(P.get("crop_channels"))
    channels = CHANNELS + ([SUB_CHANNEL] if sub_maps is not None else []) + \
        ([f"crop_{c}" for c in cfg["landscape"]["crops"]] if crop_ch else [])
    patches = coarse = None
    if not a.metadata_only:
        patches = extract_patches(land, nest_xy, block, P["size_px"], P["res_m"], mid, P.get("dtype", "float32"),
                                  sub_maps, sub_idx, crop_ch)
        C = P.get("coarse")
        if C and not a.no_coarse:
            coarse = extract_patches(land, nest_xy, block, C["size_px"], C["res_m"], mid, P.get("dtype", "float32"),
                                     sub_maps, sub_idx, crop_ch)
    buffers = mind_buffers(land, nest_xy, block, P["buffers_m"], P.get("buffer_res_m", {}),
                           cfg["landscape"]["crops"] if crop_ch else None)
    if sub_maps is not None:
        buffers.update(substance_buffers(land, nest_xy, block, sub_idx, P["buffers_m"],
                                         P.get("buffer_res_m", {}), sub_maps))
    tick("nests_patches_buffers")

    pbk = PBK(r_pbk, cfg, subst.logKow[sub_idx])
    # species (config species_preset): per-individual factors on movement, intake and TK
    sp_list = cfg["species_sets"][cfg["species_preset"]]
    if len(sp_list) > 1:
        sp_idx = np.random.default_rng([cfg["seed"], 12]).choice(
            len(sp_list), n, p=np.array([sp["share"] for sp in sp_list]) / sum(sp["share"] for sp in sp_list))
    else:
        sp_idx = np.zeros(n, int)
    sp_name = np.array([sp["name"] for sp in sp_list])[sp_idx]
    sp_f = {k: np.array([sp.get(k, 1.0) for sp in sp_list])[sp_idx]
            for k in ("distance_factor", "home_range_factor", "contact_factor", "ke_factor", "khair_factor")}
    if replay and len(sp_list) > 1:
        sys.exit("several species are not implemented for replayed tracks")
    if len(sp_list) > 1:
        pbk.set_rates(pbk.ke * sp_f["ke_factor"], pbk.khair * sp_f["khair_factor"])
    n_chk = min(cfg["pbk_check"]["n_individuals"], n) if a.pbk_backend == "auto" else 0
    # the profiles of the cross-check individuals are recorded in any case (cheap)
    rec = list(range(n)) if a.pbk_backend == "rpbk" else \
        sorted(r_chk.choice(n, n_chk, replace=False).tolist()) if (n_chk and not a.no_r) else []
    panel = None
    Mm = cfg["measurement"]
    if Mm.get("panel"):
        if replay:
            sys.exit("measurement.panel is not implemented for replayed tracks")
        # hair of EVERY substance per individual; the primary substance uses the panel's rates
        panel = PBK.panel(np.random.default_rng([cfg["seed"], 10]), cfg, subst.logKow, n)
        rep_f = lambda v: np.repeat(v, subst.n)                                  # noqa: E731
        panel.set_rates(panel.ke * rep_f(sp_f["ke_factor"]), panel.khair * rep_f(sp_f["khair_factor"]))
        j = np.arange(n) * subst.n + sub_idx
        pbk.set_rates(panel.ke[j], panel.khair[j])
    crop_tracks = bool(cfg.get("tracks", {}).get("crop_channels"))
    eng = Engine(n, 24 * cfg["nights"], pbk, cfg["pbk"]["conc_scale"], rec, panel,
                 [f"crop_fp_{c}" for c in cfg["landscape"]["crops"]] if crop_tracks else ())
    obs_maps = sub_maps.stack(subst.n) if sub_maps is not None else None    # analyst world, along tracks
    if replay:
        stats = run_replay(cfg, land, subst, eng, sub_idx, times, xy, present, night_of, nest_xy, obs_maps,
                           farms.load if farms else None, crop_tracks)
        start_date = None
    else:
        S = cfg["site"]
        nights = civil_nights(cfg["start_date"], cfg["nights"], S["lat"], S["lon"], S["utc_offset_h"],
                              cfg["movement"]["step_min"])
        mov = MulotLite(r_mov, cfg, land, block, nest_xy, sex, sp_f["distance_factor"], sp_f["home_range_factor"])
        stats = run_simulated(cfg, land, subst, mov, eng, sub_idx, nights, obs_maps, farms.load if farms else None,
                              cfg["pbk"]["contact_rate"] * sp_f["contact_factor"], crop_tracks)
        start_date = cfg["start_date"]
    t_end = 24 * 60 * cfg["nights"]
    B, H, W = land.shape
    fl = (block * H + (nest_xy[:, 1] / land.cell_m).astype(int).clip(0, H - 1)) * W + \
        (nest_xy[:, 0] / land.cell_m).astype(int).clip(0, W - 1)
    hs_nest = land.hs_at_flat(fl, mid)
    hedge_nest = land.code.reshape(-1)[fl] == land.c_hedge
    traj = eng.finish(t_end, hs_nest, hedge_nest)
    del obs_maps
    tick("movement_exposure_pbk")

    back = fut_back.result()
    pool.shutdown()
    use_r = back["rPBK"]["usable"] and a.pbk_backend in ("auto", "rpbk")
    scale = cfg["pbk"]["conc_scale"]
    hair = pbk.C[:, 2] * scale
    check = {"done": False}
    if use_r and rec:
        with tempfile.TemporaryDirectory() as td:
            hr = run_rpbk(pbk, rec, eng.profiles, t_end / 60.0, td)
        h_r = np.array([hr[i] * scale for i in rec])
        rel = np.abs(h_r - hair[rec]) / np.maximum(np.abs(h_r), 1e-30)
        check = {"done": True, "n": len(rec), "max_rel_diff": float(rel.max()),
                 "ids": rec, "rPBK_version": back["rPBK"]["r_version"]}
        if a.pbk_backend == "rpbk":
            hair = h_r
        tick("rpbk")

    log_true = np.log(hair)
    log_meas = log_true + r_meas.normal(0, Mm["analytic_sd_log"], n)
    lod = np.empty(n)
    for s in range(subst.n):
        m = sub_idx == s
        if m.any():
            lod[m] = np.exp(np.quantile(log_meas[m], Mm["censor_target"]))
    lod *= np.exp(r_meas.normal(0, Mm["lod_iiv_sd_log"], n))
    cens = log_meas < np.log(lod)
    log_obs = np.where(cens, np.log(lod), log_meas)
    panel_rows = None
    if panel is not None:
        # panel measurement: own noise, one LOD per substance (censor_target quantile) x sample variability
        r_pm = np.random.default_rng([cfg["seed"], 11])
        S_ = subst.n
        pt = np.log(panel.C[:, 2] * scale).reshape(n, S_)
        pm = pt + r_pm.normal(0, Mm["analytic_sd_log"], (n, S_))
        plod = np.exp(np.quantile(pm, Mm["censor_target"], axis=0))[None, :] * \
            np.exp(r_pm.normal(0, Mm["lod_iiv_sd_log"], (n, S_)))
        pc = pm < np.log(plod)
        po = np.where(pc, np.log(plod), pm)
        # the primary substance of metadata.csv is the panel value
        ii = np.arange(n)
        log_true, log_obs, cens, lod = pt[ii, sub_idx], po[ii, sub_idx], pc[ii, sub_idx], plod[ii, sub_idx]
        pext = eng.ext_panel / cfg["nights"]
        panel_rows = [dict(id=i, block=int(block[i]), species=sp_name[i], substance=subst.names[s_],
                           log_conc_true=pt[i, s_],
                           log_conc_obs=po[i, s_], is_censored=int(pc[i, s_]), lod=plod[i, s_],
                           ext_exposure_mean=pext[i, s_], ke_per_h=panel.ke[i * S_ + s_],
                           khair_per_h=panel.khair[i * S_ + s_])
                      for i in range(n) for s_ in range(S_)]

    # ---------------------------------------------------------------- write
    if patches is not None:
        np.save(out / "patches.npy", patches)
        np.save(out / "trajectories.npy", traj)
    if coarse is not None:
        np.save(out / "patches_coarse.npy", coarse)
    rows = []
    for i in range(n):
        s = sub_idx[i]
        row = dict(id=i, mulot_id=names[i] if names else "", block=int(block[i]),
                   species=sp_name[i], sex=sex[i],
                   nest_x_m=nest_xy[i, 0], nest_y_m=nest_xy[i, 1], hs_nest=float(hs_nest[i]),
                   substance=subst.names[s], logKow=subst.logKow[s], logKoa=subst.logKoa[s],
                   DT50_days=subst.dt50[s])
        for k, v in buffers.items():
            row[k] = float(v[i])
        row.update(mean_dist_night_m=stats["mean_dist_night_m"][i],
                   max_dist_nest_m=stats["max_dist_nest_m"][i],
                   home_range_ha=stats["home_range_ha"][i],
                   mean_step_10min_m=stats["mean_step_10min_m"][i],
                   share_steps_moving=stats["share_steps_moving"][i],
                   share_steps_pause=stats["share_steps_pause"][i],
                   returns_per_night=stats["returns_per_night"][i],
                   ext_exposure_mean=eng.ext_tot[i] / cfg["nights"],
                   ke_per_h=pbk.ke[i], khair_per_h=pbk.khair[i],
                   log_conc_true=log_true[i], log_conc_obs=log_obs[i],
                   is_censored=int(cens[i]), lod=lod[i])
        rows.append(row)
    write_csv(out / "metadata.csv", rows)
    if panel_rows:
        write_csv(out / "hair_panel.csv", panel_rows)
    write_csv(out / "substances.csv", subst.table())
    write_csv(out / "blocks.csv", land.blocks)
    for arr, name, res in ((patches, "patch_channels.json", P["res_m"]),
                           (coarse, "patch_coarse_channels.json", (P.get("coarse") or {}).get("res_m"))):
        if arr is None:
            continue
        s1 = np.zeros(arr.shape[1])
        s2 = np.zeros(arr.shape[1])
        for c0 in range(0, n, 200):                 # chunked: no float32 copy of the whole tensor
            pc = arr[c0:c0 + 200].astype(np.float64)
            s1 += pc.sum(axis=(0, 2, 3))
            s2 += (pc ** 2).sum(axis=(0, 2, 3))
        npx = n * arr.shape[2] * arr.shape[3]
        mu = s1 / npx
        sd = np.sqrt(np.maximum(s2 / npx - mu ** 2, 0))
        (out / name).write_text(json.dumps(
            {"shape": list(arr.shape), "dtype": str(arr.dtype), "channels": channels,
             "pixel_m": res, "extent_m": arr.shape[2] * res,
             "mean": mu.round(6).tolist(), "std": sd.round(6).tolist(),
             "note": "physical units; standardise with mean/std (computed on all individuals: "
                     "recompute on the training blocks only for a clean CV); zero outside the tile"}, indent=2))
    (out / "trajectories_channels.json").write_text(json.dumps(
        {"shape": list(traj.shape), "channels": eng.channels, "time_step_h": 1,
         "t0": "noon of the start day (local time); bins = clock hours; night bins average the 10-min "
               "steps between civil dusk and dawn, other bins = day at the nest",
         "start_date": start_date,
         "c_units": "concentration x conc_scale (arbitrary units, ng/g-equivalent)",
         "log": "log_conc_* in metadata.csv are natural logs of c_hair at the end (t = 24 x nights h)"},
        indent=2))
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))
    tick("write")
    summary = {"version": __version__, "mode": "replay" if replay else "simulated",
               "n_individuals": n, "n_blocks": len(land.blocks),
               "nights": cfg["nights"], "censored_share": round(float(cens.mean()), 3),
               "pbk_backend": "rpbk" if a.pbk_backend == "rpbk" else "python",
               "rpbk_check": check, "backends": back, "timing_s": timing,
               "total_s": round(time.perf_counter() - t_start, 2),
               "external_blocks": a.external_blocks, "mulot_trajectories": a.mulot_trajectories,
               "farms": farms.summary() if farms else None}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"{n} individuals, {len(land.blocks)} blocks, {cfg['nights']} nights "
          f"({'replay of MULOT tracks' if replay else 'simplified MULOT'}) -> {out}")
    print(f"  patches {None if patches is None else patches.shape}, coarse "
          f"{None if coarse is None else coarse.shape}, trajectories {traj.shape}, censored {cens.mean():.1%}")
    print(f"  backends: rPBK={back['rPBK']['r_version']} spacemodR={back['spacemodR']['r_version']} "
          f"MULOT={'found' if back['MULOT']['source_dir'] else 'absent'}")
    if check["done"]:
        print(f"  rPBK cross-check on {check['n']} individuals: max relative difference "
              f"{check['max_rel_diff']:.2e}")
    print("  timing (s): " + ", ".join(f"{k} {v}" for k, v in timing.items())
          + f" | total {summary['total_s']}")


if __name__ == "__main__":
    main()
