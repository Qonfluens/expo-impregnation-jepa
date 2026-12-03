#!/usr/bin/env python3
"""Convert a MULOT GAMA site (04_gama/includes/<site>) into a prototype block.

    python3 tools/mulot_site_to_block.py $MULOT/04_gama/includes/v1_dev data/site_v1_dev

Reads, at the site resolution (5 m, Lambert-93, north up):
- suitability.csv     EUNIS classes 1-9 from spacemodR (HS = class / 9, as in MULOT)
- resistance.csv      resistance (>= 1)
- haie_frac.csv       hedge fraction per cell (hedge if >= 0.1, MULOT seuil_haie)
- expo/m2_<category>_<CROP>.csv  treatment maps per crop: a cell belongs to
  the crop whose maps are > 0 there
- meta.csv            xmin, ymax, res, ncol, nrow
and writes the block format of R/export_spacemodR_layers.R (meta.json +
float32 layers). The prototype repeats the 5 m cells to 1 m when it loads it.

Crops of MULOT -> crops of the prototype config: BLE, CEREALES, ORGE -> ble;
MAIS -> mais; COLZA -> colza; TOUR -> tournesol. Other crops (fodder, peas,
soya, linseed, ...) have no treatment footprint in the prototype (landclass
crop, crop -1). No organic layer in MULOT inputs: organic = 0.
"""
import json
import sys
from pathlib import Path

import numpy as np

CROP_MAP = {"BLE": 0, "CEREALES": 0, "ORGE": 0, "MAIS": 1, "COLZA": 2, "TOUR": 3}


def main(site, out):
    site, out = Path(site), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(zip(*[ln.strip().replace('"', "").split(",")
                      for ln in (site / "meta.csv").read_text().splitlines()[:2]]))
    rd = lambda f: np.loadtxt(site / f, delimiter=",")  # noqa: E731
    hs = rd("suitability.csv") / 9.0
    res = np.maximum(rd("resistance.csv"), 1.0)
    hedge = rd("haie_frac.csv") >= 0.1
    H, W = hs.shape
    # crop of each cell: the MULOT crop with the largest treatment value there
    names = sorted({p.name.split("_", 2)[2][:-4] for p in (site / "expo").glob("m2_*_*.csv")})
    stack = np.stack([sum(rd(f"expo/{p.name}") for p in (site / "expo").glob(f"m2_*_{c}.csv")) for c in names])
    is_crop = stack.max(axis=0) > 0
    which = np.array(names)[stack.argmax(axis=0)]
    crop = np.vectorize(lambda c: CROP_MAP.get(c, -1))(which).astype(np.float32)
    crop[~is_crop] = -1
    landclass = np.where(is_crop, 0, np.where(hs >= 8.5 / 9, 2, 1)).astype(np.float32)
    road = (res >= 10) & ~is_crop                       # strongly resistant non-crop cells
    layers = {"landclass": landclass, "crop": crop, "organic": np.zeros_like(hs),
              "hedge": hedge.astype(np.float32), "hedge_axis": hedge.astype(np.float32),
              "road": road.astype(np.float32), "hs": hs, "resistance": res}
    for k, a in layers.items():
        a.astype("<f4").tofile(out / f"{k}.f32")
    m = {"nrow": H, "ncol": W, "cell_m": float(meta["res"]), "crs": "EPSG:2154",
         "xmin": float(meta["xmin"]), "ymax": float(meta["ymax"]),
         "layers": {k: f"{k}.f32" for k in layers},
         "info": {"source": f"MULOT site {site.name}",
                  "crops_found": ", ".join(names),
                  "crop_share": {c: round(float(((which == c) & is_crop).mean()), 4) for c in names}}}
    (out / "meta.json").write_text(json.dumps(m, indent=1))
    print(f"{site.name}: {H}x{W} cells of {meta['res']} m -> {out} "
          f"(crop {is_crop.mean():.0%}, hedge {hedge.mean():.1%}, road {road.mean():.1%})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
