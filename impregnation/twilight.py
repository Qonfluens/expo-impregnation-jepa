"""Civil dusk and dawn (sun 6 deg below the horizon), NOAA approximation.

As in MULOT (Qonfluens, in preparation): nights run from civil dusk
to civil dawn, computed each day for the study site. Times are rounded to
10 min so that the 10-min steps fall on the clock grid.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np


def _sun_minutes(d: date, lat, lon, zenith=96.0):
    """(dawn, dusk) of day d in minutes after 00:00 UTC (NOAA general solar position)."""
    n = d.timetuple().tm_yday
    g = 2 * np.pi / 365.0 * (n - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    phi = np.deg2rad(lat)
    ha = np.degrees(np.arccos(np.cos(np.deg2rad(zenith)) / (np.cos(phi) * np.cos(decl))
                              - np.tan(phi) * np.tan(decl)))
    return 720 - 4 * (lon + ha) - eqt, 720 - 4 * (lon - ha) - eqt


def nights(start: str, n: int, lat, lon, utc_offset_h, step_min=10):
    """For each night k (dusk of day start+k to dawn of the next day):
    (dusk_min, dawn_min) in minutes since NOON of the start day, local time,
    rounded to step_min."""
    d0 = date.fromisoformat(start)
    out = []
    for k in range(n):
        d = d0 + timedelta(days=k)
        _, dusk = _sun_minutes(d, lat, lon)
        dawn, _ = _sun_minutes(d + timedelta(days=1), lat, lon)
        dusk = dusk + 60 * utc_offset_h - 720 + 1440 * k
        dawn = dawn + 60 * utc_offset_h - 720 + 1440 * (k + 1)
        r = lambda m: int(round(m / step_min) * step_min)  # noqa: E731
        out.append((r(dusk), r(dawn)))
    return out
