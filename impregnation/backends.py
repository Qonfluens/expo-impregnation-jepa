"""Detect the real Qonfluens tools (rPBK, spacemodR, MULOT) on this machine.

Search order for each tool: an environment variable, then the sibling
folders of this repository or of its parent (rPBK, SPACEMOD/spacemodR or
spacemodR, MULOT), then
(R packages) the R library through Rscript. Nothing is required: when a
tool is missing the prototype uses its own fallback.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

# the sister tools are looked for next to this repository, then one level up
PROTO_DIR = Path(__file__).resolve().parents[1]
SEARCH_DIRS = [PROTO_DIR.parent, PROTO_DIR.parents[1]]


def _near(*parts: str) -> list[Path]:
    return [d.joinpath(*parts) for d in SEARCH_DIRS]


def _r_versions(pkgs, rscript: str | None) -> dict:
    """Installed versions of R packages (None when absent), in one R call."""
    if rscript is None:
        return {p: None for p in pkgs}
    expr = ("for (p in c(%s)) cat(p, if (requireNamespace(p, quietly = TRUE)) "
            "as.character(packageVersion(p)) else '-', '\\n')" % ", ".join(f'"{p}"' for p in pkgs))
    try:
        out = subprocess.run([rscript, "--vanilla", "-e", expr],
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return {p: None for p in pkgs}
    got = dict(ln.split()[:2] for ln in out.stdout.splitlines() if len(ln.split()) >= 2)
    return {p: (None if got.get(p, "-") == "-" else got[p]) for p in pkgs}


def _first_dir(env: str, candidates: list[Path]) -> str | None:
    if os.environ.get(env):
        p = Path(os.environ[env]).expanduser()
        return str(p) if p.is_dir() else None
    for p in candidates:
        if p.is_dir():
            return str(p)
    return None


def detect(check_r: bool = True) -> dict:
    rscript = shutil.which("Rscript") if check_r else None
    rv = _r_versions(["rPBK", "spacemodR"], rscript)
    info = {
        "rscript": rscript,
        "rPBK": {
            "source_dir": _first_dir("RPBK_PATH", _near("rPBK")),
            "r_version": rv["rPBK"],
        },
        "spacemodR": {
            "source_dir": _first_dir("SPACEMODR_PATH",
                                     _near("SPACEMOD", "spacemodR") + _near("spacemodR")),
            "r_version": rv["spacemodR"],
        },
        "MULOT": {
            "source_dir": _first_dir("MULOT_PATH", _near("MULOT")),
        },
    }
    info["rPBK"]["usable"] = info["rPBK"]["r_version"] is not None
    info["spacemodR"]["usable"] = info["spacemodR"]["r_version"] is not None
    mulot = info["MULOT"]["source_dir"]
    info["MULOT"]["gaml"] = (str(Path(mulot) / "04_gama/models/MULOT_VF2.gaml")
                             if mulot and (Path(mulot) / "04_gama/models/MULOT_VF2.gaml").exists()
                             else None)
    return info
