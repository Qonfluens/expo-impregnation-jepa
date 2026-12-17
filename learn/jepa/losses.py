"""Losses, collapse diagnostics and evaluation metrics."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.stats import norm, spearmanr


def vicreg_var(z, gamma=1.0, eps=1e-4):
    """Hinge on the standard deviation of each dimension (VICReg variance term)."""
    std = torch.sqrt(z.var(dim=0) + eps)
    return torch.relu(gamma - std).mean()


def vicreg_cov(z):
    """Sum of squared off-diagonal covariances / d (VICReg covariance term)."""
    n, d = z.shape
    zc = z - z.mean(0)
    cov = zc.T @ zc / max(n - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).sum() / d


def effective_rank(z):
    """exp(entropy) of the normalised singular values (Roy & Vetterli 2007):
    d for isotropic embeddings, 1 for a collapse onto a line."""
    z = np.asarray(z, dtype=np.float64)
    s = np.linalg.svd(z - z.mean(0), compute_uv=False)
    p = s / max(s.sum(), 1e-12)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def collapse_diag(z):
    z = np.asarray(z, dtype=np.float64)
    return {"min_var": float(z.var(0).min()), "eff_rank": effective_rank(z)}


def tobit_nll(pred, y, cens, log_lod, log_sigma):
    """Gaussian log-likelihood with left censoring at log(lod):
    observed: log N(y | pred, sigma); censored: log Phi((log_lod - pred) / sigma)."""
    sigma = torch.exp(log_sigma)
    z_obs = (y - pred) / sigma
    ll_obs = -0.5 * z_obs ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)
    z_c = (log_lod - pred) / sigma
    ll_c = torch.special.log_ndtr(z_c)
    return -torch.where(cens, ll_c, ll_obs).mean()


def point_metrics(pred, y_true):
    return {"rmse_true": float(np.sqrt(np.mean((pred - y_true) ** 2))),
            "spearman_true": float(spearmanr(pred, y_true).statistic)}


def censored_metrics(mu, sigma, y_obs, cens, log_lod, y_true, level=0.90):
    """Coverage of the central predictive interval and log predictive density,
    for a Gaussian predictive N(mu, sigma) and left censoring.
    - observed sample: covered if q_lo <= y <= q_hi; density log N(y | mu, sigma)
    - censored sample: the value is only known to be < log(lod): covered if the
      interval reaches below log(lod) (q_lo <= log_lod); density log Phi((log_lod - mu)/sigma)."""
    a = (1 - level) / 2
    lo, hi = mu + sigma * norm.ppf(a), mu + sigma * norm.ppf(1 - a)
    cov_obs = np.where(cens, lo <= log_lod, (lo <= y_obs) & (y_obs <= hi))
    lpd = np.where(cens, norm.logcdf((log_lod - mu) / sigma), norm.logpdf(y_obs, mu, sigma))
    return {"coverage90_obs": float(cov_obs.mean()),
            "coverage90_true": float(((lo <= y_true) & (y_true <= hi)).mean()),
            "lpd_mean": float(lpd.mean())}


# ---------------------------------------------------------------- SADL diagnostics
# Normalised capacity measures of Sun et al., "SADL: On the Demand-Supply Geometry
# of Representation Collapse" (arXiv:2611.21596v1). Diagnostics only here: the
# supply penalty itself is not part of the training objective.
#
# excitation(U)      how much of the variation U could carry is actually used,
#                    normalised coding rate in [0, 1] (1 = isotropic on its full
#                    rank, -> 0 at collapse). Invariant to rotation and rescaling.
# transmission(H, Z) how much of the variation of H reaches Z, mean normalised
#                    canonical correlation in [0, 1]. Second order only: it sees
#                    linear association, not a nonlinear one.
#
# Both accept numpy arrays or torch tensors and keep the autograd graph of a
# tensor input, so the same code can later feed a penalty.

def _as_mat(U):
    t = torch.as_tensor(U)
    return t.double() if t.dtype != torch.float64 else t


def excitation(U, gamma=9.0, eps=1e-6):
    """Normalised coding rate log det(I + gamma Sigma / e) / (m log(1 + gamma d / m)),
    with e the mean energy per coordinate and m = min(d, N - 1) the maximal rank of
    the empirical covariance. SADL eq. 3."""
    U = _as_mat(U)
    n, d = U.shape
    m = min(d, n - 1)
    if m < 1:
        return float("nan")
    Uc = U - U.mean(0, keepdim=True)
    sigma = Uc.T @ Uc / n
    e = torch.clamp((U * U).sum() / (n * d), min=eps)
    mat = torch.eye(d, dtype=U.dtype) + gamma * sigma / e
    logdet = torch.linalg.slogdet(mat)[1]
    return logdet / (m * math.log(1.0 + gamma * d / m))


def _inv_sqrt(A):
    w, V = torch.linalg.eigh(A)
    return V @ torch.diag(w.clamp_min(1e-12).rsqrt()) @ V.T


def transmission(H, Z, gamma=9.0, rho=1e-3, eps=1e-6):
    """Mean normalised canonical correlation between H and Z: log(1 + gamma s_i^2)
    / log(1 + gamma) averaged over the m = min(d_H, d_Z, N - 1) singular values of
    the ridge-whitened cross-covariance. SADL eqs. 4-5."""
    H, Z = _as_mat(H), _as_mat(Z)
    n, dh = H.shape
    dz = Z.shape[1]
    m = min(dh, dz, n - 1)
    if m < 1:
        return float("nan")
    Hc, Zc = H - H.mean(0, keepdim=True), Z - Z.mean(0, keepdim=True)
    s_h, s_z = Hc.T @ Hc / n, Zc.T @ Zc / n
    s_hz = Hc.T @ Zc / n
    t_h = torch.clamp(torch.diagonal(s_h).sum() / dh, min=eps)
    t_z = torch.clamp(torch.diagonal(s_z).sum() / dz, min=eps)
    a_h = s_h + rho * t_h * torch.eye(dh, dtype=H.dtype)
    a_z = s_z + rho * t_z * torch.eye(dz, dtype=Z.dtype)
    sv = torch.linalg.svdvals(_inv_sqrt(a_h) @ s_hz @ _inv_sqrt(a_z))[:m]
    return torch.log1p(gamma * sv ** 2).sum() / (m * math.log(1.0 + gamma))


def supply_diag(stages):
    """Diagnostic over a chain of representations [(name, array), ...] ordered from
    the deepest feature to the endpoint: effective rank and excitation of each
    stage, transmission between consecutive stages. All scalars are floats."""
    out = {}
    for name, U in stages:
        U = np.asarray(U, dtype=np.float64)
        out[f"exc_{name}"] = float(excitation(U))
        out[f"eff_rank_{name}"] = effective_rank(U)
        out[f"dim_{name}"] = int(U.shape[1])
    for (na, A), (nb, B) in zip(stages[:-1], stages[1:]):
        out[f"tr_{na}_{nb}"] = float(transmission(np.asarray(A, dtype=np.float64),
                                                  np.asarray(B, dtype=np.float64)))
    return out
