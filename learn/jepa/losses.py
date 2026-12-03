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
