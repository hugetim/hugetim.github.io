"""Epoch's censored beta likelihood (eci-public 9c990f0, Dec 21, 2026) with benchmark curves held fixed, for post 1A's
Epoch view (scripts/eci_weights_beta.py, scripts/eci_full_weights.py, viz/build_models.py).

    score y ~ Beta(mu k, (1 - mu) k), mu = sigmoid(a (C - D)), k = 1 / (4 sigma^2) - 1;
    y < lower counts as log P(Y < lower), y > upper as log P(Y > upper), anything else as the density.
bound: 0 = censored below, 1 = censored above, -1 = not censored. A score exactly on a bound is not censored.
"""
import json
import os
import numpy as np
from scipy.special import digamma, expit, gammaln, logit
from scipy.stats import beta as Beta

MU_EPS = 1e-6  # Epoch's clip on mu
H = 1e-4       # step in C (ECI points) for slopes of the tail probability


def bounds_of(fit_dir):
    """(lower, upper) if the fit censors as Epoch's model does since Dec 21, 2026, else None (the clipped beta)."""
    p = os.path.join(fit_dir, "diagnostics.json")
    b = json.load(open(p)).get("censor_bounds") if os.path.exists(p) else None
    return tuple(b) if b else None


def bound_of(y, bd):
    return np.where(y < bd[0], 0, np.where(y > bd[1], 1, -1))


def log_lower(x, a, b, n_terms=120):
    """log P(Y <= x), Y ~ Beta(a, b), by a series of positive terms (DLMF 8.17.8), so it never underflows. Checked
    against scipy for k up to 1,000 at x = 0.05: 2e-12."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    term = np.ones_like(a); tot = np.ones_like(a)
    for n in range(1, n_terms + 1):
        term = term * (a + b + n - 1) / (a + n) * x
        tot = tot + term
    return a * np.log(x) + b * np.log1p(-x) - np.log(a) - (gammaln(a) + gammaln(b) - gammaln(a + b)) + np.log(tot)


def shapes(C, D, a, k):
    mu = np.clip(expit(a * (C - D)), MU_EPS, 1 - MU_EPS)
    return mu * k, (1 - mu) * k


def loglik(y, bound, C, D, a, k, bd):
    """log p(y | C); arrays broadcast (draws x scores works)."""
    A, B = shapes(C, D, a, k)
    dens = (A - 1) * np.log(np.clip(y, 1e-12, 1)) + (B - 1) * np.log1p(-np.clip(y, 0, 1 - 1e-12)) \
        - (gammaln(A) + gammaln(B) - gammaln(A + B))
    return np.where(bound == 0, log_lower(bd[0], A, B), np.where(bound == 1, log_lower(1 - bd[1], B, A), dens))


def score_density(ly, C, D, a, k):
    """d log density / dC at a score with logit ly."""
    mu = np.clip(expit(a * (C - D)), MU_EPS, 1 - MU_EPS)
    return a * mu * (1 - mu) * k * (ly - digamma(mu * k) + digamma((1 - mu) * k))


def score(y, bound, C, D, a, k, bd):
    """d log p(y | C) / dC, censored scores by central differences."""
    tail = (loglik(y, np.maximum(bound, 0), C + H, D, a, k, bd) - loglik(y, np.maximum(bound, 0), C - H, D, a, k, bd)) / (2 * H)
    return np.where(bound >= 0, tail, score_density(logit(np.clip(y, *bd)), C, D, a, k))


def fisher(C, D, a, k, bd, nq=400):
    """Expected information E[s(Y; C)^2] of one score at capability C: the two censored outcomes plus the rest,
    integrated over quantiles (as scripts/xci_weights.py's fisher)."""
    C, D, a, k = np.broadcast_arrays(*(np.asarray(v, float) for v in (C, D, a, k)))
    A, B = shapes(C, D, a, k)
    F0, F1 = Beta.cdf(bd[0], A, B), Beta.cdf(bd[1], A, B)
    z = np.zeros_like(C)
    out = np.exp(log_lower(bd[0], A, B)) * score(z, z.astype(int), C, D, a, k, bd) ** 2 \
        + np.exp(log_lower(1 - bd[1], B, A)) * score(z + 1, z.astype(int) + 1, C, D, a, k, bd) ** 2
    for q in (np.arange(nq) + 0.5) / nq:
        yy = np.clip(Beta.ppf(F0 + q * (F1 - F0), A, B), *bd)
        out = out + (F1 - F0) / nq * score_density(logit(yy), C, D, a, k) ** 2
    return out
