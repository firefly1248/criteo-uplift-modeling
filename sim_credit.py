"""Semi-synthetic design (v3): real credit-card accounts, real untreated outcome, simulated effect with known truth.

Parameters are fixed here. History: v1 and v2 were set by truth-only diagnostics (no method run); v3 applies the
review of v2 (noise slope 0.50 -> 0.25, ITE clipped to the account's real balance and to 1.2 x limit, demographics
dropped, effect noise redrawn per repeat). Two reviewers also ran stand-in methods on v2; v3 is not tuned on them.

Data: UCI "Default of credit card clients", OpenML data_id 42477 version 1 (30,000 accounts, Taiwan 2005, CC BY 4.0).
Features: limit, age and the April-August panels pay2..6, bill2..6, paid2..6.
The September panel (pay1, bill1, paid1) is the outcome month and is never a feature; `y` (default) is dropped.
Untreated outcome Y(0) = bill1, the real September statement balance (heavy tail, zeros, a few negatives).
Effect, in money, as a share of the credit limit L:
    g    = -0.01 + 0.45 heavy S(20 trend) good - 0.25 heavy late      (expected effect, in limits)
    s    = 0.08 + 0.25 |g|                                             (unexplained part grows with the effect)
    ITE  = clip(L g + (L s / sqrt 2) Laplace(0,1), -max(Y0, 0), max(1.2 L - Y0, 0))
    Y(1) = Y(0) + ITE
with utilisation u = clip(bill2/L, 0, 1.2), trend = clip((bill2-bill4)/L, -.5, .5), heavy = S(8(u-.6)),
good = pay2 <= 0, late = pay2 >= 2. Treatment is randomized with known e = 0.5.
Truth given the account's features and real Y0, in closed form: p_pos = P(ITE > 0), tau = E[ITE] (clipped Laplace).
Sensitivity switches: kappa scales g (dose); noise='indep' replaces the noise scale by 0.12 x median limit in money.
"""
import hashlib
from functools import lru_cache

import numpy as np
from sklearn.datasets import fetch_openml

SEED = 20261224
E = 0.5
MD5 = "534e1c03b436edbf2280d587010fe706"  # md5 of the float64 values of the 30,000 x 24 frame
S = lambda z: 1 / (1 + np.exp(-z))


@lru_cache(maxsize=1)
def load_accounts(data_home=None):
    D = fetch_openml(data_id=42477, as_frame=True, data_home=data_home, parser='auto').frame.drop(columns='y').astype(float)
    D.columns = (['limit', 'sex', 'edu', 'marriage', 'age'] + [f'pay{i}' for i in range(1, 7)]
                 + [f'bill{i}' for i in range(1, 7)] + [f'paid{i}' for i in range(1, 7)])
    if MD5:
        assert data_md5(D) == MD5, 'OpenML 42477 content changed'
    return D


def data_md5(D):
    return hashlib.md5(np.ascontiguousarray(D.to_numpy(dtype='float64')).tobytes()).hexdigest()


def _cdf(v, mu, b):
    return np.where(v < mu, .5 * np.exp(-np.abs(v - mu) / b), 1 - .5 * np.exp(-np.abs(v - mu) / b))


def _partial_mean(v, mu, b):
    """Integral of z f(z) dz from -inf to v for Laplace(mu, b)."""
    return np.where(v <= mu, .5 * np.exp((v - mu) / b) * (v - b), mu - .5 * (v + b) * np.exp(-(v - mu) / b))


def make_data(rep=0, kappa=1.0, noise='base', data_home=None):
    D = load_accounts(data_home)
    X = D.drop(columns=['sex', 'edu', 'marriage', 'pay1', 'bill1', 'paid1'])
    y0 = D.bill1.to_numpy()
    L = X.limit.to_numpy()
    u = np.clip(X.bill2 / L, 0, 1.2).to_numpy()
    trend = np.clip((X.bill2 - X.bill4) / L, -.5, .5).to_numpy()
    good, late = (X.pay2 <= 0).to_numpy(), (X.pay2 >= 2).to_numpy()
    heavy = S(8 * (u - .6))
    g = kappa * (-0.01 + 0.45 * heavy * S(20 * trend) * good - 0.25 * heavy * late)
    s = 0.08 + 0.25 * np.abs(g)
    mu = L * g
    beta = (np.full(len(L), 0.12 * np.median(L)) if noise == 'indep' else L * s) / np.sqrt(2)
    lo, hi = -np.clip(y0, 0, None), np.clip(1.2 * L - y0, 0, None)
    rng = np.random.default_rng([SEED, rep])
    ite = np.clip(mu + beta * rng.laplace(size=len(X)), lo, hi)
    t = rng.binomial(1, E, len(X))
    y1 = y0 + ite
    p_pos = np.where(hi > 0, 1 - _cdf(0.0, mu, beta), 0.0)
    tau = lo * _cdf(lo, mu, beta) + _partial_mean(hi, mu, beta) - _partial_mean(lo, mu, beta) + hi * (1 - _cdf(hi, mu, beta))
    return dict(mu=mu, beta=beta, lo=lo, hi=hi, X=X, T=t, Y=np.where(t == 1, y1, y0), Y0=y0, Y1=y1, ITE=ite, tau=tau,
                p_pos=p_pos, limit=L,
                segment=np.where(late, 'late', np.where(good & (u > .6), 'good, high use', np.where(good, 'good, low use', 'other'))))
