"""Fully synthetic design where the features carry the effect and the truth is known.

    nice -n 5 .venv-ite/bin/python sim_design.py [--smoke]

Fixed before the first run (not tuned afterwards):
  x1..x6 ~ N(0,1) independent, no ties.
  baseline  m0  = 2 + x1 + 0.5 x2
  effect    tau = 2 sigmoid(3 (x3 - 0.8)) + 0.25 x4 - 0.1   (a clear positive group, a flat middle, some negative)
  noise sd  sigma = 0.5 exp(0.5 x5), drawn independently for Y0 and Y1 (x6 is pure noise)
  treatment randomized with known e = 0.5.
size : n = 300..30000 subsampled from one pool of 100,000, many repeats
full : the whole pool, seeds 42-46
Per run and alpha: units selected by the rule lower bound > 0, realized bad choices (ITE <= 0) among them,
expected bad share from the known truth, expected effect among them, and the same counts over all test units.

Result of the default run (sizes 300 to 30000, library part), realized bad share among the units selected:
  alpha 0.20: n = 3000  4.2% (0.8% selected), n = 10000  4.7% (1.4%), n = 30000  3.4% (1.6%)
  alpha 0.30: n = 3000  3.7% (3.3% selected), n = 10000  4.3% (5.2%), n = 30000  3.2% (5.7%)
Below the 10% and 15% the usual reading predicts. At n = 1000 fewer than 100 units are selected, so it is not read.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import ite_library_compare as ilc

SMOKE = '--smoke' in sys.argv
PILOT = '--pilot' in sys.argv
ALPHAS = (0.05, 0.10, 0.20, 0.30)
SIZES = {} if PILOT else {300: 2, 1000: 2} if SMOKE else {300: 200, 1000: 200, 3000: 100, 10000: 40, 30000: 20}
POOL = 5000 if SMOKE else 100_000
SEEDS = (42,) if SMOKE or PILOT else ilc.SEEDS_FULL
E = 0.5

sigmoid = lambda z: 1 / (1 + np.exp(-z))
ilc.configure(SMOKE, 1, ilc.ROOT / 'results' / 'ite')

g = np.random.RandomState(11)
X = g.randn(POOL, 6)
m0 = 2 + X[:, 0] + 0.5 * X[:, 1]
tau = 2 * sigmoid(3 * (X[:, 2] - 0.8)) + 0.25 * X[:, 3] - 0.1
sigma = 0.5 * np.exp(0.5 * X[:, 4])
Y0 = m0 + sigma * g.randn(POOL)
Y1 = m0 + tau + sigma * g.randn(POOL)
T = g.binomial(1, E, POOL)
Y = np.where(T == 1, Y1, Y0)
ITE = Y1 - Y0
p_bad = norm.cdf(-tau / (np.sqrt(2) * sigma))  # P(ITE <= 0 | x), known
print('tau quantiles 5/25/50/75/95', np.quantile(tau, [.05, .25, .5, .75, .95]).round(2),
      'P(tau<=0)', (tau <= 0).mean().round(3), 'P(tau>1)', (tau > 1).mean().round(3),
      'P(ITE<=0)', (ITE <= 0).mean().round(3), 'oracle share with P(bad|x)<=0.10:', (p_bad <= 0.10).mean().round(3),
      flush=True)
Xd = pd.DataFrame(X, columns=[f'x{j + 1}' for j in range(6)])
rows = []


def decide(part, rep, sub, seed):
    Xs, Ys, Ts, Is = Xd.iloc[sub], Y[sub], T[sub], ITE[sub]
    n = len(Ys)
    e = np.full(n, E)
    i_phi, i_tau, i_cal, i_te = ilc.split_35(n, seed)
    dr, aux = ilc.conformal_dr_run(Xs, Ys, Ts, Is, e, i_phi, i_tau, i_cal, i_te, seed, alphas=ALPHAS)
    lib = ilc.lib_calibrate(Ys, Ts, aux['mu0'], aux['mu1'], e, i_cal)
    ite, tt, pb = Is[i_te], tau[sub][i_te], p_bad[sub][i_te]
    for a in ALPHAS:
        q = dr.loc[dr.alpha == a, 'half-width'].iloc[0]
        llo, lhi, _, _ = ilc.lib_intervals(lib, aux['mu0'], aux['mu1'], e, i_te, a)
        for method, lo, hi in (('DR', aux['tau_te'] - q, aux['tau_te'] + q), ('LIB', llo, lhi)):
            ap = lo > 0
            rows.append(dict(part=part, n=n, rep=rep, method=method, alpha=a, half_width=q if method == 'DR' else np.nan,
                             n_test=len(i_te), n_apply=int(ap.sum()), n_loss=int((ite[ap] <= 0).sum()),
                             exp_loss=float(pb[ap].sum()), n_tau_le0=int((tt[ap] <= 0).sum()),
                             n_miss_low=int((ite < lo).sum()), n_cov=int(((ite >= lo) & (ite <= hi)).sum()),
                             n_inf=int(np.isinf(lo).sum()), n_bad_all=int((ite <= 0).sum()),
                             n_oracle=int((pb <= a / 2).sum()), n_oracle_loss=int((ite[pb <= a / 2] <= 0).sum())))


rng = np.random.RandomState(1)
for n, reps in SIZES.items():
    for r in range(reps):
        decide('size', r, rng.choice(POOL, n, replace=False), r)
    print('size', n, 'done', flush=True)
for seed in SEEDS:
    decide('full', seed, np.arange(POOL), seed)
print('full done', flush=True)

df = pd.DataFrame(rows)
df.to_csv(ilc.ROOT / 'results' / 'ite' / ('sim_design_smoke.csv' if SMOKE else 'sim_design.csv'), index=False)
s = df.groupby(['part', 'method', 'alpha', 'n'])[['n_test', 'n_apply', 'n_loss', 'exp_loss', 'n_tau_le0', 'n_miss_low',
                                                  'n_cov', 'n_bad_all', 'n_oracle', 'n_oracle_loss']].sum()
s['share_apply'] = s.n_apply / s.n_test
s['bad_in_apply'] = s.n_loss / s.n_apply
s['exp_bad_in_apply'] = s.exp_loss / s.n_apply
s['coverage'] = s.n_cov / s.n_test
s['oracle_share'] = s.n_oracle / s.n_test
print(s[['n_apply', 'share_apply', 'bad_in_apply', 'exp_bad_in_apply', 'coverage', 'oracle_share']].round(3).to_string())
