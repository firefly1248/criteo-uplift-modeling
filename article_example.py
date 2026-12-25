"""Conformal ITE intervals on Hillstrom (Womens E-Mail vs No E-Mail, target: spend).

    .venv-ite/bin/python article_example.py
"""
import numpy as np
from lightgbm import LGBMRegressor
from pyconformal.causal import ConformalITE
from sklearn.model_selection import train_test_split
from sklift.datasets import fetch_hillstrom

ALPHA, E = 0.10, 0.5  # e = 0.5: the e-mail was assigned at random

X, y, segment = fetch_hillstrom(target_col='spend', return_X_y_t=True)
keep = segment.isin(['Womens E-Mail', 'No E-Mail']).to_numpy()
X, y = X[keep].reset_index(drop=True), y[keep].to_numpy(float)
t = (segment[keep] == 'Womens E-Mail').to_numpy(int)
X = X.astype({c: 'category' for c in X.select_dtypes(exclude='number')})

# 40% for the outcome models, 40% for calibration, 20% for the users we score
strata = t * 2 + (y > 0)
rest, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=strata)
fit, cal = train_test_split(rest, test_size=0.5, random_state=42, stratify=strata[rest])

# one outcome model per arm, trained on the fit part only
mu = [LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1)
      .fit(X.iloc[fit][t[fit] == w], y[fit][t[fit] == w]) for w in (0, 1)]
mu0, mu1 = (m.predict(X) for m in mu)
e = np.full(len(y), E)

lib = ConformalITE().calibrate(y=y[cal], treatment=t[cal], mu0_pred=mu0[cal], mu1_pred=mu1[cal], propensity=e[cal])
iv = lib.predict_ite(mu0_pred=mu0[test], mu1_pred=mu1[test], propensity=e[test], alpha=ALPHA)

lo, hi = iv[:, 0], iv[:, 1]
no_zero = np.mean((lo > 0) | (hi < 0))
nonzero_max = (y[t == 1] > 0).mean() + (y[t == 0] > 0).mean()  # ITE = 0 where both outcomes are 0
print(f'mean interval width {np.mean(hi - lo):.2f} dollars; users with lo > 0: {np.mean(lo > 0):.3f}, '
      f'hi < 0: {np.mean(hi < 0):.3f}')
print(f'intervals without 0: {no_zero:.3f}; the ITE is nonzero for at most {nonzero_max:.3f} of users')
out = (lo > 0) | (hi < 0)
yt, tt = y[test], t[test]
# a treated user with no spend cannot have a positive effect (Y(0) >= 0); a control user with no spend cannot have a negative one
impossible = ((lo > 0) & (tt == 1) & (yt == 0)) | ((hi < 0) & (tt == 0) & (yt == 0))
print(f'of {out.sum()} users whose interval excludes 0, {(y[test][out] == 0).sum()} spent nothing in the arm we observed')
print(f'of those, {impossible.sum()} have a sign of effect that the observed outcome rules out; users scored: {len(test)}, alpha {ALPHA}')
print(f'lo > 0: {(lo > 0).sum()}, of which ruled out {((lo > 0) & impossible).sum()}; '
      f'hi < 0: {(hi < 0).sum()}, of which ruled out {((hi < 0) & impossible).sum()}')
print(f'share who spent: treated {(y[t == 1] > 0).mean():.2%}, control {(y[t == 0] > 0).mean():.2%}')
