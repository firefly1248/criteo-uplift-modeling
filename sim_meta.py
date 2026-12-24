"""Which effect estimator sets the centre of an ITE interval: meta-learner comparison on the credit-card design.

    nice -n 5 .venv-ite/bin/python sim_meta.py [--smoke]

Design (fixed before this run; nothing is tuned on its results):
  data     sim_credit.make_data (real accounts, simulated effect, known tau and p_pos). One draw of effect noise and
           treatment per (size, repeat). A subsample of n accounts is observed; the other 30,000 - n accounts are the
           held-out test set (never used to fit or calibrate).
  split    of the n observed accounts: fit 35%, tau 35%, cal 30% (random order).
  scale    raw (money) and rel (Y / credit limit). The sign of the effect is the same, the common half-width is not.
  rule     select the account when the lower bound > 0. Wrong choice: realized ITE <= 0.
  width    every centre except the library gets ONE half-width: the (1 - alpha) conformal quantile of
           |DR score - centre| on cal. DR score = (T-e)/(e(1-e)) (Y - mu_T) + mu1 - mu0, e = 0.5 known.
           DR_split uses mu fitted on fit; the 70% learners use mu fitted on fit + tau.
  library  ConformalITE (per-arm absolute residual calibration, alpha/2 per arm), mu35 or mu70 as slot A.
  learners DR_split  our pipeline: arm models on fit (35%), effect model on the DR score on tau (35%); the width
                    score uses the arm models fitted on fit only
           DR_cf    DR score with 2-fold cross-fitted arm models on fit + tau, effect model on all of it
           T        mu1 - mu0 on fit + tau (the library centre at equal data)
           X        X-learner on fit + tau, weight 0.5
           S        one model on [x, T] on fit + tau
           CFDML    econml CausalForestDML (cv 2, prior propensity, LightGBM outcome model) on fit + tau
           ATE      constant difference in means (null: should select nobody or everybody)
           ORACLE   infeasible: the true tau (it contains the real baseline Y0, which is not a feature) as centre,
                    with its own cal quantile
           LIB      library intervals, arm models on fit; LIB_full: arm models on fit + tau
           All learners except DR_split and LIB use 70% of the observed accounts and the width score from the same
           70% arm models; DR_split and LIB use the 35% arm models, so they differ in width as well as in centre.
  regressor cfg: reg (small LightGBM, the primary) and copied (notebook 07 parameters verbatim), for every LightGBM
           learner. CFDML has its own forest.
  oracle same size: for every cell, the top-k test accounts by true p_pos with k = number the cell selected.
  size matched: wrong counts among the top 1, 2, 5, 10% of test accounts by each learner's own centre, and among the
           top accounts by true p_pos at the same sizes, so learners are compared at the same number selected.
  wrong    = realized ITE <= 0 (zero effects are common: accounts at the credit limit); n_neg counts ITE < 0 only.
"""
import hashlib
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from lightgbm import LGBMRegressor
from pyconformal.causal import ConformalITE
from sklearn.dummy import DummyClassifier

import ite_library_compare as ilc
import sim_credit as sc


SMOKE = '--smoke' in sys.argv
ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
TOPM = (0.01, 0.02, 0.05, 0.10)
PYCONFORMAL_COMMIT = '1f2fd9a90e5d7d31b844170d3c2091aebecee747'
SIZES = {1000: 2, 3000: 1} if SMOKE else {1000: 100, 3000: 100, 10000: 60}
OFFSET = {1000: 0, 3000: 1000, 10000: 2000}  # different sizes never share an effect-noise draw
E = sc.E
REG = dict(n_estimators=200, learning_rate=0.03, num_leaves=8, max_depth=3, min_child_samples=30,
           subsample=0.7, subsample_freq=1, reg_lambda=5.0)
CFGS = {'reg': REG, 'copied': {k: v for k, v in ilc.LGBM_PARAMS.items() if k not in ('random_state', 'n_jobs', 'verbose')}}
OUT = ilc.ROOT / 'results' / 'ite' / ('sim_meta_smoke.csv' if SMOKE else 'sim_meta.csv')


def lgbm(cfg, seed):
    return LGBMRegressor(**CFGS[cfg], random_state=seed, n_jobs=1, verbose=-1)


def pseudo(Y, T, mu0, mu1):
    return (T - E) / (E * (1 - E)) * (Y - np.where(T == 1, mu1, mu0)) + mu1 - mu0


def fit_arms(cfg, seed, X, Y, T, ii):
    return [lgbm(cfg, seed).fit(X[ii[T[ii] == w]], Y[ii[T[ii] == w]]) for w in (0, 1)]


def predict_arms(ms, X, ii):
    return ms[0].predict(X[ii]), ms[1].predict(X[ii])


def repeat(n, r):
    drep = OFFSET[n] + r
    d = sc.make_data(rep=drep)
    X, T, L = d['X'].to_numpy(), d['T'], d['limit']
    rng = np.random.default_rng([sc.SEED, drep, n])
    sub = rng.choice(len(X), n, replace=False)
    seed = int(rng.integers(2 ** 31))
    i_f, i_t, i_c = np.split(sub, [int(.35 * n), int(.70 * n)])
    i_ft = sub[:int(.70 * n)]
    te = np.setdiff1d(np.arange(len(X)), sub)
    p_pos, ite_raw, tau_raw = d['p_pos'][te], d['ITE'][te], d['tau'][te]
    order = np.argsort(-p_pos, kind='stable')
    orc_wrong = np.concatenate([[0], np.cumsum(ite_raw[order] <= 0)])
    orc_exp = np.concatenate([[0.], np.cumsum(1 - p_pos[order])])
    orc_neg = np.concatenate([[0], np.cumsum(ite_raw[order] < 0)])
    ks = {f: int(round(f * len(te))) for f in TOPM}
    rows = []

    for sn, s in (('raw', np.ones(len(X))), ('rel', 1 / L)):
        Y = d['Y'] * s
        ite, tau_true = ite_raw * s[te], tau_raw * s[te]

        def topm(tau_hat):
            if tau_hat is None:
                return {}
            top = np.argsort(-tau_hat, kind='stable')
            out = {}
            for f, k in ks.items():
                out[f'top{int(f * 100)}_wrong'] = int((ite_raw[top[:k]] <= 0).sum())
                out[f'top{int(f * 100)}_neg'] = int((ite_raw[top[:k]] < 0).sum())
                out[f'top{int(f * 100)}_orc'] = int(orc_wrong[k])
            return out

        def record(cfg, learner, a, lo, hi, q, tau_hat, tm):
            sel = lo > 0
            k = int(sel.sum())
            rows.append(dict(
                n=n, rep=r, scale=sn, cfg=cfg, learner=learner, alpha=a, q=q, n_test=len(te), n_sel=k,
                n_wrong=int((ite_raw[sel] <= 0).sum()), n_neg=int((ite_raw[sel] < 0).sum()),
                exp_wrong=float((1 - p_pos[sel]).sum()), orc_neg=int(orc_neg[k]),
                n_sel_tau_le0=int((tau_raw[sel] <= 0).sum()), n_cov=int(((ite >= lo) & (ite <= hi)).sum()),
                n_inf=int(np.isinf(lo).sum()),
                spread=np.nan if tau_hat is None else float(np.std(tau_hat)),
                rmse=np.nan if tau_hat is None else float(np.sqrt(np.mean((tau_hat - tau_true) ** 2))),
                orc_wrong=int(orc_wrong[k]), orc_exp=float(orc_exp[k]), **tm))

        def dr_cells(cfg, learner, tau_c, tau_te, mu_c):
            scores = np.abs(pseudo(Y[i_c], T[i_c], *mu_c) - tau_c)
            tm = topm(tau_te)
            for a in ALPHAS:
                q = ilc.conformal_qhat(scores, a)
                record(cfg, learner, a, tau_te - q, tau_te + q, q, tau_te, tm)

        def lib_cells(cfg, learner, mu_c, mu_te):
            lib = ConformalITE().calibrate(y=Y[i_c], treatment=T[i_c], mu0_pred=mu_c[0], mu1_pred=mu_c[1],
                                           propensity=np.full(len(i_c), E))
            for a in ALPHAS:
                iv = lib.predict_ite(mu0_pred=mu_te[0], mu1_pred=mu_te[1], alpha=a, propensity=np.full(len(te), E))
                w = (iv[:, 1] - iv[:, 0]) / 2
                record(cfg, learner, a, iv[:, 0], iv[:, 1], np.median(w[np.isfinite(w)]) if np.isfinite(w).any() else np.nan,
                       None, {})

        for cfg in CFGS:
            ms35 = fit_arms(cfg, seed, X, Y, T, i_f)
            mu35_t, mu35_c, mu35_te = (predict_arms(ms35, X, ii) for ii in (i_t, i_c, te))
            ms70 = fit_arms(cfg, seed, X, Y, T, i_ft)
            mu70_ft, mu70_c, mu70_te = (predict_arms(ms70, X, ii) for ii in (i_ft, i_c, te))

            # DR_split: effect model on the DR score on tau
            m = lgbm(cfg, seed).fit(X[i_t], pseudo(Y[i_t], T[i_t], *mu35_t))
            dr_cells(cfg, 'DR_split', m.predict(X[i_c]), m.predict(X[te]), mu35_c)
            lib_cells(cfg, 'LIB', mu35_c, mu35_te)

            # T and LIB_full
            dr_cells(cfg, 'T', mu70_c[1] - mu70_c[0], mu70_te[1] - mu70_te[0], mu70_c)
            lib_cells(cfg, 'LIB_full', mu70_c, mu70_te)

            # X: imputed effects from the other arm, plug-in, weight 0.5
            tr, co = i_ft[T[i_ft] == 1], i_ft[T[i_ft] == 0]
            mu0_tr, mu1_co = ms70[0].predict(X[tr]), ms70[1].predict(X[co])
            m1 = lgbm(cfg, seed).fit(X[tr], Y[tr] - mu0_tr)
            m0 = lgbm(cfg, seed).fit(X[co], mu1_co - Y[co])
            x_c = 0.5 * (m0.predict(X[i_c]) + m1.predict(X[i_c]))
            x_te = 0.5 * (m0.predict(X[te]) + m1.predict(X[te]))
            dr_cells(cfg, 'X', x_c, x_te, mu70_c)

            # S: one model on [x, T]
            Xs = np.column_stack([X[i_ft], T[i_ft]])
            ms = lgbm(cfg, seed).fit(Xs, Y[i_ft])
            s_eff = lambda ii: (ms.predict(np.column_stack([X[ii], np.ones(len(ii))]))
                                - ms.predict(np.column_stack([X[ii], np.zeros(len(ii))])))
            dr_cells(cfg, 'S', s_eff(i_c), s_eff(te), mu70_c)

            # DR_cf: 2-fold cross-fitted arm models, effect model on the stacked out-of-fold scores
            half = np.array_split(i_ft, 2)
            ps = np.empty(len(i_ft))
            for k in (0, 1):
                mk = fit_arms(cfg, seed, X, Y, T, half[1 - k])
                ps[np.isin(i_ft, half[k])] = pseudo(Y[half[k]], T[half[k]], *predict_arms(mk, X, half[k]))
            m = lgbm(cfg, seed).fit(X[i_ft], ps)
            dr_cells(cfg, 'DR_cf', m.predict(X[i_c]), m.predict(X[te]), mu70_c)

            # controls: constant ATE, oracle centre
            ate = Y[tr].mean() - Y[co].mean()
            dr_cells(cfg, 'ATE', np.full(len(i_c), ate), np.full(len(te), ate), mu70_c)
            dr_cells(cfg, 'ORACLE', (d['tau'] * s)[i_c], tau_true, mu70_c)

            if cfg == 'reg':
                cf = CausalForestDML(model_y=lgbm('reg', seed), model_t=DummyClassifier(strategy='prior'),
                                     discrete_treatment=True, cv=2, n_estimators=200, min_samples_leaf=20,
                                     random_state=seed, n_jobs=1).fit(Y[i_ft], T[i_ft], X=X[i_ft])
                dr_cells('reg', 'CFDML', cf.effect(X[i_c]).ravel(), cf.effect(X[te]).ravel(), mu70_c)
    return rows


def run_config():
    files = ('sim_credit.py', 'sim_meta.py', 'ite_library_compare.py')
    return dict(
        md5={f: hashlib.md5((ilc.ROOT / f).read_bytes()).hexdigest() for f in files}, data_md5=sc.MD5, seed=sc.SEED,
        sizes=SIZES, offset=OFFSET, alphas=ALPHAS, cfgs=CFGS,
        topm=TOPM, pyconformal_commit=PYCONFORMAL_COMMIT, python=platform.python_version(),
        versions={p: version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'joblib', 'lightgbm', 'econml', 'pyconformal')})


if __name__ == '__main__':
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.with_suffix('.config.json').write_text(json.dumps(run_config(), indent=1, default=str))
    rows, t0 = [], time.time()
    for n, reps in SIZES.items():
        for r in range(reps):
            rows += repeat(n, r)
            if r % 10 == 9 or r == reps - 1:
                pd.DataFrame(rows).to_csv(OUT, index=False)
                print(f'n={n} rep {r + 1}/{reps} elapsed {time.time() - t0:.0f}s', flush=True)
    print('done', OUT, flush=True)
