"""ITE intervals: pyconformal ConformalITE against the notebook 07 pseudo-outcome pipeline.

Methods: LIB (ConformalITE, mu0/mu1 on D_phi), LIB-full (mu0/mu1 on D_phi + D_tau),
DR (notebook 07 conformal meta-learner), CQR (counterfactual CQR, continuous outcomes only).
Experiments: E1 semi-synthetic Criteo, E3 real datasets, E2 base rate vs model.
E0 lives in tutorial_ite.py and runs from here in pipeline order (E0, E1, E3, E2).

    .venv-ite/bin/python preflight.py [--full]
    .venv-ite/bin/python ite_library_compare.py [--full]
    .venv-ite/bin/python make_report.py [--full]

Without --full this is the phase 0 smoke run: n_jobs=2, n_estimators=20, seed 42,
subsamples of 5-20k rows, outputs in results/ite_smoke/.
"""
import argparse
import json
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from pyconformal.causal import ConformalITE
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from criteo_data import _CACHE as CRITEO_PATH

# LightGBM 4.6 predict() on a pandas frame trips an sklearn 1.6 feature-name check; harmless.
warnings.filterwarnings('ignore', message='X does not have valid feature names')

# Bump by hand when the math or the CSV schema changes; a comment edit does not.
CODE_VERSION = 1

ROOT = Path(__file__).resolve().parent
DATA_HOME = Path.home() / 'scikit-uplift-data'
CACHE_PATH = ROOT / 'results' / 'cache' / 'criteo_500k_seed42.npz'

SEED = 42
SAMPLE_SIZE = 500_000
N_CRITEO = 13_979_592
N_SS = 200_000
CRITEO_FEATURES = [f'f{i}' for i in range(12)]
ALPHAS = (0.20, 0.10, 0.05)
SEEDS_FULL = (42, 43, 44, 45, 46)
E_CLIP = (0.02, 0.98)
BUDGET_S = 5.5 * 3600
PROP_AUC_THRESHOLD = 0.52
SMOKE_ROWS = 15_000
SMOKE_MIN_CELL = 30
FORCE_E1_GATE = False  # set True only to test the "E1 not reproduced" branch in smoke

# Copied verbatim from notebook 07; lgbm_params() overrides random_state and n_jobs.
LGBM_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=63,
    min_child_samples=50,
    colsample_bytree=0.8,
    random_state=SEED,
    n_jobs=-1,
    verbose=-1,
)

CFG = {'smoke': True, 'smoke_seeds': 1, 'n_jobs': 2, 'out': None, 't0': None}

KEY = ['exp', 'dataset', 'target', 'variant', 'cell_id', 'seed', 'e_source']
COLUMNS = KEY + [
    'method', 'alpha', 'nominal', 'status', 'code_version', 'seconds', 'n_cal', 'n_test',
    'e_value', 'qhat',
    'width_mean', 'width_p5', 'width_p50', 'width_p95', 'width_clip_mean',
    'share_full_range', 'share_excl0', 'share_excl0_has_support', 'share_excl0_no_support',
    'share_lo_gt0', 'share_hi_lt0', 'n_excl0', 'cov_excl0',
    'cov_ite', 'cov_ite0', 'n_ite0', 'cov_ite_nz', 'n_ite_nz', 'pseudo_cov',
    'cov_y1', 'n_y1', 'cov_y1_pos', 'n_y1_pos', 'cov_y0', 'n_y0', 'cov_y0_pos', 'n_y0_pos',
    'p1_test', 'p0_test', 'ite_cov_lb',
    'radius_t1', 'radius_t0', 'branch_width_raw_t1', 'branch_width_raw_t0',
    'branch_width_clip_t1', 'branch_width_clip_t0',
    'branch_share_cal_t1', 'branch_share_cal_t0', 'branch_share_cal_all', 'n_cal_t1', 'n_cal_t0',
    'margin_to_cliff_t1', 'margin_to_cliff_t0', 'margin_to_cliff_all',
    'err05_t1', 'err05_t0', 'auc_t1', 'auc_t0',
    'p_ite_nonzero_true', 'rate_target', 'dgp', 'effect', 'mu_setting',
    'prop_auc', 'prop_auc_lo', 'prop_auc_hi', 'prop_flag', 'share_p0_sat', 'share_p1_sat',
]
ORACLE_COLUMNS = KEY + ['method', 'status', 'code_version', 'seconds', 'n_test', 'label'] + [
    f'{c}_{g}' for g in (90, 95)
    for c in ('alpha_at_cov', 'width_at_cov', 'width_clip_at_cov', 'achieved_cov', 'censored', 'reason')
]
ERROR_COLUMNS = KEY + ['code_version', 'error', 'traceback']
ORACLE_GRID = np.round(np.arange(1, 191) * 0.005, 3)  # 0.005 .. 0.950


class OutOfTime(Exception):
    pass


def results_dir(smoke):
    return ROOT / 'results' / ('ite_smoke' if smoke else 'ite')


def configure(smoke, n_jobs, out):
    CFG.update(smoke=smoke, n_jobs=n_jobs, out=Path(out))
    CFG['out'].mkdir(parents=True, exist_ok=True)


def seeds():
    return SEEDS_FULL[:CFG['smoke_seeds']] if CFG['smoke'] else SEEDS_FULL


def lgbm_params(seed, **overrides):
    p = dict(LGBM_PARAMS, random_state=seed, n_jobs=CFG['n_jobs'])
    if CFG['smoke']:
        p['n_estimators'] = 20
    p.update(overrides)
    return p


# ---------------------------------------------------------------- data

def gather_rows(path, idx, chunksize=1_000_000, nrows=None):
    """Rows idx of the Criteo CSV in idx order, read chunk by chunk.

    Same parsing as criteo_data.fetch_criteo (C parser, float64 features), so the
    result equals fetch_criteo().data.iloc[idx] without holding the 14M-row frame.
    Also returns full-file counts for preflight.
    """
    labels = ['treatment', 'visit', 'conversion']
    dtype = {**dict.fromkeys(CRITEO_FEATURES, 'float64'), **dict.fromkeys(labels, 'int8')}
    order = np.argsort(idx, kind='stable')
    sidx = idx[order]
    X = np.empty((len(idx), len(CRITEO_FEATURES)))
    lab = {c: np.empty(len(idx), np.int8) for c in labels}
    stats = {'rows': 0, 'nan': dict.fromkeys(CRITEO_FEATURES + labels, 0),
             'n_t': [0, 0], 'visit_t': [0, 0], 'conversion_t': [0, 0]}
    start = 0
    for chunk in pd.read_csv(path, usecols=CRITEO_FEATURES + labels, dtype=dtype,
                             chunksize=chunksize, nrows=nrows):
        end = start + len(chunk)
        lo, hi = np.searchsorted(sidx, [start, end])
        rows = sidx[lo:hi] - start
        X[order[lo:hi]] = chunk[CRITEO_FEATURES].to_numpy()[rows]
        for c in labels:
            lab[c][order[lo:hi]] = chunk[c].to_numpy()[rows]
        t = chunk['treatment'].to_numpy()
        for w in (0, 1):
            stats['n_t'][w] += int((t == w).sum())
            stats['visit_t'][w] += int(chunk['visit'].to_numpy()[t == w].sum())
            stats['conversion_t'][w] += int(chunk['conversion'].to_numpy()[t == w].sum())
        for c, v in chunk.isna().sum().items():
            stats['nan'][c] += int(v)
        start = end
    stats['rows'] = start
    return X, lab, stats


def criteo_sample():
    """The notebook 07 subsample of 500 000 rows, cached as npz (built once)."""
    if CACHE_PATH.exists():
        z = np.load(CACHE_PATH)
        return {k: z[k] for k in z.files} | {'stats': json.loads(str(z['stats_json']))}
    np.random.seed(SEED)
    idx = np.random.choice(N_CRITEO, SAMPLE_SIZE, replace=False)
    X, lab, stats = gather_rows(CRITEO_PATH, idx)
    assert stats['rows'] == N_CRITEO, stats['rows']
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE_PATH, X=X, idx=idx, stats_json=json.dumps(stats), **lab)
    return criteo_sample()


def unit_rank(v):
    order = pd.Series(v).rank(method='average').values
    return order / (len(order) + 1)


def link(u):
    # Lei-Candes smooth link: mean 1 over U(0,1)
    return 2 / (1 + np.exp(-12 * (u - 0.5)))


def criteo_chain(d):
    """Notebook 07 cells 3, 17, 18, 20: split, Xs, Variant A and B, rng order kept."""
    X_full, y_full, treat_full = d['X'], d['conversion'], d['treatment']
    strat_key = treat_full * 2 + y_full
    X_train, X_test, y_train, y_test, t_train, t_test = train_test_split(
        X_full, y_full, treat_full, test_size=0.2, random_state=SEED, stratify=strat_key)
    rng = np.random.RandomState(SEED)
    idx_ss = rng.choice(len(X_train), N_SS, replace=False)
    Xs = X_train[idx_ss]
    u0, u2 = unit_rank(Xs[:, 0]), unit_rank(Xs[:, 2])
    u4, u8 = unit_rank(Xs[:, 4]), unit_rank(Xs[:, 8])
    # Variant A: continuous
    m0_true = link(u0) * link(u2)
    tau_true = link(u8) * link(u4) / 2.0
    sigma = 0.2 * (1 + u2)
    Y0a = m0_true + sigma * rng.randn(N_SS)
    Y1a = m0_true + tau_true + sigma * rng.randn(N_SS)
    Ta = rng.binomial(1, 0.85, N_SS)
    Ya = np.where(Ta == 1, Y1a, Y0a)
    # Variant B: binary, comparably rare base rate
    p0_true = 0.002 * link(u0) * link(u2)
    tau_b_true = 0.001 * link(u8) * link(u4)
    p1_true = np.clip(p0_true + tau_b_true, 0, 1)
    Y0b = (rng.rand(N_SS) < p0_true).astype(int)
    Y1b = (rng.rand(N_SS) < p1_true).astype(int)
    Tb = rng.binomial(1, 0.85, N_SS)
    Yb = np.where(Tb == 1, Y1b, Y0b)
    return dict(X_train=X_train, t_train=t_train, y_train=y_train, t_test=t_test, y_test=y_test,
                Xs=Xs, u0=u0, u2=u2, u4=u4, u8=u8, tau_true=tau_true, sigma=sigma,
                A=dict(X=Xs, Y=Ya, T=Ta, ITE=Y1a - Y0a),
                B=dict(X=Xs, Y=Yb, T=Tb, ITE=Y1b - Y0b))


def prep_features(X):
    """Non-numeric columns to category (pandas 3 reads strings as `str`), numbers to float32."""
    cat = set(X.select_dtypes(exclude='number').columns)
    return X.astype({c: 'category' if c in cat else 'float32' for c in X.columns})


def read_raw(name, smoke):
    """(features, treatment, targets) as the sklift loaders return them.

    Smoke reads Lenta and MegaFon with nrows=100 000 (memory); full uses fetch_*.
    """
    from sklift.datasets import fetch_hillstrom, fetch_lenta, fetch_megafon
    if name == 'hillstrom':
        X, y, t = fetch_hillstrom(target_col='all', download_if_missing=False, return_X_y_t=True)
        return X, t, y
    if name == 'lenta':
        if smoke:
            df = pd.read_csv(DATA_HOME / 'lenta_dataset.csv.gz', nrows=100_000)
            return df.drop(columns=['response_att', 'group']), df['group'], df[['response_att']]
        X, y, t = fetch_lenta(download_if_missing=False, return_X_y_t=True)
        return X, t, y.to_frame()
    if name == 'megafon':
        if smoke:
            df = pd.read_csv(DATA_HOME / 'megafon_dataset.csv.gz', nrows=100_000)
            return df.drop(columns=['conversion', 'treatment_group']), df['treatment_group'], df[['conversion']]
        X, y, t = fetch_megafon(download_if_missing=False, return_X_y_t=True)
        return X, t, y.to_frame()
    raise ValueError(name)


def e3_datasets(name, smoke):
    """E3 datasets built from one raw source: list of dicts with X, T, targets, e."""
    if name == 'criteo':
        d = criteo_sample()
        return [dict(dataset='criteo', X=d['X'], T=d['treatment'].astype(int),
                     targets={'conversion': d['conversion'].astype(float), 'visit': d['visit'].astype(float)},
                     e_kind='design', e=0.85, features=CRITEO_FEATURES)]
    X, t, y = read_raw(name, smoke)
    if name == 'hillstrom':
        out = []
        for arm in ('Womens', 'Mens'):
            keep = t.isin([f'{arm} E-Mail', 'No E-Mail']).to_numpy()
            Xa = prep_features(X[keep].reset_index(drop=True))
            out.append(dict(dataset=f'hillstrom_{arm.lower()}', X=Xa,
                            T=(t[keep] == f'{arm} E-Mail').astype(int).to_numpy(),
                            targets={c: y.loc[keep, c].to_numpy(float) for c in ('visit', 'spend')},
                            e_kind='design', e=0.5, features=list(Xa.columns)))
        return out
    if name == 'lenta':
        Xp = prep_features(X).drop(columns=['response_sms', 'response_viber'])  # same-campaign responses leak
        return [dict(dataset='lenta', X=Xp, T=(t == 'test').astype(int).to_numpy(),
                     targets={'response_att': y['response_att'].to_numpy(float)},
                     e_kind='train_share', e=None, features=list(Xp.columns))]
    if name == 'megafon':
        Xp = prep_features(X)
        return [dict(dataset='megafon', X=Xp, T=(t == 'treatment').astype(int).to_numpy(),
                     targets={'conversion': y['conversion'].to_numpy(float)},
                     e_kind='train_share', e=None, features=list(Xp.columns))]
    raise ValueError(name)


def smoke_subsample(key, n_target=SMOKE_ROWS, min_cell=SMOKE_MIN_CELL, seed=0):
    """All rows of rare key cells plus a random remainder; not a random subsample."""
    rng = np.random.RandomState(seed)
    cells, counts = np.unique(key, return_counts=True)
    rare = cells[counts * n_target / len(key) < 2 * min_cell]
    take = [np.flatnonzero(np.isin(key, rare))]
    pool = np.flatnonzero(~np.isin(key, rare))
    take.append(rng.choice(pool, min(n_target - len(take[0]), len(pool)), replace=False))
    idx = np.sort(np.concatenate(take))
    sub_cells, sub_counts = np.unique(key[idx], return_counts=True)
    full = dict(zip(cells, counts))
    assert all(c >= min(min_cell, full[k]) for k, c in zip(sub_cells, sub_counts))
    assert 5_000 <= len(idx) <= 20_000, len(idx)
    return idx


def split_35(n, seed):
    """Notebook 07 split inside conformal_dr_run: 35/35/15/15 by permutation."""
    perm = np.random.RandomState(seed).permutation(n)
    return (perm[:int(0.35 * n)], perm[int(0.35 * n):int(0.70 * n)],
            perm[int(0.70 * n):int(0.85 * n)], perm[int(0.85 * n):])


def split_e3(key, seed):
    """Test 20%, the rest 40/40/20 (D_phi, D_tau, D_cal), stratified by key."""
    idx = np.arange(len(key))
    tr, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=key)
    phi, rest = train_test_split(tr, test_size=0.6, random_state=seed, stratify=key[tr])
    tau, cal = train_test_split(rest, test_size=1 / 3, random_state=seed, stratify=key[rest])
    return phi, tau, cal, te


# ---------------------------------------------------------------- methods

def conformal_qhat(scores, alpha):
    """Split-conformal quantile with the finite-sample correction."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return np.sort(scores)[k - 1]


def take(X, ii):
    return X.iloc[ii] if isinstance(X, pd.DataFrame) else X[ii]


def conformal_dr_run(X, Y, T, ITE, e, i_phi, i_tau, i_cal, i_te, seed,
                     regression=True, alphas=ALPHAS):
    """Full conformal meta-learner pass; returns per-alpha ITE/pseudo coverage.

    Notebook 07 code with three changes: the split comes in as indices, seed sets
    LightGBM random_state, e is a per-unit array. Also returns mu0, mu1 and tau.
    """
    params = lgbm_params(seed)
    Model = LGBMRegressor if regression else LGBMClassifier
    ph0, ph1 = i_phi[T[i_phi] == 0], i_phi[T[i_phi] == 1]
    m0 = Model(**params).fit(take(X, ph0), Y[ph0])
    m1 = Model(**params).fit(take(X, ph1), Y[ph1])

    def pred(m, Z):
        return m.predict(Z) if regression else m.predict_proba(Z)[:, 1]

    mu0, mu1 = np.full(len(Y), np.nan), np.full(len(Y), np.nan)
    for ii in (i_tau, i_cal, i_te):
        mu0[ii], mu1[ii] = pred(m0, take(X, ii)), pred(m1, take(X, ii))
    res, aux = dr_from_mu(X, Y, T, ITE, e, mu0, mu1, i_tau, i_cal, i_te, seed, alphas)
    aux.update(m0=m0, m1=m1)
    return res, aux


def dr_from_mu(X, Y, T, ITE, e, mu0, mu1, i_tau, i_cal, i_te, seed, alphas=ALPHAS, tau_pred=None):
    """Second half of conformal_dr_run on given mu0, mu1 (arrays over all units).

    tau_pred replaces the tau model (oracle tau in E2).
    """
    def pseudo(ii):
        p0, p1 = mu0[ii], mu1[ii]
        mw = np.where(T[ii] == 1, p1, p0)
        return (T[ii] - e[ii]) / (e[ii] * (1 - e[ii])) * (Y[ii] - mw) + p1 - p0

    if tau_pred is None:
        tau_m = LGBMRegressor(**lgbm_params(seed)).fit(take(X, i_tau), pseudo(i_tau))
        tau_cal, tau_te = tau_m.predict(take(X, i_cal)), tau_m.predict(take(X, i_te))
    else:
        tau_m, tau_cal, tau_te = None, tau_pred[i_cal], tau_pred[i_te]
    Vc = np.abs(pseudo(i_cal) - tau_cal)
    yd_te = pseudo(i_te)

    out = []
    for a in alphas:
        q = conformal_qhat(Vc, a)
        out.append({
            'alpha': a, 'nominal': 1 - a, 'half-width': q,
            'ITE coverage': np.nan if ITE is None else (np.abs(ITE[i_te] - tau_te) <= q).mean(),
            'pseudo coverage': (np.abs(yd_te - tau_te) <= q).mean(),
        })
    aux = {'Vc': Vc, 'i_te': i_te, 'tau_te': tau_te, 'yd_te': yd_te, 'tau_m': tau_m,
           'mu0': mu0, 'mu1': mu1}
    return pd.DataFrame(out), aux


def fit_mu(X, Y, T, i_fit, i_pred, seed, regression, **overrides):
    """mu0, mu1 fitted on i_fit, predicted on i_pred (NaN elsewhere)."""
    Model = LGBMRegressor if regression else LGBMClassifier
    out = []
    for w in (0, 1):
        ii = i_fit[T[i_fit] == w]
        m = Model(**lgbm_params(seed, **overrides)).fit(take(X, ii), Y[ii])
        mu = np.full(len(Y), np.nan)
        Z = take(X, i_pred)
        mu[i_pred] = m.predict(Z) if regression else m.predict_proba(Z)[:, 1]
        out.append(mu)
    return out


def lib_calibrate(Y, T, mu0, mu1, e, i_cal):
    return ConformalITE().calibrate(y=Y[i_cal], treatment=T[i_cal], mu0_pred=mu0[i_cal],
                                    mu1_pred=mu1[i_cal], propensity=e[i_cal])


def lib_intervals(lib, mu0, mu1, e, i_te, a):
    """ITE interval and the two branch intervals at nominal 1 - a/2 each."""
    kw = dict(propensity=e[i_te])
    iv = lib.predict_ite(mu0_pred=mu0[i_te], mu1_pred=mu1[i_te], alpha=a, **kw)
    c1 = lib.predict_counterfactual(mu_pred=mu1[i_te], arm=1, alpha=a / 2, **kw)
    c0 = lib.predict_counterfactual(mu_pred=mu0[i_te], arm=0, alpha=a / 2, **kw)
    return iv[:, 0], iv[:, 1], c0, c1


def cqr_intervals(X, Y, T, i_phi, i_cal, i_te, seed, alphas=ALPHAS):
    """Counterfactual CQR per branch at nominal 1 - a/2; ITE = [L1 - U0, U1 - L0]."""
    out = {}
    for a in alphas:
        br, qh = {}, {}
        for w in (0, 1):
            ph, cw = i_phi[T[i_phi] == w], i_cal[T[i_cal] == w]
            ms = [LGBMRegressor(**lgbm_params(seed, objective='quantile', alpha=lv)).fit(take(X, ph), Y[ph])
                  for lv in (a / 4, 1 - a / 4)]

            def band(ii):
                q = np.column_stack([m.predict(take(X, ii)) for m in ms])
                return q.min(axis=1), q.max(axis=1)  # swap crossed quantiles

            lo_c, hi_c = band(cw)
            qh[w] = conformal_qhat(np.maximum(lo_c - Y[cw], Y[cw] - hi_c), a / 2)
            lo_t, hi_t = band(i_te)
            br[w] = np.column_stack([lo_t - qh[w], hi_t + qh[w]])
        out[a] = (br[1][:, 0] - br[0][:, 1], br[1][:, 1] - br[0][:, 0], br[0], br[1], qh)
    return out


def propensity_flag(X, T, i_fit, i_cal, i_te, seed):
    """2-fold out-of-fold LightGBM propensity on i_fit; AUC with 200-draw bootstrap CI."""
    skf = StratifiedKFold(2, shuffle=True, random_state=seed)
    oof, models = np.empty(len(i_fit)), []
    for tr, va in skf.split(i_fit, T[i_fit]):
        m = LGBMClassifier(**lgbm_params(seed)).fit(take(X, i_fit[tr]), T[i_fit[tr]])
        oof[va] = m.predict_proba(take(X, i_fit[va]))[:, 1]
        models.append(m)
    t_fit = T[i_fit]
    auc = roc_auc_score(t_fit, oof)
    rs = np.random.RandomState(seed)
    boots = []
    for _ in range(200):
        b = rs.randint(0, len(oof), len(oof))
        boots.append(roc_auc_score(t_fit[b], oof[b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    e = np.full(len(T), np.nan)
    e[i_fit] = oof
    for ii in (i_cal, i_te):
        e[ii] = np.mean([m.predict_proba(take(X, ii))[:, 1] for m in models], axis=0)
    return dict(prop_auc=auc, prop_auc_lo=lo, prop_auc_hi=hi,
                prop_flag=bool(lo > PROP_AUC_THRESHOLD)), np.clip(e, *E_CLIP)


# ---------------------------------------------------------------- metrics

def mean_or_nan(x):
    return float(np.mean(x)) if len(x) else np.nan


def interval_metrics(lo, hi, binary, covered=None, ite=None):
    w = hi - lo
    p5, p50, p95 = np.quantile(w, [0.05, 0.5, 0.95], method='inverted_cdf')
    excl0 = (lo > 0) | (hi < 0)
    m = dict(width_mean=w.mean(), width_p5=p5, width_p50=p50, width_p95=p95,
             share_excl0=excl0.mean(), share_lo_gt0=(lo > 0).mean(), share_hi_lt0=(hi < 0).mean(),
             n_excl0=int(excl0.sum()))
    if binary:
        has = excl0 & (((lo <= 1) & (hi >= 1)) | ((lo <= -1) & (hi >= -1)))
        m.update(width_clip_mean=(np.clip(hi, -1, 1) - np.clip(lo, -1, 1)).mean(),
                 share_full_range=((lo <= -1) & (hi >= 1)).mean(),
                 share_excl0_has_support=has.mean(), share_excl0_no_support=(excl0 & ~has).mean())
    if covered is not None:
        m.update(cov_ite=covered.mean(), cov_excl0=mean_or_nan(covered[excl0]))
        if binary:
            zero = ite == 0
            m.update(cov_ite0=mean_or_nan(covered[zero]), n_ite0=int(zero.sum()),
                     cov_ite_nz=mean_or_nan(covered[~zero]), n_ite_nz=int((~zero).sum()))
    return m


def branch_metrics(c0, c1, binary):
    m = {}
    for w, c in ((0, c0), (1, c1)):
        raw = c[:, 1] - c[:, 0]
        m[f'radius_t{w}'] = float(np.median(raw / 2))
        m[f'branch_width_raw_t{w}'] = raw.mean()
        if binary:
            m[f'branch_width_clip_t{w}'] = (np.clip(c[:, 1], 0, 1) - np.clip(c[:, 0], 0, 1)).mean()
    return m


def cqr_branch_metrics(c0, c1, qh):
    """Raw branch widths; for CQR the radius columns hold the additive correction qhat."""
    return dict(branch_metrics(c0, c1, False), radius_t0=qh[0], radius_t1=qh[1])


def branch_coverage(c0, c1, y, t):
    """Coverage of the observed Y(w) by the branch-w interval on test units of branch w."""
    m = {}
    for w, c in ((0, c0), (1, c1)):
        ok = (y >= c[:, 0]) & (y <= c[:, 1])
        br, pos = t == w, y > 0
        m.update({f'cov_y{w}': mean_or_nan(ok[br]), f'n_y{w}': int(br.sum()),
                  f'cov_y{w}_pos': mean_or_nan(ok[br & pos]), f'n_y{w}_pos': int((br & pos).sum())})
    return m


def cliff_metrics(y_cal, t_cal, a):
    """Share of Y = 1 (spend > 0) on D_cal per branch and its distance to the cliff."""
    pos = y_cal > 0
    s1, s0, s = pos[t_cal == 1].mean(), pos[t_cal == 0].mean(), pos.mean()
    return dict(branch_share_cal_t1=s1, branch_share_cal_t0=s0, branch_share_cal_all=s,
                n_cal_t1=int((t_cal == 1).sum()), n_cal_t0=int((t_cal == 0).sum()),
                margin_to_cliff_t1=s1 - a / 2, margin_to_cliff_t0=s0 - a / 2, margin_to_cliff_all=s - a)


# ---------------------------------------------------------------- block bookkeeping

def out_path(name):
    return CFG['out'] / name


def append_csv(path, df, columns):
    df = df.reindex(columns=columns)
    if path.exists():
        header = pd.read_csv(path, nrows=0).columns.tolist()
        assert header == columns, f'{path.name}: schema changed, bump CODE_VERSION and move the file'
    df.to_csv(path, mode='a', header=not path.exists(), index=False)


def done_blocks(csv):
    path = out_path(csv)
    if not path.exists():
        return set()
    df = pd.read_csv(path, dtype=str, usecols=KEY + ['status', 'code_version'])
    df = df[(df.status == 'ok') & (df.code_version == str(CODE_VERSION))]
    return set(map(tuple, df[KEY].to_numpy()))


def block_key(exp, dataset, target, variant='-', cell_id='-', seed=SEED, e_source='design'):
    return dict(exp=exp, dataset=dataset, target=target, variant=variant, cell_id=cell_id,
                seed=seed, e_source=e_source)


def check_time():
    if time.time() - CFG['t0'] > BUDGET_S:
        raise OutOfTime


def log_error(key, ex):
    print(f'  ERROR {key}: {ex!r}')
    err = dict(key, code_version=CODE_VERSION, error=repr(ex), traceback=traceback.format_exc())
    append_csv(out_path('errors.csv'), pd.DataFrame([err]), ERROR_COLUMNS)


def run_block(csv, key, fn, done):
    """Run one block, append its rows in one write; log failures to errors.csv and go on."""
    if tuple(str(key[k]) for k in KEY) in done:
        print(f'  skip (done): {key}')
        return 'skipped', None
    check_time()
    t0 = time.time()
    try:
        rows, extra = fn()
    except Exception as ex:  # one failed block must not stop the run
        log_error(key, ex)
        return 'error', None
    sec = time.time() - t0
    meta = dict(key, status='ok', code_version=CODE_VERSION, seconds=sec)
    if extra is not None:  # E1 oracle rows, written before the main append
        append_csv(out_path('e1_oracle.csv'), pd.DataFrame([dict(r, **meta) for r in extra]), ORACLE_COLUMNS)
    append_csv(out_path(csv), pd.DataFrame([dict(r, **meta) for r in rows]), COLUMNS)
    print(f'  ok {sec:7.1f}s {key}')
    return 'ok', rows


def project(exp, seed_seconds, n_seeds_left):
    elapsed = time.time() - CFG['t0']
    proj = seed_seconds * n_seeds_left
    print(f'[projection] {exp}: first seed {seed_seconds:.0f}s, {n_seeds_left} more seeds of the '
          f'{len(SEEDS_FULL)}-seed schedule -> {proj:.0f}s; elapsed {elapsed:.0f}s, '
          f'budget left {BUDGET_S - elapsed:.0f}s')
    return proj, BUDGET_S - elapsed


def run_state(**kw):
    path = out_path('run_state.json')
    state = json.loads(path.read_text()) if path.exists() else {}
    state.update(kw)
    path.write_text(json.dumps(state, indent=1))
    return state


# ---------------------------------------------------------------- E1

def e1_data():
    chain = criteo_chain(criteo_sample())
    out = {}
    for v in ('A', 'B'):
        d = chain[v]
        if CFG['smoke']:
            key = d['T'] if v == 'A' else d['T'] * 2 + d['Y']
            sub = smoke_subsample(key)
            d = {k: a[sub] for k, a in d.items()}
        out[v] = d
    return out


def oracle_rows(name, interval_at, ite_te, binary):
    """Width at equal achieved ITE coverage over the alpha grid; uses the true ITE.

    interval_at(alpha) returns (lo, hi) on test.
    """
    los, his = zip(*(interval_at(a) for a in ORACLE_GRID))
    row = dict(method=name, n_test=len(ite_te), label='oracle-tuned, diagnostic only')
    cov = np.array([((ite_te >= lo) & (ite_te <= hi)).mean() for lo, hi in zip(los, his)])
    for g in (90, 95):
        ok = np.flatnonzero(cov >= g / 100)
        if len(ok) == 0:
            row.update({f'reason_{g}': 'target coverage not reached on the grid', f'censored_{g}': False})
            continue
        j = ok.max()
        w = his[j] - los[j]
        row.update({f'alpha_at_cov_{g}': ORACLE_GRID[j], f'width_at_cov_{g}': w.mean(),
                    f'achieved_cov_{g}': cov[j], f'censored_{g}': bool(j == len(ORACLE_GRID) - 1),
                    f'reason_{g}': f'reached at the grid edge alpha={ORACLE_GRID[-1]}' if j == len(ORACLE_GRID) - 1 else ''})
        if binary:
            row[f'width_clip_at_cov_{g}'] = (np.clip(his[j], -1, 1) - np.clip(los[j], -1, 1)).mean()
    return row


def e1_block(d, variant, seed):
    X, Y, T, ITE = d['X'], d['Y'], d['T'], d['ITE']
    binary = variant == 'B'
    n = len(Y)
    i_phi, i_tau, i_cal, i_te = split_35(n, seed)
    e = np.clip(np.full(n, 0.85), *E_CLIP)
    dr, aux = conformal_dr_run(X, Y, T, ITE, e, i_phi, i_tau, i_cal, i_te, seed, regression=not binary)
    mu0, mu1 = aux['mu0'], aux['mu1']
    mu0f, mu1f = fit_mu(X, Y, T, np.concatenate([i_phi, i_tau]), np.concatenate([i_cal, i_te]),
                        seed, regression=not binary)
    libs = {'LIB': (lib_calibrate(Y, T, mu0, mu1, e, i_cal), mu0, mu1),
            'LIB-full': (lib_calibrate(Y, T, mu0f, mu1f, e, i_cal), mu0f, mu1f)}
    cqr = None if binary else cqr_intervals(X, Y, T, i_phi, i_cal, i_te, seed)
    ite = ITE[i_te]
    base = dict(n_cal=len(i_cal), n_test=len(i_te), e_value=0.85)
    rows = []
    for a in ALPHAS:
        cl = cliff_metrics(Y[i_cal], T[i_cal], a) if binary else {}
        for name, (lib, m0, m1) in libs.items():
            lo, hi, c0, c1 = lib_intervals(lib, m0, m1, e, i_te, a)
            rows.append(dict(base, method=name, alpha=a, nominal=1 - a, **cl, **branch_metrics(c0, c1, binary),
                             **interval_metrics(lo, hi, binary, (ite >= lo) & (ite <= hi), ite)))
        r = dr.loc[dr.alpha == a].iloc[0]
        q, tau_te = r['half-width'], aux['tau_te']
        m = interval_metrics(tau_te - q, tau_te + q, binary, np.abs(ite - tau_te) <= q, ite)
        m.update(cov_ite=r['ITE coverage'])  # the notebook's own formula
        rows.append(dict(base, method='DR', alpha=a, nominal=1 - a, qhat=q, pseudo_cov=r['pseudo coverage'], **cl, **m))
        if cqr is not None:
            lo, hi, c0, c1, qh = cqr[a]
            rows.append(dict(base, method='CQR', alpha=a, nominal=1 - a, **cqr_branch_metrics(c0, c1, qh),
                             **interval_metrics(lo, hi, False, (ite >= lo) & (ite <= hi), ite)))
    oracle = None
    if variant == 'A':  # Variant B: P(ITE = 0) = 0.997, widths at equal coverage are not comparable
        oracle = [oracle_rows(name, lambda a: lib_intervals(lib, m0, m1, e, i_te, a)[:2], ite, binary)
                  for name, (lib, m0, m1) in libs.items()]

        def dr_interval(a):
            q = conformal_qhat(aux['Vc'], a)
            return aux['tau_te'] - q, aux['tau_te'] + q

        oracle.append(oracle_rows('DR', dr_interval, ite, binary))
    return rows, oracle


E1_REF = {'A': dict(half_width=1.0175, cov=0.9756), 'B': dict(half_width=0.0061, cov=0.9109, cov_nz=0.0)}


def e1_gate():
    """DR, seed 42, alpha 0.10 against the stored notebook 07 output."""
    if CFG['smoke'] and not FORCE_E1_GATE:
        return dict(status='passed', note='smoke: regression not evaluated, gate counts as passed')
    if not out_path('e1.csv').exists():
        return dict(status='not_evaluated', note='no e1 rows: both seed 42 blocks failed')
    df = pd.read_csv(out_path('e1.csv'))
    df = df[(df.code_version == CODE_VERSION) & (df.seed == SEED) & (df.method == 'DR')
            & np.isclose(df.alpha, 0.10) & (df.status == 'ok')]
    res, ok, missing = {}, True, False
    for v, ref in E1_REF.items():
        r = df[df.variant == v]
        if r.empty:
            res[v] = 'missing'
            missing = True
            continue
        r = r.iloc[0]
        hw, cov = r['qhat'], r['cov_ite']
        if v == 'A':
            good = abs(hw - ref['half_width']) <= 1e-4 and abs(cov - ref['cov']) <= 1e-4
        else:
            good = (round(hw, 4) == ref['half_width'] and abs(cov - ref['cov']) <= 1e-4
                    and abs(r['cov_ite_nz'] - ref['cov_nz']) <= 1e-4)
        res[v] = dict(half_width=hw, cov=cov, cov_nz=r['cov_ite_nz'], ref=ref, ok=bool(good))
        ok &= good
    status = 'failed' if not ok else 'not_evaluated' if missing else 'passed'
    return dict(status=status, values=res,
                note='forced evaluation in smoke' if CFG['smoke'] else '')


def e1_reproduced():
    path = out_path('e1_gate.json')
    return not path.exists() or json.loads(path.read_text())['status'] != 'failed'


def run_e1():
    data = e1_data()
    done = done_blocks('e1.csv')
    for seed in seeds():
        for v in ('A', 'B'):
            run_block('e1.csv', block_key('e1', 'criteo_semisynthetic', 'y', variant=v, seed=seed),
                      lambda: e1_block(data[v], v, seed), done)
        if seed == SEED:
            gate = e1_gate()
            out_path('e1_gate.json').write_text(json.dumps(gate, indent=1, default=float))
            print(f'[E1 regression gate] {gate["status"]}: {gate.get("values", gate.get("note"))}')
            if gate['status'] == 'failed':
                print('E1 not reproduced: seeds 43-46 and E2 are skipped')
                return


# ---------------------------------------------------------------- E3

E3_SOURCES = ('criteo', 'hillstrom', 'lenta', 'megafon')


def e3_block(ds, target, seed, e_source):
    X, T = ds['X'], ds['T']
    y = ds['targets'][target]
    binary = target != 'spend'
    i_phi, i_tau, i_cal, i_te = split_e3(T * 2 + (y > 0), seed)
    n = len(y)
    if ds['e_kind'] == 'design':
        e_const = ds['e']
    else:  # Lenta, MegaFon: treatment share on train, not a design value
        e_const = T[np.concatenate([i_phi, i_tau, i_cal])].mean()
    e = np.clip(np.full(n, e_const), *E_CLIP)
    i_fit = np.concatenate([i_phi, i_tau])
    flag, e_fit = propensity_flag(X, T, i_fit, i_cal, i_te, seed)
    if e_source == 'fitted':
        e = e_fit
    dr, aux = conformal_dr_run(X, y, T, None, e, i_phi, i_tau, i_cal, i_te, seed, regression=not binary)
    mu0, mu1 = aux['mu0'], aux['mu1']
    mu0f, mu1f = fit_mu(X, y, T, i_fit, np.concatenate([i_cal, i_te]), seed, regression=not binary)
    libs = {'LIB': (lib_calibrate(y, T, mu0, mu1, e, i_cal), mu0, mu1),
            'LIB-full': (lib_calibrate(y, T, mu0f, mu1f, e, i_cal), mu0f, mu1f)}
    cqr = None if binary else cqr_intervals(X, y, T, i_phi, i_cal, i_te, seed)
    y_te, t_te = y[i_te], T[i_te]
    p1, p0 = (y_te[t_te == 1] > 0).mean(), (y_te[t_te == 0] > 0).mean()
    base = dict(n_cal=len(i_cal), n_test=len(i_te), e_value=float(np.mean(e[i_te])),
                p1_test=p1, p0_test=p0, **flag)

    def lb(lo, hi):
        # ITE = 0 wherever both potential outcomes are 0, so P(ITE != 0) <= p1 + p0
        return dict(ite_cov_lb=((lo <= 0) & (hi >= 0)).mean() - (p1 + p0))

    rows = []
    for a in ALPHAS:
        cl = cliff_metrics(y[i_cal], T[i_cal], a)
        for name, (lib, m0, m1) in libs.items():
            lo, hi, c0, c1 = lib_intervals(lib, m0, m1, e, i_te, a)
            rows.append(dict(base, method=name, alpha=a, nominal=1 - a / 2, **cl,
                             **interval_metrics(lo, hi, binary), **branch_metrics(c0, c1, binary),
                             **branch_coverage(c0, c1, y_te, t_te), **lb(lo, hi)))
        r = dr.loc[dr.alpha == a].iloc[0]
        q, tau_te = r['half-width'], aux['tau_te']
        rows.append(dict(base, method='DR', alpha=a, nominal=1 - a, qhat=q, pseudo_cov=r['pseudo coverage'],
                         **cl, **interval_metrics(tau_te - q, tau_te + q, binary), **lb(tau_te - q, tau_te + q)))
        if cqr is not None:
            lo, hi, c0, c1, qh = cqr[a]
            rows.append(dict(base, method='CQR', alpha=a, nominal=1 - a / 2, **cl, **cqr_branch_metrics(c0, c1, qh),
                             **interval_metrics(lo, hi, False), **branch_coverage(c0, c1, y_te, t_te)))
    return rows, None


def e3_load(preflight):
    out = []
    for src in E3_SOURCES:
        if preflight['datasets'][src]['status'] != 'ok':
            print(f'E3: {src} skipped: {preflight["datasets"][src].get("reason")}')
            continue
        try:  # one unreadable source must not take the others down
            loaded = []
            for ds in e3_datasets(src, CFG['smoke']):
                if CFG['smoke']:
                    ys = list(ds['targets'].values())
                    key = ds['T'] * 2 ** len(ys) + sum((y > 0).astype(int) * 2 ** i for i, y in enumerate(ys))
                    sub = smoke_subsample(key)
                    ds['X'] = take(ds['X'], sub)
                    if isinstance(ds['X'], pd.DataFrame):
                        ds['X'] = ds['X'].reset_index(drop=True)
                    ds['T'] = ds['T'][sub]
                    ds['targets'] = {k: v[sub] for k, v in ds['targets'].items()}
                loaded.append(ds)
            out += loaded
        except Exception as ex:
            log_error(block_key(f'e3_{src}', '-', '-'), ex)
    return out


def run_e3(preflight):
    datasets = e3_load(preflight)
    done = done_blocks('e3.csv')
    for seed in seeds():
        t_seed = time.time()
        for ds in datasets:
            for target in ds['targets']:
                key = block_key('e3', ds['dataset'], target, seed=seed, e_source=ds['e_kind'])
                status, rows = run_block('e3.csv', key, lambda: e3_block(ds, target, seed, ds['e_kind']), done)
                if status == 'skipped':  # the flag of the earlier run decides on the fitted block
                    prev = pd.read_csv(out_path('e3.csv'), dtype=str)
                    same = (prev[KEY] == pd.Series(key).astype(str)).all(axis=1)
                    flagged = prev.loc[same & (prev.code_version == str(CODE_VERSION)), 'prop_flag'].eq('True').any()
                else:
                    flagged = status == 'ok' and bool(rows[0]['prop_flag'])
                if flagged:
                    run_block('e3.csv', dict(key, e_source='fitted'),
                              lambda: e3_block(ds, target, seed, 'fitted'), done)
        if seed == SEED:
            project('E3', time.time() - t_seed, len(SEEDS_FULL) - 1)


# ---------------------------------------------------------------- E2

E2_RATES = (0.002, 0.005, 0.01, 0.015, 0.02, 0.0225, 0.025, 0.0275, 0.03, 0.04, 0.045, 0.05,
            0.055, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.15, 0.20)
MU_SETTINGS = ('constant', 'weak', 'notebook', 'oracle')


def e2_cells(smoke):
    """cell_index numbers (rate, effect case, DGP); the mu setting is not part of it."""
    cells = [('link', r, eff) for r in E2_RATES for eff in ('zero', 'link')]
    cells += [('strong', 0.10, eff) for eff in ('zero', 'link')]
    out = [dict(index=i, dgp=d, rate=r, effect=eff, cell_id=f'{d}|r={r:g}|tau={eff}')
           for i, (d, r, eff) in enumerate(cells)]
    if smoke:  # every fifth rate plus the strong DGP
        keep = set(E2_RATES[::5])
        out = [c for c in out if c['dgp'] == 'strong' or c['rate'] in keep]
    return out


def increasing_root(f, target, lo, hi, iters=100):
    while f(hi) < target:
        hi *= 2
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2


def e2_probs(chain, cell):
    u0, u2, u4, u8 = chain['u0'], chain['u2'], chain['u4'], chain['u8']
    base = link(u0) * link(u2)
    if cell['dgp'] == 'link':
        c = increasing_root(lambda c: np.clip(c * base, 0, 1).mean(), cell['rate'], 0.0, 1.0)
        p0 = np.clip(c * base, 0, 1)
        tau = 0.5 * c * link(u8) * link(u4)
    else:
        z0 = base / base.max()
        b = increasing_root(lambda b: expit(b + 9 * z0).mean(), cell['rate'], -50.0, 50.0)
        p0 = expit(b + 9 * z0)
        tau = 0.05 * link(u8) * link(u4)
    p1 = p0 if cell['effect'] == 'zero' else np.clip(p0 + tau, 0, 1)
    return p0, p1


def e2_data(chain, cell):
    p0, p1 = e2_probs(chain, cell)
    rng = np.random.RandomState(1000 + cell['index'])
    n = len(p0)
    Y0 = (rng.rand(n) < p0).astype(int)
    Y1 = (rng.rand(n) < p1).astype(int)
    T = rng.binomial(1, 0.85, n)
    Y = np.where(T == 1, Y1, Y0)
    d = dict(X=chain['Xs'], Y=Y, T=T, ITE=Y1 - Y0, p0=p0, p1=p1)
    info = dict(p_ite_nonzero_true=float((Y1 != Y0).mean()), rate_target=cell['rate'],
                share_p0_sat=float((p0 >= 1).mean()), share_p1_sat=float((p1 >= 1).mean()),  # clipped at 1
                dgp=cell['dgp'], effect=cell['effect'])
    if CFG['smoke']:
        sub = smoke_subsample(T * 2 + Y)
        d = {k: v[sub] for k, v in d.items()}
    return d, info


def e2_block(d, info, mu_setting, seed):
    X, Y, T, ITE = d['X'], d['Y'], d['T'], d['ITE']
    n = len(Y)
    i_phi, i_tau, i_cal, i_te = split_35(n, seed)
    e = np.full(n, 0.85)
    if mu_setting == 'constant':
        mu0 = np.full(n, Y[i_phi][T[i_phi] == 0].mean())
        mu1 = np.full(n, Y[i_phi][T[i_phi] == 1].mean())
    elif mu_setting == 'oracle':
        mu0, mu1 = d['p0'], d['p1']
    else:
        kw = {'n_estimators': 20} if mu_setting == 'weak' else {}
        mu0, mu1 = fit_mu(X, Y, T, i_phi, np.concatenate([i_tau, i_cal, i_te]), seed, regression=False, **kw)
    yc, tc, yt, tt = Y[i_cal], T[i_cal], Y[i_te], T[i_te]
    per_branch = {}
    for w, mu in ((0, mu0), (1, mu1)):
        cb, tb = tc == w, tt == w
        per_branch[f'err05_t{w}'] = ((mu[i_cal][cb] > 0.5) != yc[cb]).mean()
        events = int(yt[tb].sum())
        per_branch[f'auc_t{w}'] = (roc_auc_score(yt[tb], mu[i_te][tb])
                                   if min(events, tb.sum() - events) >= 30 else np.nan)
    base = dict(n_cal=len(i_cal), n_test=len(i_te), e_value=0.85, mu_setting=mu_setting, **info, **per_branch)
    ite = ITE[i_te]
    lib = lib_calibrate(Y, T, mu0, mu1, e, i_cal)
    drs = [('DR', *dr_from_mu(X, Y, T, ITE, e, mu0, mu1, i_tau, i_cal, i_te, seed))]
    if mu_setting == 'oracle':
        drs.append(('DR-oracle-tau', *dr_from_mu(X, Y, T, ITE, e, mu0, mu1, i_tau, i_cal, i_te, seed,
                                                 tau_pred=d['p1'] - d['p0'])))
    rows = []
    for a in ALPHAS:
        cl = cliff_metrics(yc, tc, a)
        lo, hi, c0, c1 = lib_intervals(lib, mu0, mu1, e, i_te, a)
        m = interval_metrics(lo, hi, True, (ite >= lo) & (ite <= hi), ite)
        if mu_setting == 'constant':
            assert m['share_excl0'] == 0, 'constant mu: LIB excluded 0'
        rows.append(dict(base, method='LIB', alpha=a, nominal=1 - a, **cl, **branch_metrics(c0, c1, True), **m))
        for name, dr, aux in drs:
            r = dr.loc[dr.alpha == a].iloc[0]
            q, tau_te = r['half-width'], aux['tau_te']
            m = interval_metrics(tau_te - q, tau_te + q, True, np.abs(ite - tau_te) <= q, ite)
            rows.append(dict(base, method=name, alpha=a, nominal=1 - a, qhat=q,
                             pseudo_cov=r['pseudo coverage'], **cl, **m))
    return rows, None


def run_e2():
    chain = criteo_chain(criteo_sample())
    cells = e2_cells(CFG['smoke'])
    done = done_blocks('e2.csv')
    e2_seeds = list(seeds())
    for seed in e2_seeds:  # the list is cut in place after the first seed
        for cell in cells:
            d, info = e2_data(chain, cell)
            for mu_setting in MU_SETTINGS:
                key = block_key('e2', 'criteo_synthetic', 'y', variant=mu_setting, cell_id=cell['cell_id'], seed=seed)
                run_block('e2.csv', key, lambda: e2_block(d, info, mu_setting, seed), done)
        if seed == SEED:
            # Stored block times, not the wall clock of this pass: a resume skips these blocks in seconds.
            sec = pd.read_csv(out_path('e2.csv'), usecols=KEY + ['seconds', 'code_version'])
            sec = sec[(sec.seed == SEED) & (sec.code_version == CODE_VERSION)].drop_duplicates(KEY).seconds.sum()
            proj, left = project('E2', sec, len(SEEDS_FULL) - 1)
            if not CFG['smoke'] and proj > left:
                del e2_seeds[3:]
                print('[projection] E2 cut to three seeds')
            run_state(e2_seeds=e2_seeds, e2_projection_s=proj, e2_budget_left_s=left)


# ---------------------------------------------------------------- driver

def measure_n_jobs():
    """Phase 1 start: one fit on 70k rows (Variant B D_phi) at n_jobs 1 and 4; keep the faster."""
    d = criteo_chain(criteo_sample())['B']
    i_phi = split_35(len(d['Y']), SEED)[0]
    times = {}
    for nj in (1, 4):
        t0 = time.time()
        LGBMClassifier(**dict(LGBM_PARAMS, n_jobs=nj)).fit(d['X'][i_phi], d['Y'][i_phi])
        times[nj] = time.time() - t0
    best = min(times, key=times.get)
    out_path('timing.json').write_text(json.dumps(dict(rows=len(i_phi), seconds=times, n_jobs=best), indent=1))
    print(f'n_jobs timing on {len(i_phi)} rows: {times} -> n_jobs={best}')
    return best


def run_e0():
    import tutorial_ite
    marker = out_path('e0_output.txt')
    if marker.exists() and marker.read_text().startswith(f'code_version: {CODE_VERSION}\n'):
        print('  skip (done): E0')
        return
    check_time()
    try:
        tutorial_ite.run(CFG['out'], CFG['smoke'], CFG['n_jobs'])
    except Exception as ex:
        log_error(block_key('e0', 'hillstrom+criteo', '-'), ex)


def safe_build(make_report):
    """The report is read-only output: a bug in it must not stop the computation."""
    try:
        make_report.build(CFG['out'])
    except Exception as ex:
        log_error(block_key('report', '-', '-'), ex)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true', help='phase 1 full run')
    ap.add_argument('--smoke', action='store_true', help='phase 0 smoke run (the default)')
    ap.add_argument('--exp', default='e0,e1,e3,e2')
    ap.add_argument('--smoke-seeds', type=int, default=1, help='seeds in smoke mode, to run the multi-seed paths')
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)
    smoke = not args.full
    out = args.out or results_dir(smoke)
    configure(smoke, 2, out)
    CFG['smoke_seeds'] = args.smoke_seeds
    state0 = json.loads(out_path('run_state.json').read_text()) if out_path('run_state.json').exists() else {}
    # the 5.5 h budget counts from the first start of a full run, not from every resume
    CFG['t0'] = state0.get('first_start_epoch', time.time()) if not smoke else time.time()
    preflight = json.loads(out_path('preflight.json').read_text())
    assert preflight['versions_ok'], 'preflight: package versions do not match'
    pd.DataFrame(columns=ERROR_COLUMNS).to_csv(out_path('errors.csv'), index=False)  # errors of this run
    import make_report
    if smoke:
        out_path('timing.json').write_text(json.dumps(dict(n_jobs=2, note='smoke: fixed'), indent=1))
    elif state0.get('mode') == 'full' and 'n_jobs' in state0:
        CFG['n_jobs'] = state0['n_jobs']  # same choice on resume
    else:
        CFG['n_jobs'] = measure_n_jobs()
    run_state(mode='smoke' if smoke else 'full', n_jobs=CFG['n_jobs'], stopped_by_budget=False,
              started=time.strftime('%Y-%m-%d %H:%M:%S'),
              first_start_epoch=CFG['t0'] if not smoke else None)
    exps = args.exp.split(',')
    try:
        for exp in ('e0', 'e1', 'e3', 'e2'):
            if exp not in exps:
                continue
            print(f'==== {exp.upper()}')
            try:
                if exp == 'e0':
                    run_e0()
                elif exp == 'e1':
                    run_e1()
                elif exp == 'e3':
                    run_e3(preflight)
                elif e1_reproduced():
                    run_e2()
                else:
                    print('E2 skipped: E1 not reproduced')
            except OutOfTime:
                raise
            except Exception as ex:  # data loading is outside run_block
                log_error(block_key(exp, '-', '-'), ex)
            safe_build(make_report)
    except OutOfTime:
        print('time budget of 5.5 h reached: no new blocks')
        run_state(stopped_by_budget=True)
        safe_build(make_report)
    print(f'total {time.time() - CFG["t0"]:.0f}s; errors: {len(pd.read_csv(out_path("errors.csv")))}')


if __name__ == '__main__':
    import ite_library_compare  # one module copy, so make_report and tutorial_ite share CFG
    ite_library_compare.main()
