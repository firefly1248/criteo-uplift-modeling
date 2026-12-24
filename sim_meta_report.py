"""Summary of sim_meta.csv: pooled counts, repeat-clustered bootstrap, paired contrasts against the T-learner.

    .venv-ite/bin/python sim_meta_report.py [--smoke]

Two views, both pooled over repeats; the 95% CI resamples repeats, jointly for all learners in a cell, so the
contrasts against T are paired.
  size matched  wrong share among the top 1, 2, 5, 10% of test accounts by each learner's own centre. Same number
                selected for everyone; 'orc' is the same for the top accounts by true p_pos.
  fixed alpha   the rule lower bound > 0 at one alpha. Selected counts differ across learners, so read it with the
                size-matched view. 'vs_alpha' compares the pooled wrong share with alpha / 2 (a convention, not a
                guarantee: the formal bound is alpha / share selected): above, below, open, or n/e when fewer than
                MIN_SEL accounts or MIN_REPS repeats with a selection (an empty selection is no decision, not 0%).
wrong = realized ITE <= 0; neg = realized ITE < 0 (the rest are exact zeros, accounts at the credit limit);
exp = expected wrong share from the known truth.
"""
import sys

import numpy as np
import pandas as pd

import ite_library_compare as ilc

SMOKE = '--smoke' in sys.argv
MIN_SEL, MIN_REPS, B = 30, 10, 1000
FRACS = (1, 2, 5, 10)
ORDER = ['ORACLE', 'DR_split', 'DR_cf', 'T', 'X', 'S', 'CFDML', 'ATE', 'LIB', 'LIB_full']
BASE = 'T'
suffix = '_smoke' if SMOKE else ''
df = pd.read_csv(ilc.ROOT / 'results' / 'ite' / f'sim_meta{suffix}.csv')
for f in FRACS:
    df[f'top{f}_k'] = np.round(f / 100 * df.n_test)
rng = np.random.default_rng(0)


def cell(g, num, den):
    """Pooled ratio sum(num)/sum(den) per learner with a repeat bootstrap, and the paired difference to BASE."""
    reps = np.sort(g.rep.unique())
    idx = rng.integers(len(reps), size=(B, len(reps)))
    A, D = {}, {}
    for learner, h in g.groupby('learner'):
        h = h.set_index('rep').loc[reps]
        A[learner], D[learner] = h[num].to_numpy(float), h[den].to_numpy(float)

    def boot(learner):
        d = D[learner][idx].sum(1)
        return A[learner][idx].sum(1) / np.where(d == 0, np.nan, d)

    base = boot(BASE) if BASE in A else None
    out = {}
    for learner in A:
        b, d = boot(learner), D[learner].sum()
        r = dict(point=A[learner].sum() / d if d else np.nan, lo=np.nanquantile(b, .025) if d else np.nan,
                 hi=np.nanquantile(b, .975) if d else np.nan)
        if base is not None and learner != BASE and d:
            diff = b - base
            r.update(vs_T=r['point'] - A[BASE].sum() / D[BASE].sum(), vs_T_lo=np.nanquantile(diff, .025),
                     vs_T_hi=np.nanquantile(diff, .975))
        out[learner] = r
    return out


size_rows, alpha_rows = [], []
for (scale, cfg, n), g in df.groupby(['scale', 'cfg', 'n']):
    g1 = g[g.alpha == g.alpha.min()]  # top-m columns do not depend on alpha
    for f in FRACS:
        for learner, r in cell(g1[~g1.learner.isin(['LIB', 'LIB_full'])], f'top{f}_wrong', f'top{f}_k').items():
            h = g1[g1.learner == learner]
            size_rows.append(dict(scale=scale, cfg=cfg, n=n, top=f, learner=learner, reps=len(h), wrong=r['point'],
                                  lo=r['lo'], hi=r['hi'], vs_T=r.get('vs_T'), vs_T_lo=r.get('vs_T_lo'),
                                  vs_T_hi=r.get('vs_T_hi'), neg=h[f'top{f}_neg'].sum() / h[f'top{f}_k'].sum(),
                                  orc=h[f'top{f}_orc'].sum() / h[f'top{f}_k'].sum()))
    for a, ga in g.groupby('alpha'):
        stats = cell(ga, 'n_wrong', 'n_sel')
        for learner, r in stats.items():
            h = ga[ga.learner == learner]
            ns = int(h.n_sel.sum())
            ok = ns >= MIN_SEL and (h.n_sel > 0).sum() >= MIN_REPS
            alpha_rows.append(dict(
                scale=scale, cfg=cfg, n=n, alpha=a, learner=learner, reps=len(h), share_sel=ns / h.n_test.sum(),
                reps_with_sel=(h.n_sel > 0).mean(), n_sel=ns, wrong=r['point'], lo=r['lo'], hi=r['hi'],
                vs_T=r.get('vs_T'), vs_T_lo=r.get('vs_T_lo'), vs_T_hi=r.get('vs_T_hi'),
                neg=h.n_neg.sum() / ns if ns else np.nan, orc=h.orc_wrong.sum() / ns if ns else np.nan,
                exp=h.exp_wrong.sum() / ns if ns else np.nan, cover=h.n_cov.sum() / h.n_test.sum(),
                q=h.q.median(), spread=h.spread.median(), rmse=h.rmse.median(),
                vs_alpha='n/e' if not ok else 'above' if r['lo'] > a / 2 else 'below' if r['hi'] < a / 2 else 'open'))

size, fixed = pd.DataFrame(size_rows), pd.DataFrame(alpha_rows)
size.to_csv(ilc.ROOT / 'results' / 'ite' / f'sim_meta_size_matched{suffix}.csv', index=False)
fixed.to_csv(ilc.ROOT / 'results' / 'ite' / f'sim_meta_fixed_alpha{suffix}.csv', index=False)

pd.set_option('display.width', 250, 'display.max_rows', 1000)
rank = {l: i for i, l in enumerate(ORDER)}
for cfg in ('copied', 'reg'):  # the primary regressor prints last
    for scale in ('raw', 'rel'):
        print(f'\n== size matched: regressor {cfg}, scale {scale}; wrong share among the top m% by own centre')
        s = size[(size.cfg == cfg) & (size.scale == scale) & size.top.isin((2, 5))].copy()
        s['o'] = s.learner.map(rank)
        print(s.sort_values(['n', 'top', 'o'])[['n', 'top', 'learner', 'reps', 'wrong', 'lo', 'hi', 'vs_T', 'vs_T_lo',
                                               'vs_T_hi', 'neg', 'orc']].round(3).to_string(index=False))
        print(f'\n== fixed alpha: regressor {cfg}, scale {scale}')
        s = fixed[(fixed.cfg == cfg) & (fixed.scale == scale) & fixed.alpha.isin((0.1, 0.2, 0.3, 0.5))].copy()
        s['o'] = s.learner.map(rank)
        print(s.sort_values(['n', 'alpha', 'o'])[['n', 'alpha', 'learner', 'share_sel', 'reps_with_sel', 'n_sel',
                                                  'wrong', 'lo', 'hi', 'vs_T', 'vs_T_lo', 'vs_T_hi', 'neg', 'orc',
                                                  'exp', 'cover', 'q', 'vs_alpha']].round(3).to_string(index=False))
