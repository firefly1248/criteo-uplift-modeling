"""Figure and table numbers for the article, straight from results/ite/sim_meta_fixed_alpha.csv (reg, raw)."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

A = pd.read_csv('results/ite/sim_meta_fixed_alpha.csv')
A = A[(A.cfg == 'reg') & (A.scale == 'raw')]

# validated default slots, light surface
INK, GREY, GRID = '#191919', '#666666', '#e7e7e7'
STYLE = {'T': ('#257de0', 'T-learner (the library center)'), 'DR_split': ('#f47230', 'DR, single split'),
         'DR_cf': ('#00b894', 'DR, cross-fitted')}

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
for ax, n in zip(axes, (3000, 10000)):
    d = A[(A.n == n) & (A.vs_alpha != 'n/e')]
    for name, (col, lab) in STYLE.items():
        s = d[d.learner == name].sort_values('alpha')
        ax.plot(100 * s.share_sel, 100 * s.wrong, '-o', color=col, lw=2, ms=5, mfc=col, mec='white', mew=1, label=lab)
    s = d[d.learner == 'T'].sort_values('alpha')
    ax.plot(100 * s.share_sel, 100 * s.orc, '--', color=GREY, lw=1.6, label='best possible ranking, same number picked')
    lf = d[d.learner == 'LIB_full'].sort_values('alpha')
    ax.plot(100 * lf.share_sel, 100 * lf.wrong, 'o', color=INK, ms=8, mfc='none', mew=1.5, label='library, same data as the T-learner')
    for a in (0.1, 0.2, 0.3):
        r = s[s.alpha == a]
        if len(r):
            ax.annotate(f'alpha {a}', (100 * r.share_sel.iloc[0], 100 * r.wrong.iloc[0]), textcoords='offset points',
                        xytext=(6, -12), fontsize=8, color=GREY)
    ax.set_xscale('log')
    ax.set_xlim(0.1, 25)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2', '5', '10', '20'])
    ax.set_title(f'n = {n:,} observed accounts', loc='left', fontsize=10, color=INK)
    ax.set_xlabel('accounts picked, % of the held-out accounts (log scale)', fontsize=9, color=GREY)
    ax.grid(color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=GREY, labelsize=9)
axes[0].set_ylabel('picked accounts with realized effect <= 0, %', fontsize=9, color=GREY)
axes[0].set_ylim(0, 32)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
fig.tight_layout(rect=(0, .13, 1, 1))
os.makedirs('article', exist_ok=True)
fig.savefig('article/fig_wrong_vs_selected.png', dpi=200, facecolor='white')

# table: alpha 0.2 (alpha / 2 = 10%), reg, raw
order = ['ORACLE', 'DR_split', 'DR_cf', 'T', 'X', 'S', 'CFDML', 'LIB', 'LIB_full']
rows = []
for L in order:
    r = {'learner': L}
    for n in (1000, 3000, 10000):
        x = A[(A.n == n) & (A.alpha == .2) & (A.learner == L)].iloc[0]
        r[n] = 'n/e' if x.vs_alpha == 'n/e' else f'{100 * x.wrong:.1f} ({100 * x.share_sel:.1f})'
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))

print('\nalpha does not move the wrong share (T, wrong % (selected %)):')
for n in (1000, 3000, 10000):
    print(n, [(a, f'{100 * x.wrong:.1f} ({100 * x.share_sel:.1f})') for a in (.1, .2, .3, .5)
              for x in [A[(A.n == n) & (A.alpha == a) & (A.learner == 'T')].iloc[0]]])
print('\nstrict negatives, T and DR_cf, alpha .2:')
print(A[(A.alpha == .2) & A.learner.isin(['T', 'DR_cf', 'ORACLE'])][['n', 'learner', 'wrong', 'neg']].round(3).to_string(index=False))
print('\nmin(cover - (1 - alpha)) over all reg raw rows:', (A.cover - (1 - A.alpha)).min().round(3))
print('\nlibrary q / T q at alpha .2:')
for n in (1000, 3000, 10000):
    q = A[(A.n == n) & (A.alpha == .2)].set_index('learner').q
    print(n, round(q['LIB'] / q['T'], 2), round(q['LIB_full'] / q['T'], 2))

print('\ntable at alpha 0.1 (wrong % (selected %)), n=3000 and 10000; reps with a selection:')
for L in order:
    out = []
    for n in (3000, 10000):
        x = A[(A.n == n) & (A.alpha == .1) & (A.learner == L)].iloc[0]
        out.append('n/e' if x.vs_alpha == 'n/e' else f'{100 * x.wrong:.1f} ({100 * x.share_sel:.1f}) neg {100 * x.neg:.1f} reps {x.reps_with_sel:.2f}')
    print(L, out)
print('\nreps with a selection at alpha .2:')
for L in ('S', 'CFDML', 'LIB_full', 'LIB'):
    print(L, {n: A[(A.n == n) & (A.alpha == .2) & (A.learner == L)].reps_with_sel.iloc[0] for n in (1000, 3000, 10000)})
M = pd.read_csv('results/ite/sim_meta_size_matched.csv')
M = M[(M.cfg == 'reg') & (M.scale == 'raw') & (M.top == 2)]
print('\nsize matched top 2%:')
print(M[['n', 'learner', 'wrong', 'vs_T', 'vs_T_lo', 'vs_T_hi']].round(3).to_string(index=False))
