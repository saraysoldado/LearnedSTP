"""
Fig. 5D-E from the shd_hidden.py results: test accuracy per network (mean of the
last 11 of 100 epochs) on forward (D) and time-reversed (E) test digits, conditions
ordered by median accuracy. Two-sided exact Wilcoxon rank-sum (Mann-Whitney U)
tests of learned STP vs the planned controls of each panel, Bonferroni-corrected
over them: D fixed STP and learned tau_syn, E no STP.

    python plot_shd.py --dir results     -> results/figures/shd.{png,svg,pdf} and shd_stats.txt
"""

import os
import glob
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

N_EP, LAST = 100, 11
GROUPS = [('stp', 'stp_h50', 'learned STP\nH 50', '#7e2f8e'),
          ('fixed', 'fixed_h200', 'fixed STP\nH 200', '#b98fc4'),
          ('nostp', 'nostp_h200', 'no STP\nH 200', '#404040'),
          ('taum', 'taum_h200', r'learned $\tau_m$' + '\nH 200', '#08953a'),
          ('tausyn2', 'tausyn2_h50', r'learned $\tau_{syn}$' + '\n2 contacts, H 50', '#dd5400')]
PLANNED = {'acc': ('fixed', 'tausyn2'), 'rev': ('nostp',)}

plt.rcParams.update({'font.family': 'Verdana', 'font.size': 8, 'axes.linewidth': 0.8,
                     'svg.fonttype': 'none', 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Verdana', 'mathtext.it': 'Verdana:italic'})


def final(results, folder, key):
    """Mean of the last LAST epochs per finished network."""
    v = [np.load(f)[key] for f in sorted(glob.glob(os.path.join(results, folder, 'seed*.npz')))]
    return np.array([np.mean(a[-LAST:]) for a in v if len(a) == N_EP])


def paper_box(ax, x, v, col, rng):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
    ax.plot([x, x], [lo, hi], color=col, lw=2.4, zorder=1, solid_capstyle='butt')
    ax.add_patch(plt.Rectangle((x - 0.36, q1), 0.72, iqr, color=col, lw=0, zorder=2))
    ax.scatter(x + rng.uniform(-0.13, 0.13, len(v)), v, s=7, color='#808080', lw=0, zorder=6)
    ax.scatter([x], [med], s=70, facecolor='white', edgecolor=col, lw=1.6, zorder=4)
    ax.scatter([x], [med], s=12, color='black', lw=0, zorder=5)


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results')
    args = ap.parse_args()
    G = {k: dict(label=l, col=c, acc=final(args.dir, f, 'test_acc'), rev=final(args.dir, f, 'test_acc_rev'))
         for k, f, l, c in GROUPS}
    order = sorted(G, key=lambda k: -np.median(G[k]['acc']))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    rng = np.random.default_rng(0)
    lines = ['SHD [700 -> H -> 20]: mean test accuracy over the last %d epochs per network' % LAST, '']
    for ax, key, ylab in zip(axes, ('acc', 'rev'), ('Test accuracy', 'Reversed test accuracy')):
        for x, k in enumerate(order):
            paper_box(ax, x, G[k][key], G[k]['col'], rng)
            lines.append('%-4s %-8s n %d  median %.3f  mean %.3f' % (key, k, len(G[k][key]),
                                                                  np.median(G[k][key]), G[k][key].mean()))
        lo = min(G[k][key].min() for k in order)
        hi = max(G[k][key].max() for k in order)
        span = hi - lo
        x_stp, ctrls = order.index('stp'), PLANNED[key]
        for j, c in enumerate(sorted(ctrls, key=lambda c: abs(order.index(c) - x_stp))):
            raw = mannwhitneyu(G['stp'][key], G[c][key], alternative='two-sided', method='exact').pvalue
            p = min(1.0, raw * len(ctrls))
            y = hi + span * (0.10 + 0.10 * j)
            ax.plot([x_stp, order.index(c)], [y, y], color='black', lw=0.7)
            ax.text((x_stp + order.index(c)) / 2, y, stars(p), ha='center', va='bottom', fontsize=6.5)
            lines.append('     STP vs %-8s exact rank-sum p = %.4f, Bonferroni x%d = %.3f %s'
                         % (c, raw, len(ctrls), p, stars(p)))
        lines.append('')
        ax.set_ylim(lo - 0.08 * span, hi + span * (0.2 + 0.1 * len(ctrls)))
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([G[k]['label'] for k in order], rotation=40, ha='right',
                           rotation_mode='anchor', fontsize=6.5)
        ax.set_ylabel(ylab)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#E6E6E6', lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    out = os.path.join(args.dir, 'figures')
    os.makedirs(out, exist_ok=True)
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(os.path.join(out, 'shd.' + ext), dpi=300 if ext == 'png' else None, bbox_inches='tight')
    with open(os.path.join(out, 'shd_stats.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
