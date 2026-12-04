"""
Fig. 4D-F, H from the train_morse_hidden.py results.

    D  training performance vs epochs, learned / fixed / no STP (mean +/- SD across networks)
    E  the same for the shuffle control (STP parameters shuffled and frozen at epoch 100 000)
    F  final performance (last training epoch) per network
    H  performance on jittered stimuli (mean of the 10 jittered tests) per network

Statistics: two-sided Wilcoxon rank-sum test (normal approximation with tie and
continuity correction, as MATLAB's ranksum), n = 25 networks per condition,
Bonferroni-corrected for the number of comparisons in each panel (3 in F, 2 in H).

    python plot_morse_hidden.py --dir results     -> results/figures/
"""

import os
import glob
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

COND = {'nostp': ('no STP', '#dd5400'), 'fixed': ('fixed STP', '#08953a'),
        'stp': ('learned STP', '#7e2f8e'), 'shuffle': ('shuffled STP', '#808080')}
F_TESTS = [('stp', 'fixed'), ('stp', 'shuffle'), ('nostp', 'fixed')]
H_TESTS = [('stp', 'fixed'), ('fixed', 'nostp')]

plt.rcParams.update({'font.family': 'Verdana', 'font.size': 8, 'axes.linewidth': 0.8,
                     'svg.fonttype': 'none'})


def load(results, cond):
    runs = [np.load(f) for f in sorted(glob.glob(os.path.join(results, cond, 'seed*.npz')))]
    return {'curve': np.vstack([r['Performance'] for r in runs]),
            'final': np.array([r['Performance'][-1] for r in runs]),
            'jitter': np.array([r['jitter_perfs'].mean() for r in runs])}


def ranksum(a, b):
    return mannwhitneyu(a, b, alternative='two-sided', method='asymptotic', use_continuity=True).pvalue


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E6E6E6', lw=0.6)
    ax.set_axisbelow(True)


def curves(ax, D, conds, every=100):
    for c in conds:
        m, sd = D[c]['curve'].mean(0)[::every], D[c]['curve'].std(0)[::every]
        x = np.arange(D[c]['curve'].shape[1])[::every]
        ax.fill_between(x, m - sd, m + sd, color=COND[c][1], alpha=0.2, lw=0)
        ax.plot(x, m, color=COND[c][1], lw=1.6, label=COND[c][0])
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%d' % (v / 1000)))
    ax.set_xlabel(r'Epochs ($\times 10^3$)')
    ax.set_ylabel('Performance')
    ax.legend(frameon=False, fontsize=7, loc='lower right')
    style(ax)


def boxes(ax, D, conds, key, tests, ylabel):
    rng = np.random.default_rng(0)
    for i, c in enumerate(conds):
        v = D[c][key]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
        ax.plot([i, i], [lo, hi], color=COND[c][1], lw=1.6, solid_capstyle='butt', zorder=1)
        ax.add_patch(plt.Rectangle((i - 0.25, q1), 0.5, max(iqr, 0.008), color=COND[c][1], lw=0, zorder=2))
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=6, color='#808080', lw=0, zorder=6)
        ax.scatter([i], [med], s=150, facecolor='white', edgecolor=COND[c][1], lw=2.0, zorder=4)
        ax.scatter([i], [med], s=22, color='black', lw=0, zorder=5)
    for k, (a, b) in enumerate(tests):
        p_raw = ranksum(D[a][key], D[b][key])
        p = min(1.0, p_raw * len(tests))
        y = 1.05 + 0.08 * k
        xa, xb = conds.index(a), conds.index(b)
        ax.plot([xa, xb], [y, y], color='black', lw=0.7, clip_on=False)
        ax.text((xa + xb) / 2, y, stars(p), ha='center', va='bottom', fontsize=7, clip_on=False)
        print('%-6s %s vs %s: median %.3f vs %.3f, rank-sum p = %.2g, Bonferroni (x%d) p = %.2g'
              % (key, a, b, np.median(D[a][key]), np.median(D[b][key]), p_raw, len(tests), p))
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([COND[c][0] for c in conds], rotation=20, ha='right', rotation_mode='anchor')
    ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylim(0, 1.05 + 0.08 * len(tests))
    ax.spines['left'].set_bounds(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel(ylabel)
    style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results')
    args = ap.parse_args()
    D = {c: load(args.dir, c) for c in COND}
    panels = {'D': lambda ax: curves(ax, D, ['stp', 'fixed', 'nostp']),
              'E': lambda ax: curves(ax, D, ['shuffle']),
              'F': lambda ax: boxes(ax, D, ['nostp', 'fixed', 'stp', 'shuffle'], 'final', F_TESTS,
                                    'Final Performance'),
              'H': lambda ax: boxes(ax, D, ['nostp', 'fixed', 'stp'], 'jitter', H_TESTS,
                                    'Performance (jittered)')}
    out = os.path.join(args.dir, 'figures')
    os.makedirs(out, exist_ok=True)
    for tag, draw in panels.items():
        fig, ax = plt.subplots(figsize=(3.6, 2.4))
        draw(ax)
        fig.tight_layout()
        for ext in ('svg', 'png'):
            fig.savefig(os.path.join(out, 'panel%s.%s' % (tag, ext)), dpi=300 if ext == 'png' else None)
        print('saved', os.path.join(out, 'panel%s.png' % tag))


if __name__ == '__main__':
    main()
