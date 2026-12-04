"""
Fig. 3E-F from the train_morse_onelayer.py results.

    E  training performance vs epochs (1000-epoch rolling mean; mean +/- SD across networks)
    F  final performance per network; two-sided Wilcoxon rank-sum, learned STP vs
       each control, Bonferroni x3

    python plot_performance.py --dir results     -> results/figures/panelE, panelF
"""

import os
import glob
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import ranksums

CONDS = [('stp', 'learned STP', '#7e2f8e'), ('taum', r'learned $\tau_m$', '#08953a'),
         ('tausyn2', r'learned $\tau_{syn}$', '#dd5400'), ('w_only', 'w only', '#404040')]
MM = 1 / 25.4
SMOOTH, DECIMATE = 1000, 250

plt.rcParams.update({'font.family': 'Verdana', 'font.size': 8, 'axes.linewidth': 0.8,
                     'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
                     'xtick.major.size': 3, 'ytick.major.size': 3, 'svg.fonttype': 'none',
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Verdana',
                     'mathtext.it': 'Verdana:italic'})


def load(results, cond):
    curves, final = [], []
    for f in sorted(glob.glob(os.path.join(results, cond, 'seed*.npz'))):
        with np.load(f) as z:
            curves.append(np.asarray(z['Performance'], float))
            final.append(float(z['final_perf']))
    return np.vstack(curves), np.array(final)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E6E6E6', lw=0.6)
    ax.set_axisbelow(True)


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def panel_E(data):
    fig, ax = plt.subplots(figsize=(93 * MM, 43 * MM))
    for name, label, col in CONDS:
        c = data[name][0]
        k = np.ones(SMOOTH) / SMOOTH
        s = np.vstack([np.convolve(r, k, mode='valid') for r in c])[:, ::DECIMATE]
        x = np.arange(SMOOTH - 1, c.shape[1])[::DECIMATE]
        m, sd = s.mean(0), s.std(0)
        ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.18, lw=0)
        ax.plot(x, m, color=col, lw=1.6, label=label)
    n = data['stp'][0].shape[1]
    ax.set_xlim(0, n)
    ax.set_ylim(0, 0.7)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_yticklabels(['0', '.2', '.4', '.6'])
    ax.set_xticks(np.arange(0, n + 1, 100000))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '%d' % (v / 1000)))
    ax.set_xlabel(r'Epochs ($\times 10^3$)')
    ax.set_ylabel('Performance', fontsize=9)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.04), ncol=len(CONDS), frameon=False,
              fontsize=6.5, handlelength=1.1, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.1)
    style(ax)
    fig.tight_layout(pad=0.3)
    return fig


def panel_F(data):
    fig, ax = plt.subplots(figsize=(88 * MM, 47 * MM))
    rng = np.random.default_rng(0)
    for i, (name, label, col) in enumerate(CONDS, start=1):
        v = data[name][1]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
        ax.plot([i, i], [lo, hi], color=col, lw=1.6, zorder=1, solid_capstyle='butt')
        ax.add_patch(plt.Rectangle((i - 0.25, q1), 0.5, max(iqr, 0.008), color=col, lw=0, zorder=2))
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=6, color='#808080', lw=0, zorder=6)
        ax.scatter([i], [med], s=200, facecolor='white', edgecolor=col, lw=2.0, zorder=4)
        ax.scatter([i], [med], s=28, color='black', lw=0, zorder=5)
    top = max(1.0, max(data[n][1].max() for n, _, _ in CONDS))
    ys = []
    for j in range(2, len(CONDS) + 1):
        p = min(1.0, ranksums(data['stp'][1], data[CONDS[j - 1][0]][1]).pvalue * (len(CONDS) - 1))
        y = top + 0.04 + 0.09 * (j - 2)
        ys.append(y)
        ax.plot([1.08, j - 0.08], [y, y], color='black', lw=0.7, clip_on=False)
        ax.text((1 + j) / 2, y + 0.004, stars(p), ha='center', va='bottom', fontsize=7, clip_on=False)
        print('rank-sum stp vs %s: p (Bonferroni x%d) = %.2g' % (CONDS[j - 1][0], len(CONDS) - 1, p))
    ax.set_xlim(0.45, len(CONDS) + 0.55)
    ax.set_ylim(0, max(ys) + 0.09)
    ax.spines['left'].set_bounds(0, 1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.set_yticklabels(['0', '.2', '.4', '.6', '.8', '1'])
    ax.set_xticks(range(1, len(CONDS) + 1))
    ax.set_xticklabels([l for _, l, _ in CONDS], rotation=20, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Final Performance', fontsize=9)
    style(ax)
    fig.tight_layout(pad=0.3)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results')
    args = ap.parse_args()
    data = {n: load(args.dir, n) for n, _, _ in CONDS}
    for n, _, _ in CONDS:
        f = data[n][1]
        print('%-8s final performance median %.3f, mean %.3f (n=%d)' % (n, np.median(f), f.mean(), len(f)))
    out = os.path.join(args.dir, 'figures')
    os.makedirs(out, exist_ok=True)
    for tag, fig in (('E', panel_E(data)), ('F', panel_F(data))):
        for ext in ('svg', 'png'):
            fig.savefig(os.path.join(out, 'panel%s.%s' % (tag, ext)), dpi=300 if ext == 'png' else None,
                        transparent=(ext == 'svg'))
        print('saved', os.path.join(out, 'panel%s.png' % tag))


if __name__ == '__main__':
    main()
