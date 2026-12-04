"""
Fig. 2E-F from the train_stxor.py results (intervals 100, 200, 400 ms).

    E  scores.{png,svg}       final score per network and condition, one panel per
                              interval (the paper shows 200 ms); two-sided Wilcoxon
                              rank-sum, learned STP vs each control, Bonferroni x4
    F  stp_params.{png,svg}   learned U, tau_D, tau_F of the solved STP networks
                              (dashed: initial distribution) and the paired-pulse
                              ratio at the trained interval; Kruskal-Wallis across
                              intervals, post hoc Mann-Whitney U (Bonferroni x3),
                              one value per network (stats_stp_params.txt)

    python plot_stxor.py --dir results     -> results/figures/
"""

import os
import argparse
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.stats import kruskal, mannwhitneyu, ranksums

INTERVALS = (100, 200, 400)
CONDS = ['stp', 'taum', 'tausyn', 'tausyn2', 'w_only']
NAMES = {'stp': 'learned STP', 'taum': r'learned $\tau_m$',
         'tausyn': r'learned $\tau_{syn}$' + '\n1 contact',
         'tausyn2': r'learned $\tau_{syn}$' + '\n2 contacts', 'w_only': 'w only'}
COL = {'stp': '#7e2f8e', 'taum': '#08953a', 'tausyn': '#f0a35e',
       'tausyn2': '#dd5400', 'w_only': '#404040'}
ICOL = {100: '#b2d78a', 200: '#67c8cf', 400: '#818ac3'}
INIT = {'U': (0.3, 0.075), 'tau_d': (100.0, 25.0), 'tau_f': (100.0, 25.0)}   # normal (mean, SD)
LAYERS = {'h0': 'In1-2 $\\rightarrow$ H1\n(input synapses)', 'h1': 'H1 $\\rightarrow$ Out'}

plt.rcParams.update({'font.family': 'Verdana', 'font.size': 8, 'axes.linewidth': 0.8,
                     'svg.fonttype': 'none', 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Verdana', 'mathtext.it': 'Verdana:italic'})


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E6E6E6', lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(out, name + '.' + ext), dpi=200 if ext == 'png' else None,
                    bbox_inches='tight')
    print('saved', os.path.join(out, name + '.png'))


def paper_box(ax, x, v, col, rng, min_h=0.0, jit_x=0.13, jit_y=0.0):
    """Filled IQR box, 1.5 IQR whisker, white median disc with black centre, grey
    networks on top (jittered for display only). A collapsed IQR is drawn with
    height min_h."""
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
    ax.plot([x, x], [lo, hi], color=col, lw=2.4, zorder=1, solid_capstyle='butt')
    h = max(iqr, min_h)
    y0 = q1 if iqr >= h else (q1 + q3 - h) / 2
    ax.add_patch(plt.Rectangle((x - 0.36, y0), 0.72, h, color=col, lw=0, zorder=2))
    ax.scatter(x + rng.uniform(-jit_x, jit_x, len(v)), v + rng.uniform(-jit_y, jit_y, len(v)),
               s=6 if jit_y else 4, color='#808080', alpha=0.8, lw=0, zorder=6)
    ax.scatter([x], [med], s=260, facecolor='white', edgecolor=col, lw=2.4, zorder=4)
    ax.scatter([x], [med], s=40, color='black', lw=0, zorder=5)


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def fmt_p(p):
    if p >= 0.001:
        return '%.3f' % p
    m, e = ('%.1e' % p).split('e')
    return r'$%s \times 10^{%d}$' % (m, int(e))


def fig_scores(R, out):
    fig, axes = plt.subplots(1, len(R), figsize=(3.7 * len(R), 3.8), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    ctrls = CONDS[1:]
    lines = ['stXOR final scores: two-sided Wilcoxon rank-sum, learned STP vs each control, '
             'Bonferroni x%d' % len(ctrls), '']
    for ax, I in zip(axes[0], R):
        vals = {c: np.array([r['final_perf'] for r in R[I] if r['cond'] == c]) for c in CONDS}
        for i, c in enumerate(CONDS):
            paper_box(ax, i, vals[c], COL[c], rng, min_h=0.035, jit_x=0.3, jit_y=0.015)
            ax.text(i, 1.08, '%d/%d' % ((vals[c] == 1).sum(), len(vals[c])), ha='center',
                    va='bottom', fontsize=6.5, color=COL[c])
        for k, c in enumerate(ctrls):
            p = min(1.0, ranksums(vals['stp'], vals[c]).pvalue * len(ctrls))
            y, j = 1.19 + 0.075 * k, CONDS.index(c)
            ax.plot([0.08, j - 0.08], [y, y], color='black', lw=0.7, clip_on=False)
            ax.text(j / 2, y + 0.003, stars(p), ha='center', va='bottom', fontsize=7, clip_on=False)
            lines.append('%4d ms  STP vs %-8s  median %.3g vs %.3g   p (Bonf.) = %.2e  %s'
                         % (I, c, np.median(vals['stp']), np.median(vals[c]), p, stars(p)))
        ax.set_xticks(range(len(CONDS)))
        ax.set_xticklabels([NAMES[c] for c in CONDS], rotation=35, ha='right',
                           rotation_mode='anchor', fontsize=7)
        ax.set_title('$\\Delta t$ = %d ms' % I, fontsize=9, pad=52)
        ax.set_xlim(-0.55, len(CONDS) - 0.45)
        ax.set_ylim(0, 1.12)
        ax.spines['left'].set_bounds(0, 1)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_yticklabels(['0', '.25', '.5', '.75', '1'])
        style(ax)
    axes[0, 0].set_ylabel('Final Performance\n(fraction of 4 trials)', fontsize=9)
    fig.tight_layout()
    save(fig, out, 'scores')
    with open(os.path.join(out, 'stats_scores.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def ppr(U, td, tf, I):
    """Second/first spike efficacy at interval I."""
    u2 = U + U * (1 - U) * np.exp(-I / tf)
    x2 = 1 - U * np.exp(-I / td)
    return (u2 / U) * x2


def kde(v, x, lo, hi):
    """Gaussian KDE (Scott bandwidth, at least 1% of the axis range), reflected at
    the training clip bounds lo, hi."""
    v = np.asarray(v, float).ravel()
    bw = max(1.06 * v.std() * len(v) ** -0.2, 0.01 * (x[-1] - x[0]))
    k = lambda c: np.exp(-0.5 * ((x[:, None] - c[None, :]) / bw) ** 2).sum(1)
    y = (k(v) + k(2 * lo - v) + k(2 * hi - v)) / (len(v) * bw * np.sqrt(2 * np.pi))
    return np.where((x >= lo) & (x <= hi), y, 0.0)


def solved_stp(R, I):
    return [r for r in R[I] if r['cond'] == 'stp' and r['final_perf'] == 1]


def per_network(R, I, layer, p):
    out = []
    for r in solved_stp(R, I):
        P = r['params']
        v = (ppr(P[layer + '_U'], P[layer + '_tau_d'], P[layer + '_tau_f'], I)
             if p == 'ppr' else P['%s_%s' % (layer, p)])
        out.append(np.mean(v))
    return np.array(out)


def stp_stats(R, out):
    """Kruskal-Wallis across intervals and post hoc Mann-Whitney U; returns {(layer, p): KW p}."""
    lines = ['Learned STP in solved networks: Kruskal-Wallis across intervals, post hoc two-sided '
             'Mann-Whitney U (Bonferroni x3); one value per network (input synapses averaged)', '']
    kw_p = {}
    for layer in LAYERS:
        for p in ('U', 'tau_d', 'tau_f', 'ppr'):
            g = {I: per_network(R, I, layer, p) for I in R}
            H, pk = kruskal(*g.values())
            kw_p[(layer, p)] = pk
            post = ', '.join('%d vs %d p = %.2e' % (a, b, min(1.0, 3 * mannwhitneyu(
                g[a], g[b], alternative='two-sided').pvalue)) for a, b in combinations(R, 2))
            lines.append('%-3s %-6s n %s  medians %s  KW H = %.2f, p = %.2e;  %s' % (
                layer, p, '/'.join(str(len(v)) for v in g.values()),
                '/'.join('%.3g' % np.median(v) for v in g.values()), H, pk, post))
    with open(os.path.join(out, 'stats_stp_params.txt'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return kw_p


def fig_stp(R, kw_p, out):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
    specs = [('U', (0.05, 0.95), (0, 1)), ('tau_d', (5, 1000), (0, 500)),
             ('tau_f', (5, 1000), (0, 500))]
    for r_i, (layer, rlab) in enumerate(LAYERS.items()):
        for c_i, (p, (lo, hi), xr) in enumerate(specs):
            ax = axes[r_i, c_i]
            x = np.linspace(*xr, 800)
            curves = {I: kde(np.concatenate([r['params']['%s_%s' % (layer, p)].ravel()
                                             for r in solved_stp(R, I)]), x, lo, hi) for I in R}
            m, sd = INIT[p]
            y0 = np.exp(-0.5 * ((x - m) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
            for I, y in curves.items():
                ax.plot(x, y, color=ICOL[I], lw=1.5, label='%d ms (n=%d)' % (I, len(solved_stp(R, I))))
                ax.fill_between(x, y, color=ICOL[I], alpha=0.15, lw=0)
            ax.plot(x, y0, color='#888', ls='--', lw=1.1, label='initial')
            top = max(y.max() for y in [y0, *curves.values()])
            e = 10 ** np.floor(np.log10(0.45 * top))
            d = min(k * e for k in (1, 1.5, 2, 2.5, 3, 4, 5, 10) if k * e >= 0.45 * top)
            ax.set_xlim(*xr)
            ax.set_ylim(0, max(top, 2 * d) * 1.05)
            ax.set_yticks([0, d, 2 * d])
            ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlabel({'U': 'U', 'tau_d': r'$\tau_D$ (ms)', 'tau_f': r'$\tau_F$ (ms)'}[p])
            ax.set_title('KW p = ' + fmt_p(kw_p[(layer, p)]), loc='right', fontsize=6.5, color='#555')
            if c_i == 0:
                ax.set_ylabel('probability density', fontsize=7)
                ax.text(-0.42, 0.5, rlab, transform=ax.transAxes, rotation=90,
                        ha='center', va='center', fontsize=8)
        ax = axes[r_i, 3]
        for k, I in enumerate(R):
            v = np.concatenate([ppr(r['params'][layer + '_U'], r['params'][layer + '_tau_d'],
                                    r['params'][layer + '_tau_f'], I).ravel() for r in solved_stp(R, I)])
            paper_box(ax, k, v, ICOL[I], np.random.default_rng(k))
            ax.text(k, 1.03, '%.2f' % np.median(v), ha='center', fontsize=7, color=ICOL[I],
                    transform=ax.get_xaxis_transform())
        ax.set_title('KW p = ' + fmt_p(kw_p[(layer, 'ppr')]), loc='right', fontsize=6.5,
                     color='#555', pad=14)
        ax.axhline(1, color='#555', lw=0.7, ls=':')
        ax.set_xticks(range(len(R)))
        ax.set_xticklabels(['%d ms' % I for I in R])
        ax.set_ylabel('paired-pulse ratio\nat the interval')
        ax.set_xlim(-0.6, len(R) - 0.4)
        style(ax)
    axes[0, 0].legend(fontsize=7, frameon=False, title='interval', title_fontsize=7)
    fig.tight_layout()
    save(fig, out, 'stp_params')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results')
    args = ap.parse_args()
    R = {I: list(np.load(os.path.join(args.dir, 'results_stxor_I%d.npz' % I),
                         allow_pickle=True)['results']) for I in INTERVALS}
    out = os.path.join(args.dir, 'figures')
    fig_scores(R, out)
    fig_stp(R, stp_stats(R, out), out)


if __name__ == '__main__':
    main()
