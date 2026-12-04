"""
Fig. 5B-C: a test digit ("seven", English) presented forward (upper row) and
time-reversed (lower row) to a trained learned-STP network (B, test sample 2249)
and a no-STP network (C, test sample 2221): input spikes, hidden voltages,
hidden spikes, output voltages and the output voltage summed over time (the
class scores; the largest is boxed). Channels and neurons run top to bottom; the
input colour scale saturates at the 99th percentile of the bins; the hidden panels
show the last 50 hidden neurons (as in the paper; networks with more hidden units
are also plotted with all of them, example_<network>_all), and hidden spikes are
smoothed with a causal exponential (2 time steps).

    python plot_example.py --dir results [--seed 20]
    -> results/figures/example_<network>[_all].{png,svg}
"""

import os
import argparse

import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.signal import convolve2d

import shd_hidden as S

N_SHOW = 50                                                       # hidden neurons shown
NETS = {'stp': ('stp_h50', 50, 'Learned STP', 2249), 'nostp': ('nostp_h200', 200, 'No STP', 2221)}

plt.rcParams.update({'font.family': 'Verdana', 'font.size': 7, 'svg.fonttype': 'none'})


def voltage_cmap(n=256, core=20):
    """matplotlib's 'vanimo' with a smooth black band around zero."""
    colors = plt.get_cmap('vanimo')(np.linspace(0, 1, n))
    c = n // 2
    for i in range(core):
        colors[c - core + i, :3] *= 1 - (i + 1) / core
        colors[c + i, :3] *= (i + 1) / core
    colors[c, :3] = 0
    return mcolors.ListedColormap(colors)


def smooth(raster, width=2):
    """Convolve each row of a spike raster with a causal exponential (width in steps)."""
    span = 8 * width
    kernel = np.zeros(2 * span + 1)
    kernel[span:] = np.exp(-np.arange(span + 1) / width)
    return convolve2d(raster, (kernel / kernel.sum())[None, :], mode='same')


def load(results, net, seed):
    folder, H, _, _ = NETS[net]
    z = np.load(os.path.join(results, folder, 'seed%d.npz' % seed))
    model = S.Net(net, H, seed)
    with torch.no_grad():
        for k in model.p:
            model.p[k].copy_(torch.tensor(z['final_' + k]))
    return model


def panel(axes, model, x, cmap, n_show):
    """One row: input, hidden V, hidden spikes, output V, summed output V."""
    with torch.no_grad():
        acc, spk, mem, out = model.run(x, record=True)
    T = S.NB_STEPS * S.DT * 1e3
    for ax, data, kind in zip(axes[:4], (x[0], mem[0], spk[0], out[0]), ('in', 'v', 'spk', 'v')):
        data = data.cpu().numpy().T
        if data.shape[0] == mem.shape[2]:
            data = data[-n_show:]
        ext = (0, T, data.shape[0], 0)
        if kind == 'in':
            ax.imshow(data, cmap='gray', aspect='auto', interpolation='none', extent=ext,
                      vmin=0, vmax=max(np.percentile(data, 99), 1e-6))
        elif kind == 'spk':
            ax.imshow(smooth(data), cmap='gray', aspect='auto', interpolation='none', extent=ext)
        else:
            im = ax.imshow(data, cmap=cmap, aspect='auto', interpolation='none', extent=ext,
                           norm=mcolors.TwoSlopeNorm(vmin=min(data.min(), -1e-6), vcenter=0,
                                                     vmax=max(data.max(), 1e-6)))
            plt.colorbar(im, ax=ax, ticks=[data.min(), 0, data.max()], format='%.1f', pad=0.02)
        ax.set_xticks([0, T])
        ax.set_yticks([0, data.shape[0]])
    score = acc[0].cpu().numpy()[:, None]
    axes[4].imshow(score, cmap=cmap, aspect='auto', interpolation='none',
                   vmin=score.min(), vmax=score.max())
    k = int(score.argmax())
    axes[4].add_patch(plt.Rectangle((-0.5, k - 0.5), 1, 1, fill=False, edgecolor='red', lw=1))
    axes[4].text(0.7, k, "'%d'" % k, va='center', fontsize=7)
    axes[4].set_xticks([])
    axes[4].set_yticks([])
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results')
    ap.add_argument('--seed', type=int, default=20)
    args = ap.parse_args()
    te = h5py.File(os.path.join(S.DATA, 'shd_test.h5'), 'r')
    cmap = voltage_cmap()
    out = os.path.join(args.dir, 'figures')
    os.makedirs(out, exist_ok=True)
    for net in NETS:
        sample = NETS[net][3]
        t = np.digitize(te['spikes']['times'][sample], np.linspace(0, S.MAX_TIME, num=S.NB_STEPS))
        u = te['spikes']['units'][sample]
        x = torch.zeros(S.NB_STEPS, S.NB_IN, device=S.DEV)        # binned as in shd_hidden.batches
        x.index_put_((torch.tensor(t, device=S.DEV), torch.tensor(u, device=S.DEV, dtype=torch.long)),
                     torch.ones(len(t), device=S.DEV), accumulate=True)
        x = x.expand(S.BATCH, -1, -1).contiguous()                 # the network runs on full batches
        label = int(te['labels'][sample])
        model = load(args.dir, net, args.seed)
        for n_show, suffix in ((N_SHOW, ''), (NETS[net][1], '_all')):
            if suffix and n_show <= N_SHOW:
                continue
            plot(model, x, label, net, n_show, suffix, cmap, out)


def plot(model, x, label, net, n_show, suffix, cmap, out):
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6),
                             gridspec_kw={'width_ratios': [1, 1.2, 1, 1.2, 0.15]})
    for r, (xr, lab) in enumerate(((x, 'In: seven'), (torch.flip(x, dims=[1]), 'In: reversed seven'))):
        k = panel(axes[r], model, xr, cmap, n_show)
        axes[r, 0].set_title(lab, fontsize=7)
        if not suffix:
            print('%s %s -> class %d (label %d)' % (NETS[net][2], lab, k, label))
    for ax, t in zip(axes[0, 1:], ('Hidden voltage', 'Hidden spikes', 'Output voltage', r'max($\Sigma$v)')):
        ax.set_title(t, fontsize=7)
    axes[1, 2].set_xlabel('Time (ms)')
    fig.suptitle('%s (%d of %d hidden neurons shown)' % (NETS[net][2], n_show, NETS[net][1]), fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join(out, 'example_%s%s.%s' % (net, suffix, ext)),
                    dpi=300 if ext == 'png' else None)
    plt.close(fig)
    print('saved', os.path.join(out, 'example_%s%s.png' % (net, suffix)))


if __name__ == '__main__':
    main()
