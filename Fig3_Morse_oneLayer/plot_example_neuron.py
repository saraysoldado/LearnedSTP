"""
Fig. 3C-D: output neuron M of the learned-STP network seed 49.

    C  voltage (grey scale, 0 to threshold 1) and spikes of neuron M for each of
       the 26 letters
    D  voltage of neurons M (red) and Z (grey) while letter M is presented

The trained network is rebuilt from its saved parameters and tested once more;
the torch random generator is first advanced to its end-of-training state, so
the membrane noise, and hence every spike, is that of the stored final test.
The network is updated at input events only; between events the voltage decays
with tau_mem and after a spike it is reset to 0, which is how it is drawn here.

    python plot_example_neuron.py --dir results [--seed 49 --unit M --other Z]
"""

import os
import string
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from train_morse_onelayer import make_hp, task, STPModel, event_times

LETTERS = string.ascii_uppercase
MM = 1 / 25.4
plt.rcParams.update({'font.family': 'Verdana', 'font.size': 7,
                     'axes.linewidth': 0.6, 'svg.fonttype': 'none'})


def run(results, seed):
    """Final test of the saved stp network: stimulus, event times, voltages, spikes."""
    torch.set_num_threads(1)
    z = np.load(os.path.join(results, 'stp', 'seed%d.npz' % seed))
    hp = make_hp('stp')
    fnn = STPModel(hp)
    with torch.no_grad():
        for i, layer in enumerate(fnn.h):
            for name in ('w', 'tau_d', 'tau_f', 'U'):
                getattr(layer, name).copy_(torch.from_numpy(z['final_h%d_%s' % (i, name)]))
    stim, _ = task.generate_MorseCode()
    t_ev, inputs = event_times(stim)
    torch.manual_seed(seed)
    for _ in range(int(z['n_trials'])):                 # one noise draw per training epoch
        torch.normal(0, 1.0, size=(26, len(t_ev), 26))
    with torch.no_grad():
        out, layers = fnn(inputs, t_ev)
    assert task.performance(out) == float(z['final_perf']), 'replay does not match the stored test'
    return t_ev.numpy() * hp['dt'], layers[0]['V'].numpy(), out.numpy(), float(hp['tau_mem'])


def voltage(v_ev, s_ev, t_ev, tau_mem, t):
    """Event-time voltage of one unit -> voltage at times t (ms)."""
    v = np.zeros_like(t, dtype=float)
    for j, te in enumerate(t_ev):
        m = (t >= te) & (t < (t_ev[j + 1] if j + 1 < len(t_ev) else np.inf))
        v[m] = (0.0 if s_ev[j] > 0 else v_ev[j]) * np.exp(-(t[m] - te) / tau_mem)
        v[t == te] = v_ev[j]
    return v


def panel_C(t_ev, V, S, tau_mem, k):
    t = np.arange(0, task.NB_STEPS * task.DT, task.DT)
    vg = np.array([voltage(V[b, :, k], S[b, :, k], t_ev, tau_mem, t) for b in range(26)])
    sg = np.zeros_like(vg)
    for b in range(26):
        sg[b, (t_ev[S[b, :, k] > 0] // task.DT).astype(int)] = 1
    fig, axes = plt.subplots(1, 2, figsize=(84 * MM, 30 * MM), sharey=True)
    ext = (0, t[-1] + task.DT, 25.5, -0.5)
    for ax, img, lab in zip(axes, (vg, sg), ('voltage', 'spikes')):
        ax.imshow(img, cmap='gray', vmin=0, vmax=1, aspect='auto', interpolation='nearest', extent=ext)
        ax.text(0.98, 0.97, lab, transform=ax.transAxes, ha='right', va='top', color='white', fontsize=6.5)
        ax.set_xticks([0, 1000])
        ax.tick_params(length=2, pad=1.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_yticks([0, k, 25])
    axes[0].set_yticklabels(['A', LETTERS[k], 'Z'], fontsize=6)
    axes[1].tick_params(axis='y', left=False)
    axes[0].set_ylabel('Stimulus')
    fig.supxlabel('Time (ms)', fontsize=7, y=0.02)
    fig.suptitle('Output Neuron %s' % LETTERS[k], fontsize=7, y=0.98)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    return fig


def panel_D(t_ev, V, S, tau_mem, units, letter, tmax=650):
    t = np.arange(0, tmax + 1, 1.0)
    fig, axes = plt.subplots(1, len(units), figsize=(84 * MM, 26 * MM), sharey=True)
    for ax, u in zip(axes, units):
        col = '#d62728' if u == letter else '#555555'
        ax.axhline(1.0, color='#999999', lw=0.6, ls='--')
        ax.plot(t, voltage(V[letter, :, u], S[letter, :, u], t_ev, tau_mem, t), color=col,
                lw=1.1 if u == letter else 0.9)
        for ts in t_ev[S[letter, :, u] > 0]:
            ax.plot([ts, ts], [1.0, 1.45], color=col, lw=1.1)
        ax.text(0.02, 0.95, 'Neuron %s' % LETTERS[u], transform=ax.transAxes, ha='left', va='top',
                color=col, fontsize=6.5, fontweight='bold' if u == letter else 'normal')
        ax.set_xlim(0, tmax)
        ax.set_ylim(-0.05, 1.5)
        ax.set_yticks([0, 1])
        ax.set_xticks(np.arange(0, tmax + 1, 200))
        ax.tick_params(length=2, pad=1.5)
        ax.spines[['top', 'right']].set_visible(False)
    fig.supxlabel('Time (ms)', fontsize=7, y=0.02)
    fig.supylabel('Voltage', fontsize=7, x=0.01)
    fig.suptitle('Letter %s presented' % LETTERS[letter], fontsize=7, y=0.99)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='results')
    ap.add_argument('--seed', type=int, default=49)
    ap.add_argument('--unit', default='M')
    ap.add_argument('--other', default='Z')
    args = ap.parse_args()
    k, o = LETTERS.index(args.unit.upper()), LETTERS.index(args.other.upper())
    t_ev, V, S, tau_mem = run(args.dir, args.seed)
    out = os.path.join(args.dir, 'figures')
    os.makedirs(out, exist_ok=True)
    for name, fig in (('panelC', panel_C(t_ev, V, S, tau_mem, k)),
                      ('panelD', panel_D(t_ev, V, S, tau_mem, [k, o], k))):
        for ext in ('svg', 'png'):
            fig.savefig(os.path.join(out, '%s.%s' % (name, ext)), dpi=300 if ext == 'png' else None)
        print('saved', os.path.join(out, name + '.png'))


if __name__ == '__main__':
    main()
