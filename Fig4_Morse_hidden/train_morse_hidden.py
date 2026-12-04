"""
Morse code with a hidden layer (Fig. 4): 2 inputs -> hidden layer -> 26 outputs,
same number of trainable parameters in every condition.

    stp      learned STP: w, U, tau_D, tau_F trained, 16 hidden units
    fixed    fixed STP: STP present, U, tau_D, tau_F frozen, 64 hidden units
    nostp    no STP, weights only, 64 hidden units
    shuffle  learned STP, 16 hidden units, 200 000 epochs; after epoch 100 000 the
             STP parameters of each layer are shuffled across its synapses and
             frozen, and the weights keep training (Fig. 4E)

25 networks per condition (seeds 30-54), 100 000 training epochs (one epoch = the
26 letters), Adam lr 1e-3 (time constants x500, U x0.1). After training, each
network is tested on 10 jittered versions of the task: every onset spike moved
by -1, 0 or +1 time steps (10 ms) (Fig. 4G-H). Each run is saved to
<outdir>/<condition>/seed<seed>.npz and skipped if it exists.

    python train_morse_hidden.py --conds stp,fixed,nostp,shuffle --outdir results --workers 14
"""

import os
import sys
import time
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))
import morse_task as task                                                     # noqa: E402
from stp_model import STPModel, build_optimizer, clamp, event_times, snapshot  # noqa: E402

SEEDS = range(30, 55)
N_JITTER = 10
# name: (with_STP, train STP, hidden units, training epochs, shuffle at epoch)
CONDS = {'stp':     (True,  True,  16, 100000, None),
         'fixed':   (True,  False, 64, 100000, None),
         'nostp':   (False, False, 64, 100000, None),
         'shuffle': (True,  True,  16, 200000, 100000)}


def make_hp(cond):
    with_stp, train_stp, n_hidden, _, _ = CONDS[cond]
    return {'dev': 'cpu', 'N': [n_hidden, 26], 'num_in': 2, 'batch_size': 26, 'dt': task.DT,
            'noise_sigma': 1e-5, 'tau_mem': 50, 'with_STP': with_stp, 'train_tau_d': train_stp,
            'train_tau_f': train_stp, 'train_U': train_stp, 'train_tau_mem': False,
            'stp_mean': 100, 'stp_std': 0.25, 'tau_clip': [5, 5000], 'U_clip': [0.05, 0.95],
            'w_clip': [-50, 50], 'learning_rate': 1e-3, 'lr_tau_multiplier': 500,
            'lr_U_multiplier': 0.1}


@torch.no_grad()
def shuffle_stp(fnn):
    """Shuffle U, tau_D, tau_F across the synapses of each layer and freeze them."""
    for layer in fnn.h:
        for name in ('tau_d', 'tau_f', 'U'):
            flat = getattr(layer, name).detach().flatten()
            setattr(layer, name, nn.Parameter(flat[torch.randperm(flat.numel())].view_as(
                getattr(layer, name)), requires_grad=False))


def train(cond, seed, n_trials=None, shuffle_at=None):
    torch.set_num_threads(1)
    hp = make_hp(cond)
    n_trials = n_trials or CONDS[cond][3]
    shuffle_at = CONDS[cond][4] if shuffle_at is None else shuffle_at
    stim, target = task.generate_MorseCode()
    np.random.seed(seed)
    torch.manual_seed(seed)
    t_ev, inputs = event_times(stim)
    tgt = target[:, t_ev, :]
    fnn = STPModel(hp)
    init = snapshot(fnn)
    opt = build_optimizer(fnn, hp)
    loss_fn = torch.nn.MSELoss()
    Loss = np.empty(n_trials, np.float32)
    Performance = np.empty(n_trials, np.float32)
    t0 = time.time()
    for tr in range(n_trials):
        out, _ = fnn(inputs, t_ev)
        loss = loss_fn(out, tgt) + 1e-10
        opt.zero_grad()
        loss.backward()
        opt.step()
        if tr == shuffle_at:
            shuffle_stp(fnn)
            opt = torch.optim.Adam([p for p in fnn.parameters() if p.requires_grad],
                                   lr=hp['learning_rate'])
        Loss[tr] = float(loss.detach())
        Performance[tr] = task.performance(out)
        clamp(fnn, hp)
    jitter = []
    with torch.no_grad():
        for _ in range(N_JITTER):
            t_j, inputs_j = event_times(task.jitter_channel0(stim))
            jitter.append(task.performance(fnn(inputs_j, t_j)[0]))
    res = {'condition': cond, 'seed': seed, 'n_trials': n_trials, 'Loss': Loss,
           'Performance': Performance, 'jitter_perfs': np.array(jitter),
           'elapsed_sec': time.time() - t0}
    res.update({'init_' + k: v for k, v in init.items()})
    res.update({'final_' + k: v for k, v in snapshot(fnn).items()})
    return res


def run(cond, seed, outdir):
    path = os.path.join(outdir, cond, 'seed%d.npz' % seed)
    if os.path.exists(path):
        return path + ' (exists)'
    res = train(cond, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **res)
    return '%s seed %d: final performance %.3f, jittered %.3f (%.0f s)' % (
        cond, seed, res['Performance'][-1], res['jitter_perfs'].mean(), res['elapsed_sec'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conds', default=','.join(CONDS))
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    args = ap.parse_args()
    jobs = [(c, s) for c in args.conds.split(',') for s in SEEDS]
    with ProcessPoolExecutor(args.workers) as ex:
        for msg in ex.map(run, [c for c, _ in jobs], [s for _, s in jobs], [args.outdir] * len(jobs)):
            print(msg, flush=True)


if __name__ == '__main__':
    main()
