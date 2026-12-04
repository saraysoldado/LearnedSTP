"""
Morse code without a hidden layer (Fig. 3): the two input channels project
directly to the 26 output units.

Conditions (Fig. 3B):
    stp      w, U, tau_D, tau_F trained per synapse (tau_mem 50 ms)
    tausyn2  two synaptic contacts per connection, each with a trained w and
             tau_syn (init N(100, 25) ms, weight is initialized as half of the the single contact weight.
    taum     weights and the membrane time constant of each output unit trained
             (init N(100, 25) ms)
    w_only   weights only

25 networks per condition (seeds 30-54), 500 000 training epochs (one epoch = the
26 letters), Adam lr 1e-3 (time constants x1000, U x0.1). Every run is saved to
<outdir>/<condition>/seed<seed>.npz and skipped if it exists.

    python train_morse_onelayer.py --outdir results --workers 14
"""

import os
import sys
import time
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))
import morse_task as task                                                     # noqa: E402
from stp_model import STPModel, build_optimizer, clamp, event_times, snapshot  # noqa: E402

SEEDS = range(30, 55)
N_TRIALS = 500000
CONDS = {
    'stp':     dict(with_STP=True, train_tau_d=True, train_tau_f=True, train_U=True),
    'tausyn2': dict(with_tau_syn=True, tau_syn_init=100.0, w_init=0.125, n_contacts=2),
    'taum':    dict(train_tau_mem=True, tau_mem=100),
    'w_only':  dict(),
}


def make_hp(cond):
    hp = {'dev': 'cpu', 'N': [26], 'num_in': 2, 'batch_size': 26, 'dt': task.DT,
          'noise_sigma': 1e-5, 'tau_mem': 50, 'with_STP': False, 'train_tau_d': False,
          'train_tau_f': False, 'train_U': False, 'train_tau_mem': False,
          'stp_mean': 100, 'stp_std': 0.25, 'tau_clip': [5, 5000], 'U_clip': [0.05, 0.95],
          'w_clip': [-50, 50], 'learning_rate': 1e-3, 'lr_tau_multiplier': 1000,
          'lr_U_multiplier': 0.1, 'n_contacts': 1}
    hp.update(CONDS[cond])
    hp['num_in'] *= hp['n_contacts']
    return hp


def train(cond, seed, n_trials=N_TRIALS):
    """Train one network; returns the training curve, final score and parameters."""
    torch.set_num_threads(1)
    hp = make_hp(cond)
    stim, target = task.generate_MorseCode()
    stim = torch.cat([stim] * hp['n_contacts'], dim=2)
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
        Loss[tr] = float(loss.detach())
        Performance[tr] = task.performance(out)
        clamp(fnn, hp)
    with torch.no_grad():
        out, _ = fnn(inputs, t_ev)
    res = {'condition': cond, 'seed': seed, 'n_trials': n_trials, 'Loss': Loss,
           'Performance': Performance, 'final_perf': task.performance(out),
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
    return '%s seed %d: final performance %.3f (%.0f s)' % (cond, seed, res['final_perf'],
                                                            res['elapsed_sec'])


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
