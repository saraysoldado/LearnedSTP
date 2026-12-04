"""
Spatiotemporal XOR (Fig. 2): two input channels each fire one pulse, the second
Δt after the first; the output unit must spike at the second pulse for AB and
BA but not for AA or BB. Network [2 -> 1 -> 1] of spiking units (Suppl. Table S3).

Conditions (Fig. 2C):
    stp      w, U, tau_D, tau_F trained per synapse
    w_only   static synapses, weights trained
    taum     weights and the membrane time constant of each neuron trained
    tausyn   each synapse filters its spikes with a trained synaptic time constant
    tausyn2  two contacts per connection, each with its own w and tau_syn
             (4 trained parameters per connection, as learned STP)

Initialisation: every trained time constant ~ N(100, 25) ms, U ~ N(0.3, 0.075).
Training: Adam, MSE, 50 000 trials of the 4 patterns, membrane noise sigma = 1e-3.
Score: fraction of the 4 patterns whose output spike train matches the target
exactly, evaluated without noise.

    python train_stxor.py --interval 200 --outdir results
    -> <outdir>/results_stxor_I<interval>.npz (50 seeds x 5 conditions)
"""

import os
import sys
import time
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))
from stp_model import STPModel, build_optimizer, clamp, event_times, snapshot  # noqa: E402

STIM_ON = 10
N_TRIALS = 50000
SEEDS = range(10, 60)
# name: (with_STP, train STP, train tau_mem, with_tau_syn, contacts per connection)
CONDS = {'stp':     (True,  True,  False, False, 1),
         'w_only':  (False, False, False, False, 1),
         'taum':    (False, False, True,  False, 1),
         'tausyn':  (False, False, False, True,  1),
         'tausyn2': (False, False, False, True,  2)}


def generate_stxor(interval):
    """Inputs [4, T, 2] and targets [4, T, 1] for AB, BA, AA, BB (1 ms steps)."""
    T = interval + STIM_ON + 50
    x = torch.zeros(4, T, 2)
    y = torch.zeros(4, T, 1)
    for i, (a, b) in enumerate([(0, 1), (1, 0), (0, 0), (1, 1)]):
        x[i, STIM_ON, a] = 1
        x[i, STIM_ON + interval, b] = 1
        if a != b:
            y[i, STIM_ON + interval, 0] = 1
    return x, y


def make_hp(name):
    with_stp, train_stp, train_taum, with_syn, n_c = CONDS[name]
    return {'dev': 'cpu', 'N': [1, 1], 'num_in': 2 * n_c, 'batch_size': 4, 'dt': 1,
            'noise_sigma': 1e-3, 'with_STP': with_stp, 'train_tau_d': train_stp,
            'train_tau_f': train_stp, 'train_U': train_stp, 'train_tau_mem': train_taum,
            'tau_mem': 100.0 if train_taum else 10.0, 'with_tau_syn': with_syn,
            'tau_syn_init': 100.0, 'w_init': 0.1 / n_c, 'hidden_contacts': n_c,
            'stp_mean': 100.0, 'stp_std': 0.25, 'U_init_normal': (0.3, 0.075),
            'tau_clip': [5, 1000], 'U_clip': [0.05, 0.95], 'w_clip': [-100, 100],
            'learning_rate': 1e-3, 'lr_tau_multiplier': 100, 'lr_U_multiplier': 1.0}


def correct_trials(out, tgt):
    return (out[:, :, 0] == tgt[:, :, 0]).all(1).numpy()


def train(name, seed, interval):
    torch.set_num_threads(1)
    hp = make_hp(name)
    stim, target = generate_stxor(interval)
    stim = torch.cat([stim] * CONDS[name][4], dim=2)
    np.random.seed(seed)
    torch.manual_seed(seed)
    fnn = STPModel(hp)
    opt = build_optimizer(fnn, hp)
    t_ev, inputs = event_times(stim)
    tgt = target[:, t_ev, :]
    perf = []
    t0 = time.time()
    for _ in range(N_TRIALS):
        out, _ = fnn(inputs, t_ev)
        loss = torch.nn.functional.mse_loss(out, tgt) + 1e-10
        opt.zero_grad()
        loss.backward()
        opt.step()
        perf.append(correct_trials(out.detach(), tgt).mean())
        clamp(fnn, hp)
    for l in fnn.h:
        l.noise_sigma = 0.0
    with torch.no_grad():
        out, layers = fnn(inputs, t_ev)
    ok = correct_trials(out, tgt)
    return {'cond': name, 'seed': seed, 'interval': interval, 'final_perf': float(ok.mean()),
            'correct': ok, 'perf': np.array(perf, np.float32),
            'V': [l['V'][:, :, 0].numpy() for l in layers],
            'spk': [l['Out'][:, :, 0].numpy() for l in layers],
            'params': snapshot(fnn), 'elapsed': time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--interval', type=int, default=200, help='100, 200 or 400 ms')
    ap.add_argument('--conds', default=','.join(CONDS))
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--outdir', default='results')
    args = ap.parse_args()
    jobs = [(c, s) for c in args.conds.split(',') for s in SEEDS]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(train, [c for c, _ in jobs], [s for _, s in jobs],
                          [args.interval] * len(jobs)))
    for c in args.conds.split(','):
        f = np.array([r['final_perf'] for r in res if r['cond'] == c])
        print('%-8s solved %d/%d, mean score %.3f' % (c, (f == 1).sum(), len(f), f.mean()))
    os.makedirs(args.outdir, exist_ok=True)
    out = os.path.join(args.outdir, 'results_stxor_I%d.npz' % args.interval)
    np.savez_compressed(out, results=np.array(res, dtype=object))
    print('saved', out)


if __name__ == '__main__':
    main()
