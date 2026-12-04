"""
Spiking Heidelberg Digits (Fig. 5): feed-forward network [700 -> H -> 20] of
leaky integrate-and-fire units with a fixed synaptic filter (tau_syn 17.5 ms,
tau_m 35 ms), non-spiking outputs whose voltage summed over time gives the class
scores (SpyTorch tutorial 4, F. Zenke).

    stp      learned STP: w, U, tau_D, tau_F trained in both layers (H = 50)
    fixed    fixed STP: STP present, U, tau_D, tau_F frozen (H = 200)
    nostp    weights only, no STP (H = 200)
    taum     no STP; w and the membrane time constant of every hidden and output
             neuron trained (H = 200)
    tausyn2  no STP; the fixed synaptic filter replaced by two contacts per
             connection, each with a trained w and tau_syn (H = 50)

All networks have ~144 000 trainable parameters. STP time constants ~ U(50, 500) ms,
U ~ U(0.05, 0.95), facilitation jump U(1 - F). The trained time constants of the
controls start from the same U(50, 500) ms and are clipped to [5, 1000] ms.
Adamax lr 2e-4 (time constants x50, U x0.1), batch 32, 100 epochs, NLL loss on
the log-softmax of the summed output voltage plus L1/L2 spike-count penalties.
Test accuracy is recorded on forward and time-reversed test digits before
training and after every epoch.

    python shd_hidden.py --cond stp --hidden 50 --seed 20
    -> results/<cond>_h<H>/seed<seed>.npz (a checkpoint lets an interrupted run resume)
"""

import argparse
import gzip
import hashlib
import os
import shutil
import time
import urllib.request

import h5py
import numpy as np
import torch

NB_IN, NB_OUT = 700, 20
MAX_TIME, NB_STEPS, DT = 1.4, 400, 3.5e-3
TAU_MEM, TAU_SYN = 35e-3, 17.5e-3
TAU_CLIP, U_CLIP = (0.05, 1.0), (0.05, 0.95)
TAU_CLIP_CTRL = (0.005, 1.0)
LR, BATCH, WEIGHT_SCALE, TAU_LR = 2e-4, 32, 0.01, 50.0
CONDS = ('stp', 'fixed', 'nostp', 'taum', 'tausyn2')
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA = os.path.join(os.path.expanduser('~/data'), 'hdspikes')
ALPHA = float(np.exp(-DT / TAU_SYN))
BETA = float(np.exp(-DT / TAU_MEM))


def get_dataset():
    """Download shd_{train,test}.h5 from zenkelab.org into DATA (once)."""
    url = 'https://zenkelab.org/datasets'
    os.makedirs(DATA, exist_ok=True)
    md5 = dict(line.split()[::-1] for line in
               urllib.request.urlopen(url + '/md5sums.txt').read().decode().splitlines() if line)
    for split in ('train', 'test'):
        h5 = os.path.join(DATA, 'shd_%s.h5' % split)
        if os.path.exists(h5):
            continue
        gz = h5 + '.gz'
        urllib.request.urlretrieve('%s/shd_%s.h5.gz' % (url, split), gz)
        assert hashlib.md5(open(gz, 'rb').read()).hexdigest() == md5['shd_%s.h5.gz' % split], gz
        with gzip.open(gz, 'rb') as fi, open(h5, 'wb') as fo:
            shutil.copyfileobj(fi, fo)


def batches(X, y, shuffle):
    """Dense spike tensors [32, 400, 700] in 3.5 ms bins (shuffled with numpy's global generator)."""
    labels = np.array(y, dtype=int)
    idx = np.arange(len(labels))
    if shuffle:
        np.random.shuffle(idx)
    bins = np.linspace(0, MAX_TIME, num=NB_STEPS)
    times, units = X['times'], X['units']
    for c in range(len(labels) // BATCH):
        b = idx[BATCH * c:BATCH * (c + 1)]
        coo = [[], [], []]
        for bc, i in enumerate(b):
            t = np.digitize(times[i], bins)
            coo[0].extend([bc] * len(t))
            coo[1].extend(t)
            coo[2].extend(units[i])
        x = torch.sparse_coo_tensor(torch.LongTensor(coo), torch.ones(len(coo[0])),
                                    (BATCH, NB_STEPS, NB_IN)).to(DEV).to_dense()
        yield x, torch.tensor(labels[b], device=DEV)


class SurrGradSpike(torch.autograd.Function):
    scale = 100.0

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        out = torch.zeros_like(v)
        out[v > 0] = 1.0
        return out

    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors
        return g / (SurrGradSpike.scale * torch.abs(v) + 1.0) ** 2


spike_fn = SurrGradSpike.apply


class Net:
    def __init__(self, cond, H, seed):
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.cond, self.H = cond, H

        def draw(shape, how, *a):
            t = torch.empty(shape, device=DEV)
            getattr(torch.nn.init, how + '_')(t, *a)
            return t

        # every draw happens in every condition, so all conditions of a seed share weights
        w1 = draw((NB_IN, H), 'normal', 0.0, WEIGHT_SCALE / np.sqrt(NB_IN))
        w2 = draw((H, NB_OUT), 'normal', 0.0, WEIGHT_SCALE / np.sqrt(H))
        stp = {}
        for k, shape in (('1', (NB_IN, H)), ('2', (H, NB_OUT))):
            stp['U' + k] = draw(shape, 'uniform', 0.05, 0.95)
            stp['tf' + k] = draw(shape, 'uniform', 0.05, 0.5)
            stp['td' + k] = draw(shape, 'uniform', 0.05, 0.5)
        p = {}
        if cond == 'tausyn2':
            # the second contact is drawn after all other draws; each contact has half the weight variance
            p['w1'] = torch.stack([w1, draw((NB_IN, H), 'normal', 0.0, WEIGHT_SCALE / np.sqrt(NB_IN))]) / np.sqrt(2)
            p['w2'] = torch.stack([w2, draw((H, NB_OUT), 'normal', 0.0, WEIGHT_SCALE / np.sqrt(H))]) / np.sqrt(2)
            p['ts1'] = draw((2, NB_IN, H), 'uniform', 0.05, 0.5)
            p['ts2'] = draw((2, H, NB_OUT), 'uniform', 0.05, 0.5)
        else:
            p['w1'], p['w2'] = w1, w2
        if cond in ('stp', 'fixed'):
            p.update(stp)
        if cond == 'taum':
            p['tm1'] = draw((H,), 'uniform', 0.05, 0.5)
            p['tm2'] = draw((NB_OUT,), 'uniform', 0.05, 0.5)
        for k in ({'fixed': ['w1', 'w2'], 'nostp': ['w1', 'w2']}.get(cond) or p):
            p[k].requires_grad_(True)
        self.p = p
        self.init = {k: v.detach().cpu().numpy().copy() for k, v in p.items()}

    def trainable(self):
        return {k: v for k, v in self.p.items() if v.requires_grad}

    def optimizer(self):
        return torch.optim.Adamax([{'params': [v], 'lr': LR * (0.1 if k[0] == 'U' else TAU_LR if k[0] == 't' else 1)}
                                   for k, v in self.trainable().items()])

    @torch.no_grad()
    def clamp(self):
        for k, v in self.trainable().items():
            if k[0] == 'U':
                v.clamp_(*U_CLIP)
            elif k[:2] in ('tf', 'td'):
                v.clamp_(*TAU_CLIP)
            elif k[:2] in ('tm', 'ts'):
                v.clamp_(*TAU_CLIP_CTRL)

    def synapse(self, k):
        """Initial state and step function of layer k's synapses: step(state, spikes) -> (state, current)."""
        p, c = self.p, self.cond
        if c == 'tausyn2':
            a = torch.exp(-DT / p['ts' + k])
            # g(tau) = (1 - a(tau)) / (1 - a_default): keeps the charge per spike of the default filter;
            # without it, the long initial tau_syn (50-500 ms) deliver ~3-30x more charge per spike
            # and the network trains poorly
            w = p['w' + k] * ((1 - a) / (1 - ALPHA))

            def step(I, s):                           # per-contact currents [B, 2, in, out]
                return a * I + s[:, None, :, None] * w, I.sum((1, 2))
            return torch.zeros(BATCH, *w.shape, device=DEV), step
        w = p['w' + k]
        n_in, n_out = w.shape
        if c in ('stp', 'fixed'):
            U, td, tf = p['U' + k], p['td' + k], p['tf' + k]

            def step(state, s):                       # filter with the current D, F, then update them
                syn, D, F = state
                h = torch.einsum('ab,abc->ac', s, w * D * F)
                sx = s.unsqueeze(2)
                D, F = (D + (1 - D) * DT / td - F * D * sx,
                        F + (U - F) * DT / tf + U * (1 - F) * sx)
                return (ALPHA * syn + h, D, F), syn
            return (torch.zeros(BATCH, n_out, device=DEV), torch.ones(BATCH, n_in, n_out, device=DEV),
                    U * torch.ones(BATCH, n_in, n_out, device=DEV)), step

        def step(syn, s):
            return ALPHA * syn + s @ w, syn
        return torch.zeros(BATCH, n_out, device=DEV), step

    def run(self, x, record=False):
        """x [B, T, 700] -> summed output voltage [B, 20], hidden spikes [B, T, H]
        (record=True: also hidden and output voltages [B, T, H] and [B, T, 20])."""
        b1 = torch.exp(-DT / self.p['tm1']) if self.cond == 'taum' else BETA
        b2 = torch.exp(-DT / self.p['tm2']) if self.cond == 'taum' else BETA
        # g(tau) = (1 - b(tau)) / (1 - b_default): keeps the charge per spike of the default membrane;
        # without it, the long initial tau_m (50-500 ms) integrate ~1.4-14x more charge per spike
        # and the network trains poorly
        g1 = (1 - b1) / (1 - BETA) if self.cond == 'taum' else 1
        g2 = (1 - b2) / (1 - BETA) if self.cond == 'taum' else 1
        st, step = self.synapse('1')
        mem = torch.zeros(BATCH, self.H, device=DEV)
        spks, mems = [], []
        for t in range(NB_STEPS):
            out = spike_fn(mem - 1.0)
            rst = out.detach()
            st, syn = step(st, x[:, t, :])
            mems.append(mem)
            mem = (b1 * mem + g1 * syn) * (1.0 - rst)
            spks.append(out)
        spks = torch.stack(spks, 1)
        st, step = self.synapse('2')
        out = torch.zeros(BATCH, NB_OUT, device=DEV)
        acc, outs = out.clone(), []
        for t in range(NB_STEPS):
            st, flt = step(st, spks[:, t, :])
            out = b2 * out + g2 * flt
            acc = acc + out
            outs.append(out)
        if record:
            return acc, spks, torch.stack(mems, 1), torch.stack(outs, 1)
        return acc, spks


@torch.no_grad()
def accuracy(net, X, y, reverse=False):
    accs = []
    for x, lab in batches(X, y, False):
        if reverse:
            x = torch.flip(x, dims=[1])
        accs.append((net.run(x)[0].argmax(1) == lab).float().mean().item())
    return float(np.mean(accs))


def atomic_save(obj, path, fn):
    fn(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def savez(obj, path):
    with open(path, 'wb') as f:
        np.savez(f, **obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', choices=CONDS, required=True)
    ap.add_argument('--hidden', type=int, required=True)
    ap.add_argument('--seed', type=int, default=20)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--outdir', default='results')
    a = ap.parse_args()
    out_dir = os.path.join(a.outdir, '%s_h%d' % (a.cond, a.hidden))
    final = os.path.join(out_dir, 'seed%d.npz' % a.seed)
    ckpt = os.path.join(out_dir, 'seed%d.ckpt.pt' % a.seed)
    if os.path.exists(final) and len(np.load(final)['test_acc']) >= a.epochs:
        print('%s h%d seed %d already done' % (a.cond, a.hidden, a.seed))
        return
    get_dataset()
    tr = h5py.File(os.path.join(DATA, 'shd_train.h5'), 'r')
    te = h5py.File(os.path.join(DATA, 'shd_test.h5'), 'r')
    Xtr, ytr, Xte, yte = tr['spikes'], tr['labels'], te['spikes'], te['labels']

    net = Net(a.cond, a.hidden, a.seed)
    opt = net.optimizer()
    rec = {'loss': [], 'test_acc': [], 'test_acc_rev': [], 'epoch_sec': []}
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=DEV, weights_only=False)
        with torch.no_grad():
            for k, v in c['params'].items():
                net.p[k].copy_(v)
        opt.load_state_dict(c['opt'])
        np.random.set_state(c['np_rng'])
        torch.set_rng_state(c['torch_rng'].cpu())
        rec, acc0 = c['rec'], c['acc0']
    else:
        acc0 = (accuracy(net, Xte, yte), accuracy(net, Xte, yte, reverse=True))
    os.makedirs(out_dir, exist_ok=True)

    for e in range(len(rec['test_acc']), a.epochs):
        t0, losses = time.time(), []
        for x, lab in batches(Xtr, ytr, True):
            out, spks = net.run(x)
            loss = torch.nn.functional.nll_loss(torch.log_softmax(out, 1), lab.long())
            loss = loss + 1e-6 * spks.sum() + 5e-6 * torch.mean(spks.sum((0, 1)) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            net.clamp()
            losses.append(loss.item())
        acc, acc_rev = accuracy(net, Xte, yte), accuracy(net, Xte, yte, reverse=True)
        for k, v in (('loss', np.mean(losses)), ('test_acc', acc), ('test_acc_rev', acc_rev),
                     ('epoch_sec', time.time() - t0)):
            rec[k].append(v)
        print('epoch %d loss %.4f test %.3f reversed %.3f (%.0f s)'
              % (e + 1, rec['loss'][-1], acc, acc_rev, rec['epoch_sec'][-1]), flush=True)
        params = {k: v.detach().clone() for k, v in net.p.items()}
        atomic_save({'params': params, 'opt': opt.state_dict(), 'np_rng': np.random.get_state(),
                     'torch_rng': torch.get_rng_state(), 'rec': rec, 'acc0': acc0}, ckpt, torch.save)
        save = {k: np.array(v) for k, v in rec.items()}
        save.update(test_acc0=acc0[0], test_acc_rev0=acc0[1], cond=a.cond, hidden=a.hidden, seed=a.seed)
        save.update({'final_' + k: v.cpu().numpy() for k, v in params.items()})
        save.update({'init_' + k: v for k, v in net.init.items()})
        atomic_save(save, final, savez)
    if os.path.exists(ckpt):
        os.remove(ckpt)


if __name__ == '__main__':
    main()
