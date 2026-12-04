"""
Event-driven spiking network with Tsodyks-Markram short-term plasticity (STP),
used for the stXOR (Fig. 2) and Morse code (Figs. 3, 4) tasks.

Each layer is a set of leaky integrate-and-fire units (threshold 1, reset to 0)
updated only at input events. The efficacy of synapse ij at a presynaptic spike
is w_ij * u_ij * x_ij, with facilitation u and depression x following the
extended Tsodyks-Markram model (Methods, Eqs. 8-10). Spikes are trained with a
fast-sigmoid surrogate gradient (Zenke & Ganguli, 2018).

hp flags select what is simulated and trained:

    with_STP                 STP dynamics on (off: efficacy w * U, i.e. static)
    train_tau_d, train_tau_f, train_U
                             STP parameters trained per synapse
    train_tau_mem            membrane time constant trained per neuron
    with_tau_syn             each synapse filters its spikes with a trainable
                             exponential synaptic time constant instead of STP
    hidden_contacts          synaptic contacts per hidden -> next-layer connection
                             (input contacts: replicate the stimulus channels)

The weights w are always trained.
"""

import numpy as np
import torch
import torch.nn as nn


class SurrGradSpike(torch.autograd.Function):
    """Heaviside spike with the normalised negative part of a fast sigmoid as surrogate gradient."""

    scale = 1

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        out = torch.zeros_like(input)
        out[input > 0] = 1.0
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output.clone() / (SurrGradSpike.scale * torch.abs(input) + 1.0) ** 2


class STPLayer(nn.Module):
    """One feed-forward layer of spiking units with STP synapses."""

    def __init__(self, hp, N, num_pre):
        super().__init__()
        self.N = N
        self.num_pre = num_pre
        self.batch_size = hp['batch_size']
        self.with_STP = hp['with_STP']
        self.noise_sigma = hp['noise_sigma']
        self.dt = hp['dt']
        self.dev = torch.device(hp['dev'])
        self.dtype = torch.float32
        tau_clip, U_clip = hp['tau_clip'], hp['U_clip']

        def param(values, trainable):
            return nn.Parameter(torch.tensor(values, dtype=self.dtype, device=self.dev),
                                requires_grad=trainable)

        def tau_init(mean, shape):
            return np.clip(np.random.normal(mean, hp['stp_std'] * mean, shape), *tau_clip)

        # The initial weight is a constant; the normal draw keeps the numpy random
        # stream (and hence every initial STP parameter) as in the original model.
        np.random.normal(2, 0.5, (N, num_pre))
        self.w = param(np.ones((N, num_pre)) * hp.get('w_init', 0.5), True)

        if hp['train_tau_mem']:
            self.tau_mem = param(tau_init(hp['tau_mem'], (N,)), True)
        else:
            self.tau_mem = float(hp['tau_mem'])

        self.tau_d = param(tau_init(hp['stp_mean'], (N, num_pre)), hp['train_tau_d'])
        self.tau_f = param(tau_init(hp['stp_mean'], (N, num_pre)), hp['train_tau_f'])

        self.with_tau_syn = hp.get('with_tau_syn', False)
        self.tau_syn = (param(tau_init(hp['tau_syn_init'], (N, num_pre)), True)
                        if self.with_tau_syn else None)

        if hp.get('U_init_normal'):
            U_0 = np.random.normal(*hp['U_init_normal'], (N, num_pre))
        else:
            U_0 = np.random.uniform(U_clip[0] * 2, U_clip[1] / 2, (N, num_pre))
        self.U = param(np.clip(U_0, *U_clip), hp['train_U'])

        self.spike_fn = SurrGradSpike.apply

    def forward(self, inputs, input_times):
        N, num_pre, batch_size, dt = self.N, self.num_pre, self.batch_size, self.dt
        tau_mem = self.tau_mem

        v = torch.zeros((batch_size, N), device=self.dev, dtype=self.dtype)
        rst = torch.zeros((batch_size, N), device=self.dev, dtype=self.dtype)

        if isinstance(tau_mem, torch.Tensor):
            noise_std = float(torch.sqrt(2 * tau_mem.detach().mean())) * self.noise_sigma
        else:
            noise_std = np.sqrt(2 * tau_mem) * self.noise_sigma
        v_noise = torch.normal(0, noise_std, size=(batch_size, input_times.shape[0], N),
                               device=self.dev, dtype=self.dtype)

        syn_d = torch.ones((batch_size, N, num_pre), dtype=self.dtype, device=self.dev)
        syn_f = self.U * torch.ones((batch_size, N, num_pre), dtype=self.dtype, device=self.dev)
        syn_I = torch.zeros((batch_size, N, num_pre), dtype=self.dtype, device=self.dev)

        V, Out, Syn_d, Syn_f = [], [], [], []
        previous_pre_spikes = -9e9 * torch.ones((batch_size, num_pre), dtype=torch.float32, device=self.dev)
        previous_t = dt * -9e9 * torch.ones((1), dtype=torch.float32, device=self.dev)

        for index, t in enumerate(input_times):
            t = t * dt
            pre_spks = (inputs[:, index, :].unsqueeze(1) > 0).type(torch.int)
            delta_spike_times = t - previous_pre_spikes

            syn_d = pre_spks * (1 - (1 - syn_d * (1 - syn_f)) * torch.exp(-delta_spike_times.unsqueeze(1) / self.tau_d)) + syn_d * (1 - pre_spks)
            syn_f = pre_spks * (self.U + (syn_f + (1 - syn_f) * syn_f - self.U) * torch.exp(-delta_spike_times.unsqueeze(1) / self.tau_f)) + syn_f * (1 - pre_spks)
            if not self.with_STP:
                syn_d = torch.ones((batch_size, N, num_pre), dtype=self.dtype, device=self.dev)
                syn_f = self.U * torch.ones((batch_size, N, num_pre), dtype=self.dtype, device=self.dev)

            if self.with_tau_syn:
                # the synaptic current decays since the previous event, then each spike adds w
                syn_I = syn_I * torch.exp(-(t - previous_t) / self.tau_syn)
                syn_I = syn_I + inputs[:, index, :].unsqueeze(1) * self.w
                inp = syn_I.sum(dim=2) + v_noise[:, index, :]
            else:
                inp = torch.einsum("ab,acb->ac", (inputs[:, index, :], syn_d * syn_f * self.w)) + v_noise[:, index, :]

            v = v * (1 - rst)
            v = v * torch.exp(-(t - previous_t) / tau_mem) + inp
            out = self.spike_fn(v - 1)
            rst = out.detach()

            previous_pre_spikes = t * (inputs[:, index, :] > 0.5) + previous_pre_spikes * (inputs[:, index, :] <= 0.5)
            previous_t = t
            V.append(v)
            Out.append(out)
            Syn_d.append(syn_d)
            Syn_f.append(syn_f)

        return (torch.stack(Out, dim=1), torch.stack(V, dim=1),
                torch.stack(Syn_d, dim=1), torch.stack(Syn_f, dim=1))


class STPModel(nn.Module):
    """Feed-forward stack of STPLayers; hp['N'] lists the units per layer."""

    def __init__(self, hp):
        super().__init__()
        self.hidden_contacts = int(hp.get('hidden_contacts', 1))
        pre = [hp['num_in']] + [n * self.hidden_contacts for n in hp['N'][:-1]]
        self.h = nn.ModuleList([STPLayer(hp, n, p) for n, p in zip(hp['N'], pre)])

    def forward(self, inputs, input_times):
        """inputs [batch, events, channels] at the event times input_times.
        Returns the output spikes [batch, events, units] and, per layer, a dict
        with the spikes, voltages and STP variables at every event."""
        layers = []
        x = inputs
        for layer in self.h:
            out, v, syn_d, syn_f = layer(x, input_times)
            layers.append({'Out': out, 'V': v, 'Syn_d': syn_d, 'Syn_f': syn_f})
            x = out if self.hidden_contacts == 1 else torch.cat([out] * self.hidden_contacts, dim=2)
        return out, layers


def event_times(stim):
    """Times at which any input channel spikes, and the input at those times."""
    t = torch.unique(torch.where(stim == 1)[1]).to(torch.int64)
    return t, stim[:, t, :]


def build_optimizer(fnn, hp):
    """Adam; time constants at lr x lr_tau_multiplier, U at lr x lr_U_multiplier."""
    lr = hp['learning_rate']
    groups = {'w': [], 'tau': [], 'U': []}
    for name, p in fnn.named_parameters():
        if p.requires_grad:
            groups['tau' if 'tau' in name else 'U' if 'U' in name else 'w'].append(p)
    mult = {'w': 1, 'tau': hp['lr_tau_multiplier'], 'U': hp['lr_U_multiplier']}
    return torch.optim.Adam([{'params': g, 'lr': lr * mult[k]} for k, g in groups.items() if g])


@torch.no_grad()
def clamp(fnn, hp):
    """Keep the parameters in their allowed ranges."""
    for layer in fnn.h:
        layer.w.clamp_(*hp['w_clip'])
        layer.U.clamp_(*hp['U_clip'])
        for tau in (layer.tau_d, layer.tau_f, layer.tau_mem, layer.tau_syn):
            if isinstance(tau, torch.Tensor):
                tau.clamp_(*hp['tau_clip'])


def snapshot(fnn):
    """numpy copies of every parameter, keyed h<layer>_<name>."""
    return {'h%d_%s' % (i, n): getattr(l, n).detach().cpu().clone().numpy()
            for i, l in enumerate(fnn.h)
            for n in ('w', 'tau_d', 'tau_f', 'U', 'tau_mem', 'tau_syn')
            if isinstance(getattr(l, n), torch.Tensor)}
