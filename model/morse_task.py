"""
Morse code task (Figs. 3, 4): the 26 letters at 20 words per minute on a 10 ms
grid. Channel 0 (onset) fires once for a dot and three times for a dash, 60 ms
apart; channel 1 (offset) fires 60 ms after each element and once more at the end
of the letter. The target is one spike of the letter's output unit at that last
offset spike.
"""

import numpy as np
import torch

MORSE = {'A': '01', 'B': '1000', 'C': '1010', 'D': '100', 'E': '0', 'F': '0010',
         'G': '110', 'H': '0000', 'I': '00', 'J': '0111', 'K': '101', 'L': '0100',
         'M': '11', 'N': '10', 'O': '111', 'P': '0110', 'Q': '1101', 'R': '010',
         'S': '000', 'T': '1', 'U': '001', 'V': '0001', 'W': '011', 'X': '1001',
         'Y': '1011', 'Z': '1100'}

DT = 10                       # ms per time step
NB_STEPS = 110
STIM_ON = 1                   # steps
ISI = 6                       # steps between onset spikes and to each element's offset


def letter_vector(code):
    """(NB_STEPS, 2) spike train of one letter, and the time step of its target."""
    vector = np.zeros((NB_STEPS, 2))
    t = STIM_ON
    for char in code:
        if char == '1':
            vector[t:t + ISI * 3:ISI, 0] = 1
            t += ISI * 3
        else:
            vector[t, 0] = 1
            t += ISI
        vector[t, 1] = 1
        t += ISI
    vector[t, 1] = 1
    return vector, t


def generate_MorseCode(dev='cpu'):
    """inputs [26, NB_STEPS, 2] and targets [26, NB_STEPS, 26], one letter per batch row."""
    inputs = torch.zeros((26, NB_STEPS, 2), dtype=torch.float32, device=dev)
    target = torch.zeros((26, NB_STEPS, 26), dtype=torch.float32, device=dev)
    for i, code in enumerate(MORSE.values()):
        vector, t_end = letter_vector(code)
        inputs[i] = torch.from_numpy(vector)
        target[i, t_end, i] = 1
    return inputs, target


def jitter_channel0(stim, J=1):
    """Shift every onset (channel 0) spike by a random integer in [-J, J] time steps
    (torch's global random generator); the offset channel is left unchanged."""
    B, T, C = stim.shape
    stim_bool = stim > 0.5
    b_idx, t_idx = torch.where(stim_bool[:, :, 0])
    t_new = torch.clamp(t_idx + torch.randint(-J, J + 1, (t_idx.shape[0],), device=stim.device), 0, T - 1)
    out = stim_bool.clone()
    out[b_idx, t_idx, 0] = False
    out[b_idx, t_new, 0] = True
    return out.to(stim.dtype)


def performance(out):
    """Fraction of letters for which the target unit fires exactly one spike and
    every other unit stays silent. out: output spikes [26, events, 26]."""
    counts = out.detach().cpu().numpy().sum(1)
    return float(np.count_nonzero(np.abs(np.eye(len(counts)) - counts).sum(1) == 0)) / len(counts)
