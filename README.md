# Learned synaptic dynamics (LSD)

Code to reproduce the simulations of Figures 2–5 of

> Soldado-Magraner S., McDowell J., Zhou S., Buonomano D.V. *A computational theory of short-term synaptic plasticity: synapses learn to tell time.*

Spiking networks are trained with surrogate gradients (backpropagation through
time). Each synapse has Tsodyks–Markram short-term plasticity (STP) with
efficacy w · u · x, and its parameters (U, τD, τF) are trained together with the
weight w. Control networks train the membrane time constant (τm), synaptic time
constants (τsyn) or the weights only.

| Folder | Content |
|---|---|
| `model/` | spiking STP network (`stp_model.py`) and Morse code task (`morse_task.py`), shared by Figs. 2–4 |
| `Fig2_stXOR/` | spatiotemporal XOR, [2 → 1 → 1] |
| `Fig3_Morse_oneLayer/` | Morse code, no hidden layer |
| `Fig4_Morse_hidden/` | Morse code with a hidden layer, STP shuffle control, jittered stimuli |
| `Fig5_SHD/` | Spiking Heidelberg Digits |

## Requirements

Python 3 with PyTorch, NumPy, SciPy, Matplotlib and h5py (tested with Python 3.13,
torch 2.9, numpy 2.1, scipy 1.15, matplotlib 3.10). A CUDA GPU is needed for Fig. 5.

    pip install -r requirements.txt

Run every command from inside its folder. Each training script runs the networks
in parallel on the CPU (`--workers`, default: all cores), skips networks that are
already saved, and writes to `results/`. With Anaconda on Windows, torch and
matplotlib may load two OpenMP runtimes; set `KMP_DUPLICATE_LIB_OK=TRUE` if Python
stops with "OMP: Error #15".

## Figure 2 — spatiotemporal XOR

Learned STP, w only, learned τm and learned τsyn with one or two contacts per
connection; 50 networks each (seeds 10–59), 50 000 training trials.

    cd Fig2_stXOR
    python train_stxor.py --interval 100
    python train_stxor.py --interval 200
    python train_stxor.py --interval 400
    python plot_stxor.py --dir results

`plot_stxor.py` writes `scores` (Fig. 2E, Δt = 200 ms panel) and `stp_params`
(Fig. 2F) with their statistics to `results/figures/`.

## Figure 3 — Morse code, no hidden layer

Learned STP, learned τsyn (two contacts), learned τm and w only; 25 networks each
(seeds 30–54), 500 000 training epochs.

    cd Fig3_Morse_oneLayer
    python train_morse_onelayer.py
    python plot_task.py                       # Fig. 3A (and 4A): task raster
    python plot_example_neuron.py             # Fig. 3C-D: output neuron M of network seed 49
    python plot_performance.py                # Fig. 3E-F: training curves, final performance

Performance is the fraction of the 26 letters for which the target output neuron
fires exactly one spike and all other output neurons stay silent (chance is 0).

## Figure 4 — Morse code with a hidden layer

Learned STP (16 hidden units), fixed STP and no STP (64 hidden units), and the
shuffle control (learned STP, parameters shuffled across synapses and frozen at
epoch 100 000); 25 networks each (seeds 30–54). Every network is also tested on 10
jittered versions of the task after training.

    cd Fig4_Morse_hidden
    python train_morse_hidden.py
    python plot_morse_hidden.py               # Fig. 4D-F, H

## Figure 5 — Spiking Heidelberg Digits

700 input channels → hidden layer → 20 outputs; learned STP (50 hidden units),
fixed STP, no STP and learned τm (200 hidden units), learned τsyn (two contacts,
50 hidden units); 5 networks each (seeds 20–24), 100 epochs. The dataset is
downloaded to `~/data/hdspikes` on the first run.

    cd Fig5_SHD
    python shd_hidden.py --cond stp --hidden 50 --seed 20      # one network; repeat for
    python shd_hidden.py --cond fixed --hidden 200 --seed 20   # every condition and seeds 20-24
    python shd_hidden.py --cond nostp --hidden 200 --seed 20
    python shd_hidden.py --cond taum --hidden 200 --seed 20
    python shd_hidden.py --cond tausyn2 --hidden 50 --seed 20
    python plot_example.py                    # Fig. 5B-C: one digit forward and reversed
    python plot_shd.py                        # Fig. 5D-E: forward and reversed test accuracy

## License

MIT, see `LICENSE`.
