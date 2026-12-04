"""
Fig. 3A (and 4A): the Morse code task as an RGB raster, one row per letter.
Red: onset channel, green: offset channel, blue: target output time.

    python plot_task.py     -> figures/task_raster.{png,svg}
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))
import morse_task as task  # noqa: E402


def main():
    stim, target = task.generate_MorseCode()
    rgb = np.clip(np.stack((stim[:, :, 0], stim[:, :, 1], target.sum(2)), axis=2), 0, 1)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.imshow(rgb, aspect='auto', interpolation='none',
              extent=(0, task.NB_STEPS * task.DT, 25.5, -0.5))
    ax.set_yticks(range(26))
    ax.set_yticklabels(list(task.MORSE), fontsize=6)
    ax.set_xlabel('Time (ms)')
    fig.tight_layout()
    os.makedirs('figures', exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(os.path.join('figures', 'task_raster.' + ext), dpi=300 if ext == 'png' else None)
    print('saved figures/task_raster.png')


if __name__ == '__main__':
    main()
