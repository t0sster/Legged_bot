"""Torque of every motor on its own landscape plot.

    python3 src/plot_motor_torques.py logs/real_20261214_091706 [more run dirs]

Writes <run_dir>/motor_torques/<joint>.png from motor_torques.csv (plus
<source>_motor_torques.csv of mirrored sources, e.g. sim, drawn on the same axes).
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIGSIZE = (16.5, 6.0)  # inches, landscape
DPI = 150


def read_csv(path):
    """-> (column names without time/step, time, values[n, columns])."""
    with open(path) as file:
        header = file.readline().strip().split(',')
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return header[2:], data[:, 0], data[:, 2:]


def chown_like(path, reference):
    stat = os.stat(reference)
    try:
        os.chown(path, stat.st_uid, stat.st_gid)
    except OSError:
        pass  # not root: the file is ours already


def plot_run(run_dir):
    sources = {'': 'motor_torques.csv'}
    for name in sorted(os.listdir(run_dir)):
        if name.endswith('_motor_torques.csv'):
            sources[name[:-len('_motor_torques.csv')]] = name
    main_source = os.path.basename(os.path.normpath(run_dir)).split('_', 1)[0]

    data = {}
    for source, filename in sources.items():
        columns, time, values = read_csv(os.path.join(run_dir, filename))
        data[source or main_source] = (time, values)
    joints = [column.removeprefix('torque_') for column in columns]

    out_dir = os.path.join(run_dir, 'motor_torques')
    os.makedirs(out_dir, exist_ok=True)
    chown_like(out_dir, run_dir)

    for index, joint in enumerate(joints):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        stats = []
        for source, (time, values) in data.items():
            torque = values[:, index]
            ax.plot(time, torque, '--' if source == 'sim' else '-', linewidth=0.6, label=source)
            stats.append(f'{source}: max |τ| {np.abs(torque).max():.2f}, '
                         f'rms {np.sqrt(np.mean(torque ** 2)):.2f}, mean {torque.mean():.2f} N·m')
        ax.axhline(0.0, color='black', linewidth=0.5)
        ax.set_title(f'{joint}    ({"; ".join(stats)})')
        ax.set_xlabel('time, s')
        ax.set_ylabel('torque, N·m')
        ax.set_xlim(min(t[0] for t, _ in data.values()), max(t[-1] for t, _ in data.values()))
        ax.minorticks_on()
        ax.grid(which='major', linewidth=0.6)
        ax.grid(which='minor', linewidth=0.3, alpha=0.5)
        if len(data) > 1:
            ax.legend(loc='upper right')
        fig.tight_layout()
        path = os.path.join(out_dir, f'{joint}.png')
        fig.savefig(path, dpi=DPI)
        chown_like(path, run_dir)
        plt.close(fig)

    print(f'{run_dir}: {len(joints)} plots in {out_dir} (sources {list(data)})')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for run_dir in sys.argv[1:]:
        plot_run(run_dir)
