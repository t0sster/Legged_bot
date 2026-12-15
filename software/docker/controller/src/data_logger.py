import os
import csv
import time
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


JOINT_NAMES = [
    'joint_l_yaw', 'joint_l_roll', 'joint_l_pitch', 'joint_l_knee', 'joint_l_ankle',
    'joint_r_yaw', 'joint_r_roll', 'joint_r_pitch', 'joint_r_knee', 'joint_r_ankle',
]

# kind -> CSV columns (without time/step)
COLUMNS = {
    'motor_positions': [f'pos_{name}' for name in JOINT_NAMES],
    'motor_velocities': [f'vel_{name}' for name in JOINT_NAMES],
    'motor_torques': [f'torque_{name}' for name in JOINT_NAMES],
    'motor_temperatures': ([f'temp_mosfet_{name}' for name in JOINT_NAMES]
                           + [f'temp_rotor_{name}' for name in JOINT_NAMES]),
    'imu': ['quat_w', 'quat_x', 'quat_y', 'quat_z',
            'roll', 'pitch', 'yaw',
            'gyro_x', 'gyro_y', 'gyro_z',
            'accel_x', 'accel_y', 'accel_z'],
}

# How each source is drawn when several are overlaid.
LINE_STYLES = {'real': '-', 'sim': '--'}


def state_from_msg(msg):
    """LowState -> {kind: values} for RunLogger.log_step."""
    imu = msg.imu_state
    return {
        'motor_positions': [m.position for m in msg.motor_state],
        'motor_velocities': [m.velocity for m in msg.motor_state],
        'motor_torques': [m.torque for m in msg.motor_state],
        'motor_temperatures': ([m.temperature_mosfet for m in msg.motor_state]
                               + [m.temperature_rotor for m in msg.motor_state]),
        'imu': list(imu.quaternion) + list(imu.rpy) + list(imu.gyroscope) + list(imu.accelerometer),
    }


class RunLogger:
    """Writes one run to logs/<prefix>_<timestamp>/.

    sources: the first one is the state the controller runs on (files without a
    prefix), the others are logged alongside it at the same steps (files prefixed
    with '<source>_'), e.g. ['real', 'sim'] for a real run mirrored in the simulator.
    """

    def __init__(self, prefix, sources, base_dir='/workspace/logs'):
        run_name = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.run_dir = os.path.join(base_dir, run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        # The container runs as root; hand the run over to whoever owns the mounted
        # logs directory on the host, so it can be deleted there without sudo.
        stat = os.stat(base_dir)
        self._owner = (stat.st_uid, stat.st_gid)
        self._chown(self.run_dir)

        self._start_time = time.time()
        self.sources = sources

        # In-memory history, used only to draw the debug plots at the end.
        self.time_history = []
        self.sent_command_history = []
        self.history = {source: {kind: [] for kind in COLUMNS} for source in sources}

        self._files = []
        self._commands_writer = self._open_csv(
            'commands.csv', [f'cmd_{name}' for name in JOINT_NAMES])
        self._writers = {
            source: {
                kind: self._open_csv(
                    f'{kind}.csv' if source == sources[0] else f'{source}_{kind}.csv', columns)
                for kind, columns in COLUMNS.items()
            }
            for source in sources
        }

    @classmethod
    def from_csv(cls, run_dir):
        """Logger with the history of a finished run read back from its CSV files.

        For runs that ended without finalize() (container killed): call plot() on it.
        """
        self = cls.__new__(cls)
        self.run_dir = run_dir
        stat = os.stat(run_dir)
        self._owner = (stat.st_uid, stat.st_gid)
        self._files = []
        extra = sorted({name.split('_', 1)[0] for name in os.listdir(run_dir)
                        if name.endswith('_imu.csv')})
        self.sources = [os.path.basename(os.path.normpath(run_dir)).split('_', 1)[0]] + extra

        def rows(filename):
            path = os.path.join(run_dir, filename)
            if not os.path.exists(path):
                return None  # kind added after the run was logged
            with open(path, newline='') as file:
                reader = csv.reader(file)
                next(reader)
                return [[float(value) for value in row] for row in reader if row]

        commands = rows('commands.csv')
        self.time_history = [row[0] for row in commands]
        self.sent_command_history = [row[2:] for row in commands]
        self.history = {}
        for source in self.sources:
            prefix = '' if source == self.sources[0] else f'{source}_'
            self.history[source] = {}
            for kind in COLUMNS:
                kind_rows = rows(f'{prefix}{kind}.csv')
                if kind_rows is not None:
                    self.history[source][kind] = [row[2:] for row in kind_rows]
        # A killed run may stop between two files: keep the rows every file has.
        n = min([len(self.time_history)] + [len(values) for source in self.history.values()
                                            for values in source.values()])
        self.time_history = self.time_history[:n]
        self.sent_command_history = self.sent_command_history[:n]
        for source in self.history.values():
            for kind in source:
                source[kind] = source[kind][:n]
        return self

    def _chown(self, path):
        try:
            os.chown(path, *self._owner)
        except OSError:
            pass  # not root (e.g. run outside the container): the files are ours already

    def _open_csv(self, filename, columns):
        path = os.path.join(self.run_dir, filename)
        file = open(path, 'w', newline='')
        self._chown(path)
        self._files.append(file)
        writer = csv.writer(file)
        writer.writerow(['time', 'step'] + columns)
        return writer

    def log_step(self, step, sent_command, states):
        """states: {source: state_from_msg(...)} for every source."""
        t = time.time() - self._start_time

        self._commands_writer.writerow([t, step] + list(sent_command))
        self.time_history.append(t)
        self.sent_command_history.append(list(sent_command))

        for source in self.sources:
            for kind in COLUMNS:
                row = list(states[source][kind])
                self._writers[source][kind].writerow([t, step] + row)
                self.history[source][kind].append(row)

        for file in self._files:
            file.flush()

    def finalize(self):
        for file in self._files:
            file.close()

        self.plot()

    def plot(self):
        """Draw the debug plots of the run into run_dir."""
        if not self.time_history:
            return

        self._plot_joints('motor_positions', 'rad', 'joint_tracking.png', with_command=True)
        self._plot_joints('motor_velocities', 'rad/s', 'motor_velocities.png')
        self._plot_joints('motor_torques', 'N*m', 'motor_torques.png')
        self._plot_temperatures('motor_temperatures.png')
        self._plot_imu(['roll', 'pitch', 'yaw'], 'rad', 'IMU orientation (rpy)',
                       'imu_orientation.png')
        self._plot_imu(['gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z'],
                       None, 'IMU gyroscope (rad/s) and accelerometer (m/s^2)', 'imu_rates.png')

    def _plot_joints(self, kind, unit, filename, with_command=False):
        fig, axes = plt.subplots(5, 2, figsize=(12, 14), sharex=True)
        for joint_index, joint_name in enumerate(JOINT_NAMES):
            ax = axes[joint_index % 5, joint_index // 5]
            if with_command:
                ax.plot(self.time_history,
                        [row[joint_index] for row in self.sent_command_history],
                        color='black', linewidth=0.8, label='commanded')
            for source in self.sources:
                ax.plot(self.time_history,
                        [row[joint_index] for row in self.history[source][kind]],
                        LINE_STYLES[source], label=source)
            ax.set_title(joint_name)
            ax.set_ylabel(unit)
        axes[0, 0].legend()
        for ax in axes[-1]:
            ax.set_xlabel('time, s')
        fig.tight_layout()
        path = os.path.join(self.run_dir, filename)
        fig.savefig(path)
        self._chown(path)
        plt.close(fig)

    def _plot_temperatures(self, filename):
        # The simulator (and runs logged before temperatures were) has no temperatures.
        sources = [source for source in self.sources
                   if any(any(row) for row in self.history[source].get('motor_temperatures', []))]
        if not sources:
            return
        fig, axes = plt.subplots(5, 2, figsize=(12, 14), sharex=True)
        n = len(JOINT_NAMES)
        for joint_index, joint_name in enumerate(JOINT_NAMES):
            ax = axes[joint_index % 5, joint_index // 5]
            for source in sources:
                rows = self.history[source]['motor_temperatures']
                for offset, part, color in ((0, 'mosfet', 'tab:orange'), (n, 'rotor', 'tab:red')):
                    ax.plot(self.time_history, [row[offset + joint_index] for row in rows],
                            LINE_STYLES[source], color=color, label=f'{source} {part}')
            ax.set_title(joint_name)
            ax.set_ylabel('°C')
        axes[0, 0].legend()
        for ax in axes[-1]:
            ax.set_xlabel('time, s')
        fig.tight_layout()
        path = os.path.join(self.run_dir, filename)
        fig.savefig(path)
        self._chown(path)
        plt.close(fig)

    def _plot_imu(self, columns, unit, title, filename):
        fig, axes = plt.subplots(len(columns), 1, figsize=(10, 2.2 * len(columns)), sharex=True)
        for ax, column in zip(axes, columns):
            index = COLUMNS['imu'].index(column)
            for source in self.sources:
                ax.plot(self.time_history,
                        [row[index] for row in self.history[source]['imu']],
                        LINE_STYLES[source], label=source)
            ax.set_ylabel(column if unit is None else f'{column}, {unit}')
        axes[0].set_title(title)
        axes[0].legend()
        axes[-1].set_xlabel('time, s')
        fig.tight_layout()
        path = os.path.join(self.run_dir, filename)
        fig.savefig(path)
        self._chown(path)
        plt.close(fig)


if __name__ == '__main__':
    # Plots for runs that ended without finalize():
    #   python3 -m src.data_logger logs/real_20261214_091706 [more run dirs]
    import sys
    for run_dir in sys.argv[1:]:
        logger = RunLogger.from_csv(run_dir)
        logger.plot()
        print(f'{run_dir}: {len(logger.time_history)} steps, sources {logger.sources}, plots written')
