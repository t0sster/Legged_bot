"""Live IMU plots: what the policy gets from the IMU, in base_link.

Reads LowState, turns the IMU data into base_link exactly as gait_controller.py does
(same imu -> base_link rotation) and plots the last few seconds. Nothing is sent to
the robot.
"""
import argparse
import signal
import sys
import threading
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
import rclpy
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from scipy.spatial.transform import Rotation as R

from tinker_msgs.msg import LowState

# Rotation imu site -> base_link (torso quat "0 0 0 1" * imu quat in tinker.xml),
# the same matrix as GaitController._R_BASE_IMU.
R_BASE_IMU = np.array([[0., 1., 0.],
                       [-1., 0., 0.],
                       [0., 0., 1.]])

STALE_AFTER_SEC = 0.5
REDRAW_RATE_HZ = 30.0
MAX_RATE_HZ = 1000.0  # sizes the buffers; the IMU sends about 100 Hz

XYZ_COLORS = ('#e74c3c', '#2ecc71', '#3498db')

# key -> (title, units, curve names)
PLOTS = {
    'gravity': ('projected_gravity (вход политики)', '', ('x', 'y', 'z')),
    'ang_vel': ('base_ang_vel (вход политики)', 'rad/s', ('x', 'y', 'z')),
    'angles': ('Наклон корпуса', 'deg', ('roll', 'pitch')),
    'accel': ('Акселерометр в base_link', 'm/s²', ('x', 'y', 'z')),
}


def base_rotation(quat_wxyz):
    """IMU quaternion (imu -> world) -> rotation base_link -> world."""
    w, x, y, z = quat_wxyz
    return R.from_quat([x, y, z, w]) * R.from_matrix(R_BASE_IMU).inv()


class ImuListener(Node):
    """Collects samples in a ring buffer; runs in a background thread."""

    def __init__(self, topic: str, window_sec: float):
        super().__init__('imu_plot')
        self.lock = threading.Lock()
        size = int(window_sec * MAX_RATE_HZ)
        self.time = deque(maxlen=size)
        self.series = {key: deque(maxlen=size) for key in PLOTS}
        self.last_time = None
        self.t0 = time.monotonic()
        self.create_subscription(LowState, topic, self.callback, 50)
        self.get_logger().info(f'Listening to {topic}')

    def callback(self, msg: LowState):
        imu = msg.imu_state
        r_world_base = base_rotation(imu.quaternion)
        _, pitch, roll = np.degrees(r_world_base.as_euler('ZYX'))
        sample = {
            'gravity': r_world_base.inv().apply([0.0, 0.0, -1.0]),
            'ang_vel': R_BASE_IMU @ np.asarray(imu.gyroscope, dtype=float),
            'angles': np.array([roll, pitch]),
            'accel': R_BASE_IMU @ np.asarray(imu.accelerometer, dtype=float),
        }
        now = time.monotonic() - self.t0
        with self.lock:
            self.time.append(now)
            for key, value in sample.items():
                self.series[key].append(value)
            self.last_time = now

    def snapshot(self):
        """(times, {key: (N, k) array}, seconds since the last sample or None)."""
        with self.lock:
            t = np.array(self.time)
            data = {key: np.array(values) for key, values in self.series.items()}
            age = None if self.last_time is None else time.monotonic() - self.t0 - self.last_time
        return t, data, age


class ImuWindow(QtWidgets.QWidget):

    def __init__(self, listener: ImuListener, topic: str, window_sec: float):
        super().__init__()
        self.listener = listener
        self.topic = topic
        self.window_sec = window_sec
        self.paused = False

        self.setWindowTitle(f'IMU: {topic}')
        self.resize(1100, 850)
        layout = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel()
        self.status.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.status.setStyleSheet('font-family: monospace; font-size: 13px;')
        top.addWidget(self.status, stretch=1)
        self.pause_button = QtWidgets.QPushButton('Пауза (пробел)')
        self.pause_button.setCheckable(True)
        self.pause_button.toggled.connect(self.set_paused)
        top.addWidget(self.pause_button)
        layout.addLayout(top)

        pg.setConfigOptions(antialias=True)
        graphics = pg.GraphicsLayoutWidget()
        layout.addWidget(graphics, stretch=1)

        self.curves = {}
        first = None
        for row, (key, (title, units, names)) in enumerate(PLOTS.items()):
            plot = graphics.addPlot(row=row, col=0, title=title)
            plot.showGrid(x=True, y=True, alpha=0.3)
            plot.addLegend(offset=(-10, 5))
            plot.setLabel('left', units=units or None)
            plot.getAxis('left').enableAutoSIPrefix(False)  # keep rad/s, not mrad/s
            if first is None:
                first = plot
            else:
                plot.setXLink(first)
            if row == len(PLOTS) - 1:
                plot.setLabel('bottom', 'время', units='s')
            self.curves[key] = [
                plot.plot(name=name, pen=pg.mkPen(XYZ_COLORS[i], width=2))
                for i, name in enumerate(names)
            ]
        self.first_plot = first

        shortcut_cls = getattr(QtGui, 'QShortcut', None) or QtWidgets.QShortcut  # Qt6 / Qt5
        shortcut = shortcut_cls(QtGui.QKeySequence('Space'), self)
        shortcut.activated.connect(self.pause_button.toggle)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.redraw)
        self.timer.start(int(1000 / REDRAW_RATE_HZ))

    def set_paused(self, paused: bool):
        self.paused = paused
        self.pause_button.setText('Продолжить (пробел)' if paused else 'Пауза (пробел)')

    def redraw(self):
        if self.paused:
            return
        t, data, age = self.listener.snapshot()

        if age is None or age > STALE_AFTER_SEC:
            self.status.setText(f'<span style="color:#e74c3c"><b>NO DATA</b> on {self.topic}</span>')
        else:
            g, w, a = data['gravity'][-1], data['ang_vel'][-1], data['angles'][-1]
            rate = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0
            fmt = lambda v: ' '.join(f'{x:+.3f}' for x in v)
            self.status.setText(
                f'gravity [{fmt(g)}] &nbsp; ang_vel [{fmt(w)}] rad/s &nbsp; '
                f'roll {a[0]:+.1f}° pitch {a[1]:+.1f}° &nbsp; {rate:.0f} Hz')

        if len(t) == 0:
            return
        keep = t >= t[-1] - self.window_sec
        for key, curves in self.curves.items():
            values = data[key][keep]
            for i, curve in enumerate(curves):
                curve.setData(t[keep], values[:, i])
        self.first_plot.setXRange(t[-1] - self.window_sec, t[-1], padding=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default='/low_level_state_real',
                        help='LowState topic (/low_level_state for the simulator)')
    parser.add_argument('--window', type=float, default=10.0, help='plotted history, s')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])

    rclpy.init()
    listener = ImuListener(args.topic, args.window)
    executor = SingleThreadedExecutor()
    executor.add_node(listener)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    app = QtWidgets.QApplication(sys.argv[:1])
    window = ImuWindow(listener, args.topic, args.window)
    window.show()

    # Ctrl+C in the terminal closes the window: Qt blocks Python signal handlers,
    # so a timer wakes the interpreter up regularly.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    wake = QtCore.QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(200)

    try:
        app.exec()
    finally:
        executor.shutdown()
        listener.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
