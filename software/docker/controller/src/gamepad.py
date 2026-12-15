"""Discrete velocity command from a gamepad (Betop BTP-BD2E in X-input mode).

The pad is read by the standard ROS 2 `joy` package (joy_node, sensor_msgs/Joy on
/joy). joy_node uses ROS axis signs: stick up and stick left are positive.

    axes[1] left stick  up / down     -> vx = +VX / -VX_BACK
    axes[0] left stick  left / right  -> vy = +VY / -VY
    axes[3] right stick left / right  -> wz = +WZ / -WZ   (left = counter-clockwise)
    LT (axes[2]) held + A (buttons[0]) -> motion 'twist'     (take_motion_request())
    LT (axes[2]) held + Y (buttons[3]) -> motion 'legs_play'
    D-pad up / down (axes[7])           -> base height +1 / -1 step (take_height_request())
    X (buttons[2])                      -> base height back to nominal

joy_node reports a trigger as +1 released .. -1 fully pressed (0 until it is first
touched); LT counts as held below _TRIGGER_HELD.

Each axis gives either 0 or the full command. A deflection only counts past
deadzone (fraction of full travel) and is released below deadzone - hysteresis, so
a small touch sends nothing and the command does not flicker at the threshold.
joy_node repeats the last state at 20 Hz; if no message comes for STALE_AFTER_SEC
(pad unplugged, joy_node stopped) the command drops to zero.
"""
import threading
import time

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import Joy

_LEFT_X, _LEFT_Y, _RIGHT_X = 0, 1, 3
_LEFT_TRIGGER = 2
# LT + button -> motion (GaitController._MOTIONS); Xbox 360 layout: A 0, B 1, X 2, Y 3
_MOTION_BUTTONS = {0: 'twist', 3: 'legs_play'}
_TRIGGER_HELD = -0.5
# Base height: D-pad vertical axis (+1 up) and the button that resets it.
_DPAD_Y = 7
_HEIGHT_RESET_BUTTON = 2  # X
STALE_AFTER_SEC = 0.5


def command_magnitudes(max_command):
    """(positive, negative) magnitudes, each (vx, vy, wz), from one triple or a pair."""
    magnitudes = np.abs(np.asarray(max_command, dtype=np.float32))
    if magnitudes.shape == (3,):
        return magnitudes, magnitudes.copy()
    if magnitudes.shape == (2, 3):
        return magnitudes[0], magnitudes[1]
    raise ValueError(f'max_command must be (vx, vy, wz) or a pair of them, got {max_command}')


class Gamepad:

    def __init__(self, node: Node, max_command, deadzone=0.5, hysteresis=0.1, topic='/joy'):
        """max_command: magnitudes (vx, vy, wz) sent at full deflection, or a pair
        (positive, negative) of them when the two directions differ."""
        self.logger = node.get_logger()
        self.positive, self.negative = command_magnitudes(max_command)
        self.on = deadzone
        self.off = max(deadzone - hysteresis, 0.0)
        self.topic = topic

        self._lock = threading.Lock()
        self._state = np.zeros(3, dtype=np.int8)  # -1 / 0 / +1 per command
        self._last_msg = None                     # time.monotonic() of the last /joy
        self._was_fresh = False
        self._combos_held = set()                 # LT + button combos in the last /joy
        self._motion_requested = None
        self._dpad = 0                            # D-pad vertical in the last /joy
        self._reset_held = False
        self._height_steps = 0                    # since the last take_height_request()
        self._height_reset = False
        node.create_subscription(Joy, topic, self._callback, 10)
        self.logger.info(f'Gamepad: listening to {topic}, deadzone {deadzone:.2f}')

    def command(self) -> np.ndarray:
        """Current (vx, vy, wz); zero while /joy is silent."""
        with self._lock:
            fresh = self._last_msg is not None and time.monotonic() - self._last_msg < STALE_AFTER_SEC
            if fresh != self._was_fresh:
                if fresh:
                    self.logger.info('Gamepad: receiving /joy')
                else:
                    self.logger.warn(f'Gamepad: no {self.topic} for {STALE_AFTER_SEC} s, command is zero')
                self._was_fresh = fresh
            if not fresh:
                self._state[:] = 0
                return np.zeros(3, dtype=np.float32)
            return self._scale(self._state)

    def take_motion_request(self):
        """Name of the motion requested since the last call (LT + A / LT + Y), or None."""
        with self._lock:
            requested, self._motion_requested = self._motion_requested, None
        return requested

    def take_height_request(self):
        """(steps, reset) since the last call: D-pad presses up minus down, and
        whether X was pressed (back to the nominal height, steps after it count)."""
        with self._lock:
            request = (self._height_steps, self._height_reset)
            self._height_steps, self._height_reset = 0, False
        return request

    def _scale(self, state):
        """-1 / 0 / +1 per axis -> command."""
        return np.where(state > 0, self.positive, np.where(state < 0, -self.negative, 0.0)).astype(np.float32)

    def _discrete(self, value, previous):
        """Stick position in [-1, 1] -> -1 / 0 / +1 with a deadzone and hysteresis."""
        threshold = self.off if previous != 0 else self.on
        if value > threshold:
            return 1
        if value < -threshold:
            return -1
        return 0

    def _callback(self, msg: Joy):
        axes = msg.axes
        axis = lambda n: float(axes[n]) if n < len(axes) else 0.0
        sticks = (axis(_LEFT_Y), axis(_LEFT_X), axis(_RIGHT_X))
        combos = set()
        if axis(_LEFT_TRIGGER) < _TRIGGER_HELD:
            combos = {b for b in _MOTION_BUTTONS if b < len(msg.buttons) and msg.buttons[b] == 1}
        dpad = int(np.sign(round(axis(_DPAD_Y))))
        reset = _HEIGHT_RESET_BUTTON < len(msg.buttons) and msg.buttons[_HEIGHT_RESET_BUTTON] == 1
        motion = None
        with self._lock:
            if dpad != 0 and dpad != self._dpad:  # newly pressed
                self._height_steps += dpad
            if reset and not self._reset_held:
                self._height_reset, self._height_steps = True, 0
            self._dpad, self._reset_held = dpad, reset
            for button in sorted(combos - self._combos_held):  # newly pressed
                motion = self._motion_requested = _MOTION_BUTTONS[button]
            self._combos_held = combos
            state = np.array([self._discrete(v, p) for v, p in zip(sticks, self._state)],
                             dtype=np.int8)
            changed = not np.array_equal(state, self._state)
            self._state = state
            self._last_msg = time.monotonic()
        if motion is not None:
            self.logger.info(f'Gamepad: {motion} requested')
        if changed:
            vx, vy, wz = self._scale(state)
            self.logger.info(f'Gamepad command: vx {vx:+.2f}  vy {vy:+.2f}  wz {wz:+.2f}')
