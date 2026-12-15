"""Discrete velocity command from the keyboard, active while a key is held.

    Up / Down          -> vx = +VX / -VX_BACK
    Left / Right       -> vy = +VY / -VY
    PageUp / PageDown  -> wz = +WZ / -WZ   (PageUp = counter-clockwise)

Keys can be combined (Up + PageUp walks forward and turns); opposite keys cancel.

    Home / End         -> base height +1 / -1 step (one per press, take_height_request())
    Insert             -> base height back to nominal

    Ctrl + PageUp      -> motion 'twist'      (take_motion_request())
    Ctrl + PageDown    -> motion 'legs_play'
                          PageUp / PageDown do not turn while Ctrl is held

A terminal reports neither key releases nor two held keys, so the keyboards are read
straight from the Linux input devices (/dev/input/event*, evdev), no extra packages.
This works under X11 and Wayland and inside Docker (with /dev/input mounted), but it
sees EVERY key press on the machine, whatever window has the focus.
"""
import array
import fcntl
import glob
import os
import select
import struct
import threading
import time

import numpy as np

from .gamepad import command_magnitudes

_EVENT = struct.Struct('llHHi')  # struct input_event: timeval, type, code, value
_EV_KEY = 0x01
_KEY_UP, _KEY_DOWN, _KEY_LEFT, _KEY_RIGHT = 103, 108, 105, 106
_KEY_PAGEUP, _KEY_PAGEDOWN = 104, 109
_KEY_LEFTCTRL, _KEY_RIGHTCTRL = 29, 97
_KEY_HOME, _KEY_END, _KEY_INSERT = 102, 107, 110
_CTRL = {_KEY_LEFTCTRL, _KEY_RIGHTCTRL}

# command index -> (key for +, key for -)
_BINDINGS = (
    (_KEY_UP, _KEY_DOWN),          # vx
    (_KEY_LEFT, _KEY_RIGHT),       # vy (left is +y)
    (_KEY_PAGEUP, _KEY_PAGEDOWN),  # wz (PageUp is counter-clockwise)
)
_KEYS = {key for pair in _BINDINGS for key in pair}
# Base height: key -> step (+1 / -1); Insert resets to nominal.
_HEIGHT_KEYS = {_KEY_HOME: 1, _KEY_END: -1}
_TRACKED = _KEYS | _CTRL | set(_HEIGHT_KEYS) | {_KEY_INSERT}
# Ctrl + key -> motion (GaitController._MOTIONS)
_MOTION_KEYS = {_KEY_PAGEUP: 'twist', _KEY_PAGEDOWN: 'legs_play'}

RESCAN_SEC = 2.0


def _eviocgbit_key(length):
    # _IOC(_IOC_READ, 'E', 0x20 + EV_KEY, length)
    return (2 << 30) | (length << 16) | (ord('E') << 8) | (0x20 + _EV_KEY)


def _eviocgname(length):
    return (2 << 30) | (length << 16) | (ord('E') << 8) | 0x06


def _is_keyboard(fd):
    """Has the arrow and PageUp/PageDown keys (skips mice, power buttons, gamepads)."""
    bits = array.array('B', [0] * 96)  # KEY_MAX 0x2ff -> 96 bytes
    fcntl.ioctl(fd, _eviocgbit_key(len(bits)), bits)
    has = lambda code: bits[code // 8] >> (code % 8) & 1
    return all(has(code) for code in _KEYS)


def _name(fd):
    buf = array.array('B', [0] * 128)
    fcntl.ioctl(fd, _eviocgname(len(buf)), buf)
    return buf.tobytes().split(b'\0', 1)[0].decode(errors='replace')


class Keyboard:

    def __init__(self, logger, max_command):
        """max_command: magnitudes (vx, vy, wz) sent while the key is held, or a pair
        (positive, negative) of them when the two directions differ."""
        self.logger = logger
        self.positive, self.negative = command_magnitudes(max_command)
        self._lock = threading.Lock()
        self._held = {}        # fd -> set of held keys on that keyboard
        self._devices = {}     # fd -> path
        self._motion_requested = None
        self._height_steps = 0  # since the last take_height_request()
        self._height_reset = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.logger.info('Keyboard: arrows Up/Down forward/back, Left/Right sideways, '
                         'PageUp/PageDown turn left/right (hold the key), Ctrl+PageUp twist, '
                         'Ctrl+PageDown legs_play, Home/End base height up/down, Insert nominal height')

    def command(self) -> np.ndarray:
        """Current (vx, vy, wz) from the keys held right now."""
        with self._lock:
            held = set().union(*self._held.values())
        if held & _CTRL:
            held -= set(_MOTION_KEYS)  # Ctrl+PageUp / Ctrl+PageDown are motions
        state = np.array([(plus in held) - (minus in held) for plus, minus in _BINDINGS],
                         dtype=np.float32)
        return np.where(state > 0, self.positive, np.where(state < 0, -self.negative, 0.0)).astype(np.float32)

    def take_height_request(self):
        """(steps, reset) since the last call: Home presses minus End presses, and
        whether Insert was pressed (back to the nominal height, steps after it count)."""
        with self._lock:
            request = (self._height_steps, self._height_reset)
            self._height_steps, self._height_reset = 0, False
        return request

    def take_motion_request(self):
        """Name of the motion requested since the last call (Ctrl+PageUp /
        Ctrl+PageDown), or None."""
        with self._lock:
            requested, self._motion_requested = self._motion_requested, None
        return requested

    def shutdown(self):
        self._stop.set()

    def _scan(self):
        """Open keyboards that are not open yet."""
        opened = set(self._devices.values())
        for path in sorted(glob.glob('/dev/input/event*')):
            if path in opened:
                continue
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            except OSError:
                continue
            try:
                keyboard = _is_keyboard(fd)
            except OSError:
                keyboard = False
            if not keyboard:
                os.close(fd)
                continue
            self.logger.info(f'Keyboard connected: {path} ({_name(fd)})')
            with self._lock:
                self._devices[fd] = path
                self._held[fd] = set()

    def _drop(self, fd):
        with self._lock:
            path = self._devices.pop(fd, '?')
            self._held.pop(fd, None)
        os.close(fd)
        self.logger.warn(f'Keyboard lost: {path}, its keys are released')

    def _run(self):
        last_scan = 0.0
        warned = False
        while not self._stop.is_set():
            now = time.monotonic()
            if now - last_scan > RESCAN_SEC:
                self._scan()
                last_scan = now
                if not self._devices and not warned:
                    self.logger.warn('No keyboard in /dev/input (is it mounted?), command is zero')
                warned = not self._devices
            if not self._devices:
                time.sleep(0.2)
                continue

            ready, _, _ = select.select(list(self._devices), [], [], 0.2)
            for fd in ready:
                try:
                    data = os.read(fd, _EVENT.size * 64)
                except BlockingIOError:
                    continue
                except OSError:
                    self._drop(fd)
                    continue
                self._handle(fd, data)

    def _handle(self, fd, data):
        before = self.command()
        motion = None
        with self._lock:
            held = self._held[fd]
            for offset in range(0, len(data) - _EVENT.size + 1, _EVENT.size):
                _, _, kind, code, value = _EVENT.unpack_from(data, offset)
                if kind != _EV_KEY or code not in _TRACKED:
                    continue
                if value == 1 and code in _HEIGHT_KEYS:  # presses only, no autorepeat
                    self._height_steps += _HEIGHT_KEYS[code]
                elif value == 1 and code == _KEY_INSERT:
                    self._height_reset, self._height_steps = True, 0
                if value:      # 1 press, 2 autorepeat
                    # Ctrl on any keyboard counts (e.g. RustDesk and the local one).
                    ctrl = any(h & _CTRL for h in self._held.values())
                    if code in _MOTION_KEYS and value == 1 and ctrl:
                        motion = self._motion_requested = _MOTION_KEYS[code]
                    held.add(code)
                else:          # 0 release
                    held.discard(code)
        if motion is not None:
            self.logger.info(f'Keyboard: {motion} requested')
        after = self.command()
        if not np.array_equal(before, after):
            vx, vy, wz = after
            self.logger.info(f'Keyboard command: vx {vx:+.2f}  vy {vy:+.2f}  wz {wz:+.2f}')
