"""Motion tracking policy (BeyondMimic) of biped-mjrl tasks/tinker_beyond: one clip, e.g. a dance.

The ONNX file holds the actor and the reference motion: for an input time_step it
also outputs the reference joint positions / velocities and body poses of that
frame (the frame index is clamped to the last one). The whole reference is read
out once at load time; a clip is played from frame 0 to the last frame at the
50 Hz control rate, then done is True.

Actor observation (206), term order of tinker_beyond/env_cfg.py, history terms are
term-major, [t-4, ..., t] within each term (as in the locomotion policies):
    command               20  reference joint_pos (absolute, rad) + joint_vel (rad/s)
    motion_anchor_ori_b    6  reference base_link orientation in the robot base_link
                              frame: first two columns of the rotation matrix, row-major
    base_ang_vel        5x 3
    projected_gravity   5x 3
    joint_pos           5x10  relative to the default pose
    joint_vel           5x10
    actions             5x10  last raw action
Action: target = default pose + 0.3 * action (the locomotion policies use 0.8).

The robot has no yaw reference that matches the clip's, so the reference is turned
about z at the start so that its first frame faces where the robot faces (in
training the robot starts on the reference pose, yaw within +-0.1 rad).
"""
import os
from collections import deque

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as R


class MotionTrackingPolicy:

    HISTORY_LENGTH = 5
    OBSERVATIONS_SIZE = 20 + 6 + HISTORY_LENGTH * (3 + 3 + 10 + 10 + 10)  # 206
    ACTION_SCALE = 0.3  # TinkerRobotCfg.action_scale, use_default_offset=True
    DEFAULT_JOINT_POS = np.array([0.0, 0.0, 0.85, 1.5, 0.65,
                                  0.0, 0.0, -0.85, -1.5, -0.65], dtype=np.float32)
    ANCHOR_BODY = 0  # base_link, first of the tracked bodies
    _END_SCAN_FRAMES = 250  # 5 s at 50 Hz

    def __init__(self, logger, model_dir: str, model_name: str, control_dt: float = 0.02,
                 name: str = None):
        self.logger = logger
        self.name = name or model_name
        self.model_file = os.path.join(model_dir, model_name)
        if not os.path.isfile(self.model_file):
            raise FileNotFoundError(f'{self.model_file} not found')
        self.session = ort.InferenceSession(self.model_file)
        inputs = {i.name: i.shape for i in self.session.get_inputs()}
        outputs = [o.name for o in self.session.get_outputs()]
        if inputs.get('obs', [None])[-1] != self.OBSERVATIONS_SIZE or 'time_step' not in inputs:
            raise ValueError(f'{self.model_file}: inputs {inputs}, expected obs '
                             f'[1, {self.OBSERVATIONS_SIZE}] and time_step (tinker_beyond)')
        self._outputs = outputs

        self.ref_joint_pos, self.ref_joint_vel, self.ref_anchor_quat = self._read_reference()
        self.length = len(self.ref_joint_pos)
        self.duration = self.length * control_dt
        self.logger.info(f'Motion {self.name}: {self.model_file}, {self.length} frames '
                         f'({self.duration:.2f} s)')

        self.actions = np.zeros(10, dtype=np.float32)
        self.frame = self.length  # not started
        self._history = {}
        self._align = R.identity()

    def _run(self, obs, frame):
        result = self.session.run(None, {'obs': obs.reshape(1, -1).astype(np.float32),
                                         'time_step': np.array([[frame]], dtype=np.float32)})
        return dict(zip(self._outputs, result))

    def _read_reference(self):
        """Every frame of the clip: (joint_pos, joint_vel, anchor quat wxyz)."""
        # The file does not store the clip length: frames past the end repeat the last
        # one. A clip may start on its end pose (a rest pose keyed at both ends), so the
        # length is one past the last frame that differs from the clamped one, found by
        # reading on until the frames have equalled it for _END_SCAN_FRAMES in a row.
        obs = np.zeros(self.OBSERVATIONS_SIZE, dtype=np.float32)
        keys = [k for k in self._outputs if k != 'actions']
        clamped = self._run(obs, 10 ** 7)
        frames = []
        last_different = -1
        while len(frames) - last_different <= self._END_SCAN_FRAMES and len(frames) < 10 ** 5:
            out = self._run(obs, len(frames))
            if not all(np.array_equal(out[k], clamped[k]) for k in keys):
                last_different = len(frames)
            frames.append(out)
        frames = frames[:last_different + 2]
        joint_pos = np.array([f['joint_pos'][0] for f in frames], dtype=np.float32)
        joint_vel = np.array([f['joint_vel'][0] for f in frames], dtype=np.float32)
        anchor_quat = np.array([f['body_quat_w'][0, self.ANCHOR_BODY] for f in frames])
        return joint_pos, joint_vel, anchor_quat

    @property
    def done(self) -> bool:
        return self.frame >= self.length

    def start(self, base_quat_w: R):
        """Start the clip from frame 0; base_quat_w: robot base_link orientation."""
        self.frame = 0
        self.actions = np.zeros(10, dtype=np.float32)
        self._history = {}
        robot_yaw = _yaw(base_quat_w)
        clip_yaw = _yaw(_from_wxyz(self.ref_anchor_quat[0]))
        self._align = R.from_euler('z', robot_yaw - clip_yaw)

    def anchor_ori_b(self, base_quat_w: R, frame: int) -> np.ndarray:
        reference = self._align * _from_wxyz(self.ref_anchor_quat[frame])
        matrix = (base_quat_w.inv() * reference).as_matrix()
        return matrix[:, :2].reshape(-1).astype(np.float32)

    def _stacked(self, name, frame):
        history = self._history.get(name)
        if history is None:
            history = self._history[name] = deque([frame] * self.HISTORY_LENGTH,
                                                  maxlen=self.HISTORY_LENGTH)
        else:
            history.append(frame)
        return np.concatenate(history)

    def step(self, base_ang_vel, projected_gravity, base_quat_w: R, joint_pos, joint_vel):
        """One control step on the current frame -> joint position targets (rad).

        joint_pos is absolute (rad), as measured; the frame advances by one.
        """
        f = min(self.frame, self.length - 1)
        obs = np.concatenate([
            self.ref_joint_pos[f],
            self.ref_joint_vel[f],
            self.anchor_ori_b(base_quat_w, f),
            self._stacked('base_ang_vel', np.asarray(base_ang_vel, dtype=np.float32)),
            self._stacked('projected_gravity', np.asarray(projected_gravity, dtype=np.float32)),
            self._stacked('joint_pos', np.asarray(joint_pos, dtype=np.float32) - self.DEFAULT_JOINT_POS),
            self._stacked('joint_vel', np.asarray(joint_vel, dtype=np.float32)),
            self._stacked('actions', self.actions),
        ]).astype(np.float32)
        self.actions = np.asarray(self._run(obs, f)['actions'], dtype=np.float32).flatten()
        self.frame += 1
        return (self.DEFAULT_JOINT_POS + self.ACTION_SCALE * self.actions).astype(np.float32)


def _from_wxyz(q):
    w, x, y, z = q
    return R.from_quat([x, y, z, w])


def _yaw(rotation: R) -> float:
    """Heading: direction of the body x axis in the horizontal plane."""
    m = rotation.as_matrix()
    return float(np.arctan2(m[1, 0], m[0, 0]))
