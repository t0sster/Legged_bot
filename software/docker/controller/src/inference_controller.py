import os
from collections import deque

import numpy as np
import onnxruntime as ort
from rclpy.node import Node


class InferenceController:
    """ONNX actor of the Mjlab-Tinker-Upd-Kp-Kd task (biped-mjrl, tasks/tinker_upd_kp_kd)."""

    def __init__(self, node: Node, model_dir: str, model_name: str):
        self.node = node

        self.model_file = os.path.join(model_dir, model_name)
        if not os.path.isfile(self.model_file):
            available = sorted(
                os.path.relpath(os.path.join(root, f), model_dir)
                for root, _, files in os.walk(model_dir) for f in files if f.endswith('.onnx'))
            raise FileNotFoundError(
                f'{self.model_file} not found; models in {model_dir}: {available}')
        self.node.get_logger().info(f'Policy file: {self.model_file}')

        self.load_config()

        self.policy_session = ort.InferenceSession(self.model_file)
        self.policy_input_name = self.policy_session.get_inputs()[0].name
        self.policy_output_name = self.policy_session.get_outputs()[0].name

        input_info = self.policy_session.get_inputs()[0]
        self.node.get_logger().info(
            f'ONNX loaded: input={self.policy_input_name} shape={input_info.shape}')
        # Imitation policies trained with the base height command (biped-mjrl
        # tinker_imitation since 2026-12-15) take one more input.
        sizes = {self.observations_size: False, self.observations_size + 1: True}
        if input_info.shape[-1] not in sizes:
            raise ValueError(
                f'{self.model_file} takes {input_info.shape[-1]} inputs, the controller builds '
                f'{self.observations_size} or, with the base height command, '
                f'{self.observations_size + 1} ({self.history_length}-frame history)')
        self.has_height_input = sizes[input_info.shape[-1]]
        if self.has_height_input:
            self.observations_size += 1
        self.node.get_logger().info(
            'Base height command: ' + ('policy input' if self.has_height_input
                                       else 'not an input of this policy'))

        self.actions = np.zeros(self.actions_size, dtype=np.float32)
        self._filtered_target = None
        self.observations = np.zeros(self.observations_size, dtype=np.float32)
        # term name -> last history_length frames, oldest first
        self._history = {}

        self.node.get_logger().info('Inference controller initialised')

    def load_config(self):
        # Values from TinkerRobotCfg (mj_biped/assets/zoo/robots/tinker/mjlab_cfg.py)
        # and tinker_upd_kp_kd/env_factory.py, see also params/env.yaml of the training run.
        self.joint_names = [
            'joint_l_yaw', 'joint_l_roll', 'joint_l_pitch', 'joint_l_knee', 'joint_l_ankle',
            'joint_r_yaw', 'joint_r_roll', 'joint_r_pitch', 'joint_r_knee', 'joint_r_ankle',
        ]
        self.init_joint_angles = np.array(
            [0.0, 0.0, 0.85, 1.5, 0.65,
             0.0, 0.0, -0.85, -1.5, -0.65], dtype=np.float32)
        # _ACTION_SCALE: 0.8 for every joint, use_default_offset=True.
        self.action_scale = 0.8
        self.actions_size = 10
        # _HISTORY_LENGTH frames of base_ang_vel, projected_gravity, joint_pos, joint_vel
        # and actions; velocity_commands, base_height_command (if the model has it)
        # and gait_phase are single frames.
        self.history_length = 5
        self.observations_size = self.history_length * (3 + 3 + 10 + 10 + 10) + 3 + 2  # 185 (+1)
        # _ACTION_FILTER_BETA: low-pass filter on the joint targets, once per step,
        # starting from the measured joint positions (FilteredJointPositionAction).
        self.action_filter_beta = 0.6
        # decimation(10) * physics dt(0.002s) = 0.02s -> 50 Hz.
        self.loop_frequency = 50

    def reset(self):
        """Start over as after a reset in training: no history, last action zero.

        The target filter keeps its state: it smooths the hand-over from another policy.
        """
        self._history = {}
        self.actions = np.zeros(self.actions_size, dtype=np.float32)

    def _stacked(self, name: str, frame: np.ndarray) -> np.ndarray:
        """Push the newest frame of a term and return its history, oldest first.

        Like mjlab's CircularBuffer: the first frame fills the whole history.
        """
        history = self._history.get(name)
        if history is None:
            history = self._history[name] = deque([frame] * self.history_length,
                                                  maxlen=self.history_length)
        else:
            history.append(frame)
        return np.concatenate(history)

    def compute_observation(
        self,
        base_ang_vel: np.ndarray,       # (3,) base_link frame
        projected_gravity: np.ndarray,  # (3,) base_link frame
        velocity_command: np.ndarray,   # (3,) filtered command
        base_height: float,             # m, rate-limited (used if has_height_input)
        joint_pos: np.ndarray,          # (10,) relative to init_joint_angles
        joint_vel: np.ndarray,          # (10,)
        last_action: np.ndarray,        # (10,)
        gait_phase: np.ndarray,         # (2,)
    ):
        # Actor term order of tinker_upd_kp_kd/env_factory.py (tinker_imitation adds
        # base_height_command right after velocity_commands); history terms are
        # term-major, [t-4, ..., t] within each term.
        self.observations = np.concatenate([
            self._stacked('base_ang_vel', np.array(base_ang_vel, dtype=np.float32)),
            self._stacked('projected_gravity', np.array(projected_gravity, dtype=np.float32)),
            velocity_command,
            np.array([base_height] if self.has_height_input else [], dtype=np.float32),
            self._stacked('joint_pos', np.array(joint_pos, dtype=np.float32)),
            self._stacked('joint_vel', np.array(joint_vel, dtype=np.float32)),
            self._stacked('actions', np.array(last_action, dtype=np.float32)),
            gait_phase,
        ]).astype(np.float32)

    def compute_actions(self):
        output = self.policy_session.run(
            [self.policy_output_name],
            {self.policy_input_name: self.observations.reshape(1, -1)},
        )
        self.actions = np.asarray(output[0], dtype=np.float32).flatten()

    def filter_targets(self, target: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """filtered += beta * (target - filtered); starts at the measured positions."""
        if self._filtered_target is None:
            self._filtered_target = np.array(measured, dtype=np.float32)
        self._filtered_target = (self._filtered_target
                                 + self.action_filter_beta * (target - self._filtered_target))
        return self._filtered_target.astype(np.float32)
