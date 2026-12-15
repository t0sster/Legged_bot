import argparse
import os
import subprocess
import sys
import termios

import numpy as np
import rclpy
import rclpy.parameter
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from scipy.spatial.transform import Rotation as R

from .factories import InputDeviceFactory
from .gamepad import Gamepad
from .keyboard import Keyboard
from .inference_controller import InferenceController
from .motion_tracking import MotionTrackingPolicy
from .data_logger import RunLogger, state_from_msg
from tinker_msgs.msg import LowState, LowCmd, MotorCmd


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class GaitController(Node):

    # SmoothVelocityCommandCfg (tinker_upd/mdp/commands.py; the same in
    # tinker_imitation/mdp/commands.py and env_factory.py).
    _LINEAR_DEADBAND = 0.02  # m/s
    _LINEAR_WALK = 0.05
    _YAW_DEADBAND = 0.05     # rad/s
    _YAW_WALK = 0.15
    _TRANSITION_TIME = 0.2   # s

    # Phase offset 0: both tasks start from rest with the clock at phase 0.
    _GAIT_PHASE_OFFSET = 0.0

    # Base height command (imitation policies with 186 inputs, biped-mjrl
    # tinker_imitation env_factory.py: _NOMINAL_HEIGHT, _HEIGHT_RATE and
    # reference_height_range()). The policy observes the height in metres above the
    # ground; it moves to the target at _HEIGHT_RATE and starts at the nominal
    # height (start from rest). The gamepad / keyboard change the target by
    # _HEIGHT_STEP per press.
    _NOMINAL_HEIGHT = 0.27   # m
    _HEIGHT_RANGE = (0.244, 0.323)
    _HEIGHT_RATE = 0.1       # m/s
    _HEIGHT_STEP = 0.01      # m

    # The two policies share the observation (185 inputs; imitation policies
    # trained with the base height command take 186, see InferenceController),
    # the action filter, the command deadbands and the start from rest; they differ in the model, the
    # gait period and the command ranges. Models are relative to the models
    # directory (/workspace/models).
    #   rl:        biped-mjrl tasks/tinker_upd_kp_kd, TinkerRobotCfg.nominal_gait_period,
    #              lin_vel_x ±0.15, lin_vel_y ±0.1, ang_vel_z ±0.25
    #   imitation: biped-mjrl tasks/tinker_imitation, period and command grid of the
    #              reference clips (motions/tinker_motions.npz, reference_period() and
    #              reference_command_ranges()): 0.4338 s, lin_vel_x -0.273..0.364,
    #              lin_vel_y ±0.182, ang_vel_z ±0.455. Policies trained on the
    #              previous clips (0.704 s, vx -0.17..0.227) do not fit these numbers.
    # 'command' is what the gamepad / keyboard send: the edges of the training
    # ranges, as (positive, negative) magnitudes of (vx, vy, wz).
    _POLICIES = {
        'rl': {
            'model': 'locomotion_rl/policy.onnx',
            'gait_period': 0.7,
            'command': ((0.15, 0.1, 0.25), (0.15, 0.1, 0.25)),
        },
        'imitation': {
            'model': 'imitation/policy_imitation.onnx',
            'gait_period': 0.4338,
            'command': ((0.364, 0.182, 0.455), (0.273, 0.182, 0.455)),
        },
    }

    # Motions (biped-mjrl tasks/tinker_beyond, motion tracking), relative to models/.
    # Requested from the keyboard / gamepad (keyboard.py, gamepad.py): the walking
    # policy stands still (zero command) for _STAND_BEFORE_MOTION, then the clip
    # plays once and the walking policy takes over again.
    _MOTIONS = {
        'twist': 'beyond/twist/policy_model_999.onnx',          # Ctrl+PageUp, LT+A
        'legs_play': 'beyond/legs_play/policy_model_999.onnx',  # Ctrl+PageDown, LT+Y
    }
    _STAND_BEFORE_MOTION = 0.5  # s

    # Rotation imu site -> base_link (torso quat "0 0 0 1" * imu quat in tinker.xml).
    _R_BASE_IMU = np.array([[0., 1., 0.],
                            [-1., 0., 0.],
                            [0., 0., 1.]], dtype=np.float32)

    # sim_mujoco.py publishes /low_level_state, hardware_node /low_level_state_real.
    _SIM_STATE_TOPIC = '/low_level_state'
    _REAL_STATE_TOPIC = '/low_level_state_real'

    # def __init__(self, device_type: str, model_path: str):
    def __init__(self, model_path: str, use_sim: bool, policy: str, control: str = 'joy',
                 velocity_command=None, send_commands: bool = True, model_name: str = None,
                 gamepad_deadzone: float = 0.5, gait_period: float = None,
                 motion_models: dict = None, base_height: float = None):
        """policy: 'rl' or 'imitation' (see _POLICIES); model_name and gait_period
        override its model and gait period.
        control: 'joy' (gamepad), 'key' (keyboard) or 'vel' (fixed velocity_command).
        base_height: initial target base height (m), default _NOMINAL_HEIGHT."""
        self.policy = policy
        self._gait_period = gait_period or self._POLICIES[policy]['gait_period']
        # Gamepad / keyboard command (full stick deflection, held key).
        discrete_command = self._POLICIES[policy]['command']
        super().__init__(
            'gait_controller',
            parameter_overrides=[
                rclpy.parameter.Parameter(
                    'use_sim_time',
                    rclpy.parameter.Parameter.Type.BOOL,
                    use_sim)
            ]
        )

        # vx, vy (m/s), wz (rad/s); training ranges: _POLICIES[policy]['command'].
        # command_source.command() gives it every step, unless it is fixed (--vel).
        self.command_source = None
        if control == 'vel':
            self.velocity_command = np.array(velocity_command, dtype=np.float32)
        else:
            self.velocity_command = np.zeros(3, dtype=np.float32)
            if control == 'joy':
                self.command_source = Gamepad(self, discrete_command,
                                              deadzone=gamepad_deadzone)
            elif control == 'key':
                self.command_source = Keyboard(self.get_logger(), discrete_command)
            else:
                raise ValueError(f'Unknown control: {control}')
        # False (--no-cmd): the policy still runs and everything is logged
        # (commands.csv holds what it would send), but LowCmd is never published.
        self.send_commands = send_commands
        self.use_sim = use_sim
        state_topic = self._SIM_STATE_TOPIC if use_sim else self._REAL_STATE_TOPIC

        # tinker_upd_kp_kd was trained with stiffness 15, damping 0.65 (params/env.yaml);
        # 15 is also the Raspberry driver kp limit.
        # Read every step, so `ros2 param set /gait_controller kp 40.0` works at runtime.
        self.declare_parameter('kp', 15.0)
        self.declare_parameter('kd', 0.65)

        # self.device = InputDeviceFactory.get_device(device_type, node=self)
        # self.device.initialize()

        self.inference_controller = InferenceController(
            node=self, model_dir=model_path, model_name=model_name or self._POLICIES[policy]['model'])

        # Base height: target (gamepad / keyboard / --height) and the rate-limited
        # height the policy observes, which starts at the nominal height.
        self.height_target = self._clip_height(
            self._NOMINAL_HEIGHT if base_height is None else base_height)
        self.base_height = self._NOMINAL_HEIGHT
        if base_height is not None and not self.inference_controller.has_height_input:
            self.get_logger().warn('--height ignored: the policy has no base height input')

        loop_freq = float(self.inference_controller.loop_frequency)
        self._control_dt = 1.0 / loop_freq

        # 'walk' -> (request) 'stand' -> 'motion' -> 'walk'
        self._mode = 'walk'
        self._stand_steps = 0
        self.motion = None  # the requested / playing MotionTrackingPolicy
        self.motions = {}
        if self.command_source is not None:
            models = {**self._MOTIONS, **(motion_models or {})}
            self.motions = {
                name: MotionTrackingPolicy(self.get_logger(), model_path, model, self._control_dt, name)
                for name, model in models.items()}

        # Sensor state
        self.imu_quat  = np.array([1., 0., 0., 0.], dtype=np.float32)  # wxyz
        self.ang_vel   = np.zeros(3, dtype=np.float32)
        self.accel     = np.zeros(3, dtype=np.float32)
        self.rpy       = np.zeros(3, dtype=np.float32)
        self.positions = np.zeros(10, dtype=np.float32)
        self.velocities = np.zeros(10, dtype=np.float32)
        self.commands  = np.zeros(3, dtype=np.float32)

        # Command filter state
        self._cmd_target = np.zeros(3, dtype=np.float32)
        self._cmd_start = np.zeros(3, dtype=np.float32)
        self._cmd_elapsed = 0.0
        self._activity_start = 0.0
        self.gait_activity = 0.0

        self.first_state_received = False
        self._step_count = 0

        # Sources to log are chosen on the first control step (is the simulator
        # running alongside the robot?); the logger is created once every one of
        # them has sent a state, so a run never starts with empty rows.
        self._log_prefix = None
        self._log_sources = None
        self.logger = None
        self._state_msg = None
        self._sim_state_msg = None

        self.lowstate_subscriber = self.create_subscription(
            LowState, state_topic, self.lowstate_callback, 10)
        if not use_sim:
            # sim_mujoco.py also subscribes to /low_level_cmd, so with --real it
            # executes the same commands; its state is only logged for comparison.
            self.sim_state_subscriber = self.create_subscription(
                LowState, self._SIM_STATE_TOPIC, self.sim_state_callback, 10)
        self.lowcmd_publisher = self.create_publisher(
            LowCmd, '/low_level_cmd', 10)

        self.control_timer = self.create_timer(self._control_dt, self.control_loop)

    def lowstate_callback(self, msg: LowState):
        self._state_msg = msg
        imu = msg.imu_state
        self.imu_quat  = np.array(imu.quaternion,    dtype=np.float32)  # wxyz
        self.ang_vel   = np.array(imu.gyroscope,     dtype=np.float32)
        self.accel     = np.array(imu.accelerometer, dtype=np.float32)
        self.rpy       = np.array(imu.rpy,           dtype=np.float32)
        self.positions = np.array([m.position for m in msg.motor_state], dtype=np.float32)
        self.velocities = np.array([m.velocity for m in msg.motor_state], dtype=np.float32)

        if not self.first_state_received:
            self.get_logger().info('First state received — control loop active.')
            self.first_state_received = True

    def sim_state_callback(self, msg: LowState):
        self._sim_state_msg = msg

    def choose_log_sources(self):
        if self.use_sim:
            prefix, sources = 'sim', ['sim']
        elif self.count_publishers(self._SIM_STATE_TOPIC) > 0:
            prefix, sources = 'real_and_sim', ['real', 'sim']
        else:
            prefix, sources = 'real', ['real']
        if not self.send_commands:
            prefix += '_nocmd'
        return prefix, sources

    def log_states(self):
        """{source: state} for the logger, or None while a source is still silent."""
        msgs = {self._log_sources[0]: self._state_msg}
        if 'sim' in self._log_sources and self._log_sources[0] != 'sim':
            msgs['sim'] = self._sim_state_msg
        if any(msg is None for msg in msgs.values()):
            return None
        return {source: state_from_msg(msg) for source, msg in msgs.items()}

    def control_loop(self):
        try:
            if not self.first_state_received:
                return

            if self.command_source is not None:
                self.velocity_command = self.command_source.command()
                requested = self.command_source.take_motion_request()
                if requested is not None:
                    self.request_motion(requested)
                self.change_height(*self.command_source.take_height_request())

            # Motions start from the default stance: stand for _STAND_BEFORE_MOTION
            # and until the base is back at the nominal height.
            if (self._mode == 'stand'
                    and self._stand_steps * self._control_dt >= self._STAND_BEFORE_MOTION
                    and abs(self.base_height - self._NOMINAL_HEIGHT) < 1e-4):
                self.start_motion()

            self._step_count += 1
            if self._mode == 'motion':
                q_target = self.motion_step()
            else:
                if self._mode == 'stand':
                    self._stand_steps += 1
                q_target = self.walk_step(
                    self.velocity_command if self._mode == 'walk' else np.zeros(3, dtype=np.float32))

            # Same low-pass filter on the targets as in training (both policies use it).
            q_des = self.inference_controller.filter_targets(q_target, self.positions)

            if self._log_sources is None:
                self._log_prefix, self._log_sources = self.choose_log_sources()
                self.get_logger().info(f'Logging sources: {self._log_sources}, '
                                       'waiting for a state from each of them')

            states = self.log_states()
            if states is not None:
                if self.logger is None:
                    self.logger = RunLogger(self._log_prefix, self._log_sources)
                    self.get_logger().info(f'Logging to {self.logger.run_dir}')
                self.logger.log_step(step=self._step_count, sent_command=q_des, states=states)

            if self.send_commands:
                self.publish_lowcmd_action(q_des)

            if self._mode == 'motion' and self.motion.done:
                self.finish_motion()

        except Exception as e:
            self.get_logger().error(f'Control loop error: {e}')

    def walk_step(self, raw_command):
        """Walking policy (rl / imitation) -> joint targets."""
        self.update_command(raw_command)
        self.update_height(self._NOMINAL_HEIGHT if self._mode == 'stand' else self.height_target)
        self.inference_controller.compute_observation(
            base_ang_vel=self._R_BASE_IMU @ self.ang_vel,
            projected_gravity=self.projected_gravity(),
            velocity_command=self.commands,
            base_height=self.base_height,
            joint_pos=self.positions - self.inference_controller.init_joint_angles,
            joint_vel=self.velocities,
            last_action=self.inference_controller.actions,
            gait_phase=self.gait_phase_obs(),
        )
        self.inference_controller.compute_actions()
        return (self.inference_controller.actions * self.inference_controller.action_scale
                + self.inference_controller.init_joint_angles)

    def motion_step(self):
        """Motion tracking policy -> joint targets."""
        return self.motion.step(
            base_ang_vel=self._R_BASE_IMU @ self.ang_vel,
            projected_gravity=self.projected_gravity(),
            base_quat_w=self.base_rotation(),
            joint_pos=self.positions,
            joint_vel=self.velocities,
        )

    def request_motion(self, name):
        if self._mode != 'walk':
            state = 'about to start' if self._mode == 'stand' else 'playing'
            self.get_logger().info(f'{name} ignored: {self.motion.name} is {state}')
            return
        if name not in self.motions:
            self.get_logger().warn(f'Unknown motion {name}, known: {list(self.motions)}')
            return
        self.motion = self.motions[name]
        self._mode = 'stand'
        self._stand_steps = 0
        self.get_logger().info(f'{name}: standing for {self._STAND_BEFORE_MOTION} s first')

    def start_motion(self):
        self.motion.start(self.base_rotation())
        self._mode = 'motion'
        self.get_logger().info(f'{self.motion.name}: playing ({self.motion.duration:.2f} s), '
                               'velocity commands ignored')

    def finish_motion(self):
        """Back to the walking policy, started over from rest as at launch."""
        self._mode = 'walk'
        self.inference_controller.reset()
        self.commands = np.zeros(3, dtype=np.float32)
        self._cmd_target = np.zeros(3, dtype=np.float32)
        self._cmd_start = np.zeros(3, dtype=np.float32)
        self._cmd_elapsed = 0.0
        self._activity_start = 0.0
        self.gait_activity = 0.0
        # The start from rest is at the nominal height; the target is kept.
        self.base_height = self._NOMINAL_HEIGHT
        self.get_logger().info(f'{self.motion.name} done, back to the {self.policy} policy')

    def base_rotation(self):
        """base_link orientation in the world (the imu frame turned into base_link)."""
        w, x, y, z = self.imu_quat
        return R.from_quat([x, y, z, w]) * R.from_matrix(self._R_BASE_IMU.T)

    def projected_gravity(self):
        # Unit gravity in the imu frame, then rotated into base_link.
        w, x, y, z = self.imu_quat
        gravity_imu = R.from_quat([x, y, z, w]).inv().apply([0.0, 0.0, -1.0])
        return (self._R_BASE_IMU @ gravity_imu).astype(np.float32)

    def command_target(self, raw: np.ndarray):
        """(target command, gait activity) for a raw command.

        Deadbands attenuate translation and yaw independently, activity is the
        larger of the two.
        """
        target = np.array(raw, dtype=np.float32)
        linear = smoothstep(
            (np.linalg.norm(raw[:2]) - self._LINEAR_DEADBAND)
            / (self._LINEAR_WALK - self._LINEAR_DEADBAND))
        yaw = smoothstep(
            (abs(raw[2]) - self._YAW_DEADBAND) / (self._YAW_WALK - self._YAW_DEADBAND))
        target[:2] *= linear
        target[2] *= yaw
        return target, float(max(linear, yaw))

    def update_command(self, raw: np.ndarray):
        """Port of SmoothVelocityCommand.compute for a single robot.

        A new target is reached in _TRANSITION_TIME along a smoothstep.
        self.commands is the command the policy observes, self.gait_activity
        scales the gait clock.
        """
        target, activity = self.command_target(raw)

        if np.any(target != self._cmd_target):
            self._cmd_start = self.commands.copy()
            self._activity_start = self.gait_activity
            self._cmd_elapsed = 0.0
        self._cmd_target = target
        self._cmd_elapsed = min(self._cmd_elapsed + self._control_dt, self._TRANSITION_TIME)

        blend = smoothstep(self._cmd_elapsed / self._TRANSITION_TIME)
        self.commands = (self._cmd_start + (target - self._cmd_start) * blend).astype(np.float32)
        self.gait_activity = float(self._activity_start + (activity - self._activity_start) * blend)

    def _clip_height(self, height):
        return float(np.clip(height, *self._HEIGHT_RANGE))

    def change_height(self, steps: int, reset: bool):
        """Apply a gamepad / keyboard request: back to nominal, then steps of _HEIGHT_STEP."""
        if steps == 0 and not reset:
            return
        if not self.inference_controller.has_height_input:
            self.get_logger().info('Base height ignored: the policy has no base height input')
            return
        target = self._NOMINAL_HEIGHT if reset else self.height_target
        self.height_target = self._clip_height(target + steps * self._HEIGHT_STEP)
        self.get_logger().info(f'Base height target: {self.height_target:.3f} m')

    def update_height(self, target: float):
        """Port of the base height filter of SmoothVelocityCommand: move to the
        target at _HEIGHT_RATE."""
        step = self._HEIGHT_RATE * self._control_dt
        self.base_height += float(np.clip(target - self.base_height, -step, step))

    def gait_phase_obs(self):
        time_s = self._step_count * self._control_dt
        phase = 2.0 * np.pi * ((time_s / self._gait_period + self._GAIT_PHASE_OFFSET) % 1.0)
        return self.gait_activity * np.array([np.sin(phase), np.cos(phase)], dtype=np.float32)

    def publish_lowcmd_action(self, action: np.ndarray):
        kp = self.get_parameter('kp').value
        kd = self.get_parameter('kd').value

        msg = LowCmd()
        msg.motor_cmd = [MotorCmd() for _ in range(10)]

        for i in range(10):
            msg.motor_cmd[i].position = float(action[i])
            msg.motor_cmd[i].kp = float(kp)
            msg.motor_cmd[i].kd = float(kd)

        self.lowcmd_publisher.publish(msg)

    def shutdown(self):
        if isinstance(self.command_source, Keyboard):
            self.command_source.shutdown()
        if self.logger is not None:
            self.logger.finalize()
        self.destroy_node()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--sim', action='store_true', help='MuJoCo sim2sim: /low_level_state, sim time')
    mode.add_argument('--real', action='store_true', help='robot: /low_level_state_real, wall time')
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument('--rl', action='store_true',
                        help='RL locomotion policy: models/locomotion_rl/policy.onnx, gait period 0.7 s')
    policy.add_argument('--imitation', action='store_true',
                        help='imitation policy: models/imitation/policy_imitation.onnx, gait period 0.4338 s')
    control = parser.add_mutually_exclusive_group(required=True)
    control.add_argument('--joy', action='store_true',
                         help='gamepad: left stick vx/vy, right stick wz, LT+A twist, LT+Y legs_play, '
                              'D-pad up/down base height, X nominal height (joy_node, /joy)')
    control.add_argument('--key', action='store_true',
                         help='keyboard, hold the key: arrows Up/Down vx, Left/Right vy, PageUp/PageDown wz; '
                              'Ctrl+PageUp twist, Ctrl+PageDown legs_play; Home/End base height, '
                              'Insert nominal height')
    control.add_argument('--vel', nargs=3, type=float, default=None,
                         metavar=('VX', 'VY', 'WZ'),
                         help='fixed velocity command: m/s, m/s, rad/s')
    parser.add_argument('--no-joy-node', action='store_true',
                        help='do not start joy_node here (/joy comes from another machine or terminal)')
    parser.add_argument('--deadzone', type=float, default=0.5,
                        help='stick travel (0..1) before a command is sent, default 0.5')
    parser.add_argument('--policy', metavar='FILE',
                        help='other ONNX file (relative to models/) for the chosen policy type')
    parser.add_argument('--gait-period', type=float, metavar='SEC',
                        help='other gait period for the chosen policy, e.g. 0.704 for an '
                             'imitation policy trained on the clips before 2026-12-14')
    parser.add_argument('--motion-policy', metavar='NAME=FILE', action='append', default=[],
                        help='other ONNX file (relative to models/) for a motion, e.g. '
                             'twist=beyond/twist/policy_model_1500.onnx; can be repeated. '
                             f'Defaults: {GaitController._MOTIONS}')
    parser.add_argument('--height', type=float, metavar='M',
                        help='initial target base height above the ground, m '
                             f'({GaitController._HEIGHT_RANGE[0]}..{GaitController._HEIGHT_RANGE[1]}, '
                             f'default {GaitController._NOMINAL_HEIGHT}); imitation policies '
                             'with the height input only')
    parser.add_argument('--no-cmd', action='store_true',
                        help='run the policy and log everything, but do not publish LowCmd')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])

    control = 'joy' if args.joy else 'key' if args.key else 'vel'
    policy = 'rl' if args.rl else 'imitation'

    rclpy.init()
    node = GaitController(model_path='/workspace/models',
                          use_sim=args.sim, policy=policy, control=control,
                          velocity_command=args.vel,
                          send_commands=not args.no_cmd,
                          model_name=args.policy,
                          gamepad_deadzone=args.deadzone,
                          gait_period=args.gait_period,
                          motion_models=dict(m.split('=', 1) for m in args.motion_policy),
                          base_height=args.height)
    node.get_logger().info(
        f"Mode: {'sim' if args.sim else 'real'}, policy: {policy} "
        f"(gait period {node._gait_period} s), "
        f"base height target {node.height_target:.3f} m"
        f"{'' if node.inference_controller.has_height_input else ' (not a policy input)'}, "
        f"velocity command (vx, vy, wz): "
        f"{ {'joy': 'gamepad', 'key': 'keyboard'}.get(control, args.vel)}, "
        f"{'LowCmd NOT published (--no-cmd)' if args.no_cmd else 'LowCmd published'}")

    # The gamepad is read by the standard joy package; it repeats the state at 20 Hz,
    # which Gamepad uses to notice a lost pad.
    joy_node = None
    if control == 'joy' and not args.no_joy_node:
        joy_node = subprocess.Popen(['ros2', 'run', 'joy', 'joy_node', '--ros-args',
                                     '-p', 'autorepeat_rate:=20.0', '-p', 'deadzone:=0.05'])

    # Keys held for the robot would otherwise be echoed into the terminal and, after
    # exit, typed into the shell. Ctrl+C keeps working (ISIG stays on).
    tty_saved = None
    # Only from the terminal's foreground process group: from the background
    # tcsetattr stops the process with SIGTTOU.
    if (control == 'key' and sys.stdin.isatty()
            and os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()):
        tty_saved = termios.tcgetattr(sys.stdin)
        quiet = termios.tcgetattr(sys.stdin)
        quiet[3] &= ~(termios.ECHO | termios.ICANON)
        termios.tcsetattr(sys.stdin, termios.TCSANOW, quiet)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if joy_node is not None:
            joy_node.terminate()
            joy_node.wait(timeout=5)
        if tty_saved is not None:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            termios.tcsetattr(sys.stdin, termios.TCSANOW, tty_saved)
        node.shutdown()
        rclpy.try_shutdown()  # Ctrl+C already shut the context down
