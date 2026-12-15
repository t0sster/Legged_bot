import mujoco
import mujoco.viewer
import os
import time
from collections import deque
import rclpy
import numpy as np
from scipy.spatial.transform import Rotation as R
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from tinker_msgs.msg import LowState, LowCmd, MotorCmd
from rosgraph_msgs.msg import Clock # Для передачи шага моделирования в инференс

class MujocoSim(Node):
    def __init__(self, xml_path):
        super().__init__("mujoco_sim")

        self.rpy = np.zeros(3)
        self.imu_quat = np.zeros(4)
        self.ang_vel = np.zeros(3)
        self.accel = np.zeros(3)
        self.commands = np.zeros(3)
        self.positions = np.zeros(10)
        self.velocities = np.zeros(10)

        self.actions = np.zeros(10)
        # TinkerRobotCfg.initial_joint_pos (biped-mjrl, assets/zoo/robots/tinker/mjlab_cfg.py).
        self.init_ctrl = np.array([0.0, 0.0, 0.85, 1.5, 0.65, 0.0, 0.0, -0.85, -1.5, -0.65])
        self.ctrl = self.init_ctrl.copy()
        # TinkerRobotCfg.initial_root_pos z=0.3 above the plane; floor here is at z=-0.40.
        self.init_base_height = -0.10
        self._last_time = 0.0

        # TinkerMotorCfg.encoder_bias: training observes q + bias and drives the
        # joint to target - bias.
        self.encoder_bias = np.array([0.0034, -0.0900, 0.0194, -0.0050, 0.0089,
                                      0.0034, -0.0900, 0.0194, -0.0050, 0.0089])
        # Command delay (target -> motor): the nominal _DELAY_NOMINAL_MS of the
        # tinker_upd_kp_kd and tinker_imitation tasks, 18 ms -> 9 physics steps.
        self.declare_parameter('motor_delay_ms', 18.0)
        delay_ms = float(self.get_parameter('motor_delay_ms').value)
        self.delay_steps = int(round(delay_ms / 2.0))  # physics dt 2 ms
        self._ctrl_buffer = deque(maxlen=self.delay_steps + 1)

        # Firmware filters of the robot (biped_hardware): EMA with alpha 0.3 on every
        # 100 Hz sample of the gyro, the attitude and the motor velocities. The actor
        # of both tasks is trained on these filtered signals; without them the
        # imitation policy shakes. 1.0 turns the filter off.
        self.declare_parameter('firmware_alpha', 0.3)
        self.firmware_alpha = float(self.get_parameter('firmware_alpha').value)
        self.firmware_every = 5  # physics steps per 100 Hz sample
        self._fw_step = 0
        self._fw_state = None

        self.IS_ACTIONS = False

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # self._apply_training_solver_settings(self.model)
        self._apply_motor_params(self.model)
        self.data = mujoco.MjData(self.model)

        # Base COM shift [x forward, y left, z up] in m, base_link frame. Training
        # (base_pseudo_inertia, t_range) shifts the "torso" COM by up to +-0.10 m per
        # axis, mass and inertia about the COM unchanged. torso is base_link rotated
        # 180 deg about z, so the shift in the torso frame is (-x, -y, z).
        self.declare_parameter('base_com_offset', [0.0, 0.0, 0.0])
        com_offset = np.array(self.get_parameter('base_com_offset').value, dtype=float)
        self.model.body_ipos[self.model.body('torso').id] += com_offset * [-1.0, -1.0, 1.0]
        mujoco.mj_setConst(self.model, self.data)
        self.get_logger().info(f'Base COM offset (base_link frame): {com_offset.tolist()} m')
        self.get_logger().info(f'Motor delay {self.delay_steps * 2} ms, '
                               f'firmware filter alpha {self.firmware_alpha}')

        self.cmd_subscriber = self.create_subscription(
            LowCmd,
            '/low_level_cmd',
            self.cmd_callback,
            10
        )

        self.state_publisher = self.create_publisher(
            LowState,
            '/low_level_state',
            10
        )

        # В инференесе не создаётся листенер, он автоматически подписывается на симуляционное время
        self.clock_publisher = self.create_publisher(Clock, '/clock', 10)


    # TinkerMotorCfg (mj_biped/assets/zoo/robots/tinker/mjlab_cfg.py): armature,
    # viscous damping, frictionloss. mjlab writes them into the joints at start-up
    # (the training MJCF has zeros there); tinker_new.xml has none either, and
    # without them the joints are far too light and the imitation policy shakes.
    _MOTOR_PARAMS = {
        'yaw':   (0.0001,  0.00015, 0.06376),
        'roll':  (0.02428, 0.00055, 0.20956),
        'pitch': (0.01508, 0.20577, 0.20281),
        'knee':  (0.00716, 0.12399, 0.108),
        'ankle': (0.0001,  0.02544, 0.05319),
    }

    def _apply_motor_params(self, model):
        for side in ('l', 'r'):
            for joint, (armature, damping, friction) in self._MOTOR_PARAMS.items():
                dof = model.joint(f'joint_{side}_{joint}').dofadr[0]
                model.dof_armature[dof] = armature
                model.dof_damping[dof] = damping
                model.dof_frictionloss[dof] = friction

    def _firmware_filter(self, gyro, quat, velocities):
        """EMA of the robot firmware, updated at 100 Hz and held in between."""
        if self._fw_state is None:
            self._fw_state = [gyro.copy(), quat.copy(), velocities.copy()]
        elif self._fw_step % self.firmware_every == 0:
            a = self.firmware_alpha
            g, q, v = self._fw_state
            if np.dot(q, quat) < 0.0:  # same hemisphere before averaging
                quat = -quat
            g += a * (gyro - g)
            q += a * (quat - q)
            q /= np.linalg.norm(q)
            v += a * (velocities - v)
        self._fw_step += 1
        return (state.copy() for state in self._fw_state)

    def cmd_callback(self, msg: LowCmd):
        cmd = [msg.motor_cmd[i].position for i in range(10)]
        for i in range(5):
            self.actions[i]     = cmd[i]
            self.actions[i + 5] = cmd[i + 5]

        # Position actuator: force = kp * (ctrl - q) - kd * dq.
        kp = np.array([msg.motor_cmd[i].kp for i in range(10)])
        kd = np.array([msg.motor_cmd[i].kd for i in range(10)])
        self.model.actuator_gainprm[:, 0] = kp
        self.model.actuator_biasprm[:, 1] = -kp
        self.model.actuator_biasprm[:, 2] = -kd
        self.IS_ACTIONS = True


    def publish_state(self):
        msg = LowState()
        sim_time = float(self.data.time)
        msg.timestamp_state.sec = int(sim_time)
        msg.timestamp_state.nanosec = int((sim_time % 1.0) * 1e9)
        msg.imu_state.gyroscope = self.ang_vel
        msg.imu_state.accelerometer = self.accel
        msg.imu_state.rpy = self.rpy
        msg.imu_state.quaternion = self.imu_quat

        for i in range(10):
            msg.motor_state[i].position = float(self.positions[i])
            msg.motor_state[i].velocity = float(self.velocities[i])
            msg.motor_state[i].torque = float(self.data.actuator_force[i])

        self.state_publisher.publish(msg)


    def apply_init_pose(self):
        self.data.qpos[2] = self.init_base_height
        self.data.qpos[7:17] = self.init_ctrl.copy()
        self.data.ctrl[:] = self.init_ctrl.copy()
        self.ctrl = self.init_ctrl.copy()
        self.actions = self.init_ctrl.copy()
        self._ctrl_buffer.clear()
        self._fw_state = None
        self._fw_step = 0
        self.IS_ACTIONS = False
        mujoco.mj_forward(self.model, self.data)


    def control_loop(self):
        try:
            # The viewer's own Reset/Backspace resets data directly (outside this
            # loop), which snaps sim time back to 0 and drops qpos/ctrl to the
            # model's all-zero defaults. Catch that here and re-apply the crouched
            # init pose instead of leaving the robot in its flat zero pose.
            if self.data.time < self._last_time:
                self.apply_init_pose()

            if not self.IS_ACTIONS:
                # Manual mode: viewer sliders drive data.ctrl directly — don't overwrite.
                # Sync self.ctrl so there's no jump when policy takes over.
                self.ctrl = self.data.ctrl.copy()
            else:
                # No ctrl clipping: training actuators are ctrllimited=False.
                self._ctrl_buffer.append(self.actions - self.encoder_bias)
                self.ctrl = self._ctrl_buffer[0]
                self.data.ctrl[:] = self.ctrl

            if self.data.qpos[2] < -0.35:
                mujoco.mj_resetData(self.model, self.data)
                self.apply_init_pose()
            mujoco.mj_step(self.model, self.data)
            self._last_time = self.data.time

            # Observations, filtered like the robot firmware does.
            self.ang_vel, self.imu_quat, self.velocities = self._firmware_filter(
                self.data.sensor('angular-velocity').data.copy(),
                self.data.sensor('orientation').data.copy(),  # [w, x, y, z]
                self.data.qvel[6:16].copy())
            w, x, y, z = self.imu_quat
            self.accel   = self.data.sensor('linear-acceleration').data.copy()

            # scipy wants the quaternion as [x, y, z, w], the IMU sensor gives [w, x, y, z].
            self.rpy = R.from_quat([x, y, z, w]).as_euler('xyz', degrees=False).astype(np.float32)
       
            self.positions = self.data.qpos[7:17] + self.encoder_bias
            
            self.publish_state()
            self.publish_clock()

        except Exception as e:
            print(f'sim2sim control loop error: {e}')


    def publish_clock(self):
        sim_time = float(self.data.time)
        msg = Clock()
        msg.clock.sec = int(sim_time)
        msg.clock.nanosec = int((sim_time % 1.0) * 1e9)
        self.clock_publisher.publish(msg)

    def shutdown(self):
        self.destroy_node()


if __name__ == "__main__":
    rclpy.init()
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        xml_path = os.path.join(current_dir, "xml", "world.xml")

        # model = mujoco.MjModel.from_xml_path(xml_path)
        # data = mujoco.MjData(model)

        mujoco_sim = MujocoSim(xml_path)
        mujoco_sim.apply_init_pose()

        executor = MultiThreadedExecutor()
        executor.add_node(mujoco_sim)

        sim_dt = float(mujoco_sim.model.opt.timestep)

        print('executor started')
        # with mujoco.viewer.launch(mujoco_sim.model, mujoco_sim.data) as viewer:
        viewer = mujoco.viewer.launch_passive(mujoco_sim.model, mujoco_sim.data)

        viewer.cam.lookat[:] = [0, 0, 0]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 135

        print('viewer started')

        last_print_time = time.time()

        # sim_dt = float(mujoco_sim.model.opt.timestep)

        while viewer.is_running():
            step_start = time.perf_counter()
            mujoco_sim.control_loop()
            executor.spin_once(timeout_sec=0)
            viewer.sync()
            
            elapsed = time.perf_counter() - step_start
            if elapsed < sim_dt:
                time.sleep(sim_dt - elapsed)
                
            # time.sleep(0.01)
            # current_time = time.time()

            # if current_time - last_print_time >= 3.0:
            #     print("Positions:", mujoco_sim.positions[2])
            #     print("Velocities:", mujoco_sim.velocities[2])
            #     print("Ctrl:", mujoco_sim.data.ctrl[2])
            #     last_print_time = current_time

    except Exception as e:
        print(f"Simulator script error: {e}")

    finally:
        if 'mojoco_sim' in locals():
            mujoco_sim.shutdown()
        rclpy.shutdown()
