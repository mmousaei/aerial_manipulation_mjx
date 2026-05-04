#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
import numpy as np
import os
import sys
import time
import threading
import socket
import json
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, WrenchStamped
from std_msgs.msg import Bool
from builtin_interfaces.msg import Time

# Set ACADOS environment variables at script startup (kept for parity)
os.environ['ACADOS_SOURCE_DIR'] = '/tmp/acados'
if 'LD_LIBRARY_PATH' in os.environ:
    os.environ['LD_LIBRARY_PATH'] = '/tmp/acados/lib:' + os.environ['LD_LIBRARY_PATH']
else:
    os.environ['LD_LIBRARY_PATH'] = '/tmp/acados/lib'

# Import MPPI EE controller with wrenchspace integration
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import mujoco
from controllers.mppi_controller_ee_wrenchspace_jax import MPPIControllerEEJAX, MPPIEEJAXConfig


class MPPIEEWrenchspaceControllerROS2Node(Node):
    def __init__(self):
        super().__init__('mppi_controller_ee_wrenchspace_node')

        # 16D state: [pos(3), vel(3), quat(4), ang_vel(3), ee_force(3)]
        self.current_state_16d = np.zeros(16, dtype=np.float32)
        self.target_state_16d = np.array([
            -1.5, 2.0, 3.0,     # pos
            0.0, 0.0, 0.0,      # vel
            1.0, 0.0, 0.0, 0.0, # quat (wxyz)
            0.0, 0.0, 0.0,      # ang vel
            0.0, 0.0, 0.0       # desired EE force
        ], dtype=np.float32)
        self.mppi_activated = False
        # Store latest odometry timestamp for synchronized publishing
        self.latest_odom_stamp = None
        # Track if orientation target has been explicitly set (to avoid transient changes)
        self.orientation_target_set = False

        # Initialize MuJoCo model and controller
        self.init_controller()

        # ROS 2 publishers/subscribers
        self.init_ros2_interface()

        # UDP bridge to ROS 1
        self.init_network_bridge()

        # Planning loop
        self.mppi_thread = threading.Thread(target=self.mppi_planning_loop)
        self.mppi_thread.daemon = True
        self.mppi_thread.start()

        self.get_logger().info("MPPI-EE Wrenchspace Controller ROS 2 Node initialized successfully")

    def init_controller(self):
        try:
            xml_path = "envs/assets/hexarotor_from_gazebo.xml"
            self.mujoco_model = mujoco.MjModel.from_xml_path(xml_path)
            cfg = MPPIEEJAXConfig(
                horizon=15,
                num_samples=1024,
                temperature=20.0,
                noise_std_f=0.12,
                noise_std_moment=0.004,
                position_weight=195000.0,
                velocity_weight=220.0,
                orientation_weight=95000.0,
                angular_velocity_weight=920.0,
                ee_force_weight=250.0,
                control_weight=1.2,
                control_weight_moment=2.5,
                control_rate_weight=0.08,
                control_rate_weight_force=0.06,
                control_rate_weight_moment=0.12,
                terminal_weight=9000.0,
                control_smoothing_alpha=0.75,
                yaw_weight=90000.0,
                yaw_rate_weight=400.0,
                lateral_force_weight=180.0,
                hover_force_weight=600.0,
                accel_weight_horiz=0.0,
                accel_weight_vert=0.0,
                accel_gate_angle=0.05,
                early_accel_steps=0,
                early_accel_weight_scale=1.0,
                noise_force_scale_min=0.25,
                noise_force_scale_gate_angle=0.06,
                position_gate_gain=0.0,
                geom_name_ee='end_effector',
                wrenchspace_npz='data/wrenchspace_body_force3d.npz',
                wrenchspace_enable_star_clip=True,
                wrenchspace_hard_penalty=1e6,
                cheb_center_weight=0.3,
                cheb_margin_weight=0.2,
                cheb_margin_alpha=20.0,
            )
            self.mppi_controller = MPPIControllerEEJAX(cfg, self.mujoco_model, mujoco.MjData(self.mujoco_model))
            self.get_logger().info("MPPI-EE wrenchspace controller initialized")

            # Load wrenchspace artifact for clipping outgoing EE targets
            try:
                ws_path = 'data/wrenchspace_body_force3d.npz'
                ws = np.load(ws_path)
                self._A_body = ws.get('A_body', np.zeros((0, 3), dtype=np.float32)).astype(np.float32)
                b_body = ws.get('b_body', np.zeros((0,), dtype=np.float32)).astype(np.float32)
                margin = float(os.environ.get('WRENCHSPACE_MARGIN', '0.05'))
                self._b_tight = (1.0 - margin) * b_body
                total_mass = float(np.sum(self.mujoco_model.body_mass))
                self._hover_fz = total_mass * 9.81
                self.get_logger().info("Loaded wrenchspace NPZ for EE target clipping")
            except Exception as e:
                self._A_body = np.zeros((0, 3), dtype=np.float32)
                self._b_tight = np.zeros((0,), dtype=np.float32)
                self._hover_fz = 0.0
                self.get_logger().warn(f"Wrenchspace NPZ not loaded for EE target clipping: {e}")
        except Exception as e:
            self.get_logger().error(f"Failed to initialize wrenchspace controller: {e}")
            sys.exit(1)

    def init_ros2_interface(self):
        self.mpc_target_pub = self.create_publisher(PoseStamped, '/mpc/target', 10)
        self.mpc_ee_force_target_pub = self.create_publisher(WrenchStamped, '/mpc/ee_force_target', 10)
        self.mppi_debug_pub = self.create_publisher(PoseStamped, '/mppi_debug/target', 10)

        self.ee_force_target_sub = self.create_subscription(
            WrenchStamped, '/mppi/ee_force_target', self.ee_force_target_callback, 10
        )
        self.get_logger().info("ROS 2 interface initialized")

    def init_network_bridge(self):
        try:
            self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp_socket.bind(('0.0.0.0', 9091))
            self.udp_socket.setblocking(False)

            self.network_thread = threading.Thread(target=self.network_listener)
            self.network_thread.daemon = True
            self.network_thread.start()

            self.get_logger().info("Network bridge initialized on port 9091")
        except Exception as e:
            self.get_logger().error(f"Failed to initialize network bridge: {e}")

    def network_listener(self):
        while rclpy.ok():
            try:
                data, addr = self.udp_socket.recvfrom(4096)
                message = json.loads(data.decode())
                if message.get('type') == 'odometry':
                    self.handle_odometry_message(message['data'])
                elif message.get('type') == 'activate':
                    self.handle_activate_message(message['data'])
                elif message.get('type') == 'target':
                    self.handle_target_message(message['data'])
                elif message.get('type') == 'ee_force_target':
                    class _Tmp:
                        class _W:
                            class _F:
                                x = 0.0; y = 0.0; z = 0.0
                            force = _F()
                        wrench = _W()
                    tmp = _Tmp()
                    tmp.wrench.force.x = float(message['data']['force'].get('x', 0.0))
                    tmp.wrench.force.y = float(message['data']['force'].get('y', 0.0))
                    tmp.wrench.force.z = float(message['data']['force'].get('z', 0.0))
                    self.ee_force_target_callback(tmp)
            except socket.error:
                time.sleep(0.01)
            except Exception as e:
                self.get_logger().warn(f"Error processing network message: {e}")
                time.sleep(0.01)

    def handle_odometry_message(self, data):
        try:
            # Store timestamp when odometry is received (use current time if not provided)
            if 'timestamp' in data:
                # If timestamp is provided in seconds (ROS1 time)
                if isinstance(data['timestamp'], dict):
                    # ROS1 timestamp format: {'sec': int, 'nsec': int}
                    self.latest_odom_stamp = Time(sec=data['timestamp'].get('sec', 0), nanosec=data['timestamp'].get('nsec', 0))
                else:
                    # Assume it's a float (seconds since epoch)
                    t = float(data['timestamp'])
                    self.latest_odom_stamp = Time(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            else:
                # Use current ROS2 time
                self.latest_odom_stamp = self.get_clock().now().to_msg()
            
            self.current_state_16d[0:3] = [data['position']['x'], data['position']['y'], data['position']['z']]
            self.current_state_16d[3:6] = [data['velocity']['x'], data['velocity']['y'], data['velocity']['z']]
            self.current_state_16d[6:10] = [data['orientation']['w'], data['orientation']['x'], data['orientation']['y'], data['orientation']['z']]
            self.current_state_16d[10:13] = [data['angular_velocity']['x'], data['angular_velocity']['y'], data['angular_velocity']['z']]
            if 'ee_force' in data:
                self.current_state_16d[13:16] = [data['ee_force'].get('x', 0.0), data['ee_force'].get('y', 0.0), data['ee_force'].get('z', 0.0)]
        except Exception as e:
            self.get_logger().error(f"Error handling odometry message: {e}")

    def handle_activate_message(self, data):
        try:
            self.mppi_activated = data['data']
            self.get_logger().info(f"MPPI-EE (wrenchspace) {'activated' if self.mppi_activated else 'deactivated'}")
        except Exception as e:
            self.get_logger().error(f"Error handling activate message: {e}")

    def handle_target_message(self, data):
        try:
            self.target_state_16d[0:3] = [data['position']['x'], data['position']['y'], data['position']['z']]
            # Mark that orientation target has been explicitly set
            self.target_state_16d[6:10] = [data['orientation']['w'], data['orientation']['x'], data['orientation']['y'], data['orientation']['z']]
            self.orientation_target_set = True
            if 'ee_force' in data:
                self.target_state_16d[13:16] = [data['ee_force'].get('x', 0.0), data['ee_force'].get('y', 0.0), data['ee_force'].get('z', 0.0)]
            self.get_logger().info(
                f"MPPI-EE (wrench) target: pos=({self.target_state_16d[0]:.2f},{self.target_state_16d[1]:.2f},{self.target_state_16d[2]:.2f}) ee=({self.target_state_16d[13]:.2f},{self.target_state_16d[14]:.2f},{self.target_state_16d[15]:.2f})"
            )
        except Exception as e:
            self.get_logger().error(f"Error handling target message: {e}")

    def ee_force_target_callback(self, msg: WrenchStamped):
        try:
            self.target_state_16d[13] = float(msg.wrench.force.x)
            self.target_state_16d[14] = float(msg.wrench.force.y)
            self.target_state_16d[15] = float(msg.wrench.force.z)
            self.publish_mpc_ee_force_target(self.target_state_16d[13:16])
        except Exception as e:
            self.get_logger().error(f"Error handling /mppi/ee_force_target: {e}")

    def run_mppi_planning(self):
        if not self.mppi_activated:
            return None
        try:
            planning_dt = 0.1
            import jax.numpy as jnp
            cur13 = jnp.array(self.current_state_16d[:13], dtype=jnp.float32)
            tgt16 = jnp.array(self.target_state_16d, dtype=jnp.float32)
            optimal_control, cost_info = self.mppi_controller.get_control(cur13, tgt16, planning_dt)
            next_target, u0 = self.forward_simulate_target(optimal_control)
            stage_cost = float('nan')
            term_cost = float('nan')
            return next_target, u0, planning_dt * 1000.0, stage_cost, term_cost, cost_info
        except Exception as e:
            self.get_logger().error(f"MPPI-EE (wrench) planning failed: {e}")
            return None

    def forward_simulate_target(self, optimal_control):
        try:
            temp_data = mujoco.MjData(self.mujoco_model)
            temp_data.qpos[:3] = self.current_state_16d[:3]
            temp_data.qpos[3:7] = self.current_state_16d[6:10]
            temp_data.qvel[:3] = self.current_state_16d[10:13]
            temp_data.qvel[3:6] = self.current_state_16d[3:6]
            mujoco.mj_forward(self.mujoco_model, temp_data)

            if isinstance(optimal_control, tuple):
                controls_seq = np.array(optimal_control[0])
            else:
                controls_seq = np.array(optimal_control)
            if controls_seq.ndim == 1:
                controls_seq = controls_seq.reshape(1, -1)
            if controls_seq.shape[1] < 6:
                pad = 6 - controls_seq.shape[1]
                controls_seq = np.concatenate([controls_seq, np.zeros((controls_seq.shape[0], pad))], axis=1)
            controls_seq = controls_seq[:, :6]

            n_forward = 5
            u0 = controls_seq[0].copy()

            mujoco_dt = self.mujoco_model.opt.timestep
            planning_dt = 0.1
            num_steps = max(1, int(planning_dt / mujoco_dt))

            for i in range(n_forward):
                ui = controls_seq[i].flatten()[:6]
                temp_data.ctrl[:] = ui
                for _ in range(num_steps):
                    mujoco.mj_step(self.mujoco_model, temp_data)

            pos3 = np.array(temp_data.qpos[:3])
            lin3 = np.array(temp_data.qvel[3:6])
            quat4 = np.array(temp_data.qpos[3:7])
            ang3 = np.array(temp_data.qvel[:3])
            ee_f = np.zeros(3, dtype=np.float32)
            next_state_16d = np.concatenate([pos3, lin3, quat4, ang3, ee_f]).astype(np.float32)
            return next_state_16d, u0
        except Exception as e:
            self.get_logger().error(f"Forward simulation failed: {e}")
            return self.current_state_16d.copy(), np.zeros(6)

    def publish_mpc_target(self, target_state_16d):
        if target_state_16d is None:
            return
        try:
            alpha_pos = 0.20
            if not hasattr(self, '_filtered_target'):
                self._filtered_target = target_state_16d.copy()
            # Follow MPPI-proposed next target position with EMA (preserve MPPI->MPC control)
            self._filtered_target[0:3] = (
                alpha_pos * self._filtered_target[0:3] + (1 - alpha_pos) * target_state_16d[0:3]
            )
            # Anchor altitude to commanded z (80% MPPI authority on position)
            try:
                alpha_z = float(os.environ.get('MPPI_Z_ALPHA', '0.8'))
            except Exception:
                alpha_z = 0.8
            self._filtered_target[2] = alpha_z * self._filtered_target[2] + (1 - alpha_z) * self.target_state_16d[2]
            # Lightly anchor x,y to commanded (80% MPPI authority on position)
            try:
                alpha_xy = float(os.environ.get('MPPI_XY_ALPHA', '0.8'))
            except Exception:
                alpha_xy = 0.8
            self._filtered_target[0] = alpha_xy * self._filtered_target[0] + (1 - alpha_xy) * self.target_state_16d[0]
            self._filtered_target[1] = alpha_xy * self._filtered_target[1] + (1 - alpha_xy) * self.target_state_16d[1]
            # Blend commanded and MPPI orientation: only blend if orientation target was explicitly set
            # This prevents attitude changes during position-only convergence
            q_old = np.array([self._filtered_target[6], self._filtered_target[7], self._filtered_target[8], self._filtered_target[9]])
            q_cmd = np.array([self.target_state_16d[6], self.target_state_16d[7], self.target_state_16d[8], self.target_state_16d[9]], dtype=np.float32)
            q_mppi = np.array([target_state_16d[6], target_state_16d[7], target_state_16d[8], target_state_16d[9]], dtype=np.float32)
            
            # Only blend orientation if it was explicitly set; otherwise keep current orientation
            if self.orientation_target_set:
                if float(np.dot(q_cmd, q_mppi)) < 0.0:
                    q_mppi = -q_mppi
                q_cmd = q_cmd / (np.linalg.norm(q_cmd) + 1e-9)
                q_mppi = q_mppi / (np.linalg.norm(q_mppi) + 1e-9)
                # Strong preference for commanded orientation (90% command, 10% MPPI)
                q_target = 0.9 * q_cmd + 0.1 * q_mppi
                q_target = q_target / (np.linalg.norm(q_target) + 1e-9)
            else:
                # If orientation not explicitly set, keep current orientation (don't let MPPI change it)
                q_target = q_old.copy()
            # Orientation feasibility clip: cap roll/pitch so that R(q)^T * [0,0,mg] is inside tightened wrenchspace
            try:
                if hasattr(self, '_A_body') and self._A_body.size > 0 and hasattr(self, '_b_tight') and self._b_tight.size > 0 and getattr(self, '_hover_fz', 0.0) > 0.0:
                    def _quat_to_R(w, x, y, z):
                        return np.array([
                            [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
                            [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
                            [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
                        ], dtype=np.float32)
                    def _yaw_from_R(R):
                        return float(np.arctan2(R[1, 0], R[0, 0]))
                    def _Rz(angle):
                        c = np.cos(angle); s = np.sin(angle)
                        return np.array([[c, -s, 0.0],[s, c, 0.0],[0.0, 0.0, 1.0]], dtype=np.float32)
                    def _axis_angle_from_R(R):
                        tr = np.trace(R)
                        cosv = np.clip(0.5*(tr - 1.0), -1.0, 1.0)
                        ang = float(np.arccos(cosv))
                        if ang < 1e-9:
                            return np.array([1.0, 0.0, 0.0], dtype=np.float32), 0.0
                        ax = np.array([
                            R[2,1] - R[1,2],
                            R[0,2] - R[2,0],
                            R[1,0] - R[0,1]
                        ], dtype=np.float32) / (2.0 * np.sin(ang))
                        n = np.linalg.norm(ax) + 1e-9
                        return ax / n, ang
                    def _quat_from_axis_angle(axis, angle):
                        axis = axis / (np.linalg.norm(axis) + 1e-9)
                        s = np.sin(angle * 0.5)
                        return np.array([np.cos(angle * 0.5), axis[0]*s, axis[1]*s, axis[2]*s], dtype=np.float32)
                    def _quat_mul(q1, q2):
                        w1,x1,y1,z1 = q1; w2,x2,y2,z2 = q2
                        return np.array([
                            w1*w2 - x1*x2 - y1*y2 - z1*z2,
                            w1*x2 + x1*w2 + y1*z2 - z1*y2,
                            w1*y2 - x1*z2 + y1*w2 + z1*x2,
                            w1*z2 + x1*y2 - y1*x2 + z1*w2
                        ], dtype=np.float32)
                    # Normalize blended target quaternion
                    q_clip_in = q_target / (np.linalg.norm(q_target) + 1e-9)
                    R_cmd = _quat_to_R(q_clip_in[0], q_clip_in[1], q_clip_in[2], q_clip_in[3])
                    yaw = _yaw_from_R(R_cmd)
                    R_yaw = _Rz(yaw)
                    R_rp = R_yaw.T @ R_cmd
                    axis, ang = _axis_angle_from_R(R_rp)
                    if ang > 1e-9:
                        mg = float(self._hover_fz)
                        w0 = np.array([0.0, 0.0, mg], dtype=np.float32)  # yaw-only tilt
                        Ad0 = self._A_body @ w0
                        # s=1 candidate
                        q_yaw = np.array([np.cos(yaw*0.5), 0.0, 0.0, np.sin(yaw*0.5)], dtype=np.float32)
                        q_rp1 = _quat_from_axis_angle(axis, ang)
                        q1 = _quat_mul(q_yaw, q_rp1)
                        R1 = _quat_to_R(q1[0], q1[1], q1[2], q1[3])
                        w1 = (R1.T @ np.array([0.0, 0.0, mg], dtype=np.float32)).astype(np.float32)
                        Ad1 = self._A_body @ w1
                        d = Ad1 - Ad0
                        mask = d > 1e-9
                        s_i = np.full_like(d, np.inf)
                        # Smoothly reserve a fraction of per-face slack from the yaw-only equilibrium
                        # allowance in [0,1]: 1 -> full slack available; 0 -> no additional tilt
                        allowance = float(os.environ.get('WS_ORIENT_SLACK', os.environ.get('WS_ORIENT_B_SCALE', os.environ.get('WS_ORIENT_SCALE', '0.40'))))
                        allowance = max(0.0, min(1.0, allowance))
                        slack = self._b_tight - Ad0
                        # Only faces that tighten with increasing tilt matter
                        s_i[mask] = (allowance * slack[mask]) / (d[mask] + 1e-12)
                        # Negative slack should not produce tilt; clamp at 0
                        s_i = np.where(slack > 0.0, np.maximum(s_i, 0.0), 0.0)
                        s = float(np.minimum(1.0, np.min(s_i))) if np.any(mask) else 1.0
                        if s < 1.0:
                            q_rp_s = _quat_from_axis_angle(axis, s * ang)
                            q_clip = _quat_mul(q_yaw, q_rp_s)
                            q_target = q_clip
            except Exception as _:
                # If any error in clipping, fall back to commanded quaternion
                pass
            if np.dot(q_old, q_target) < 0.0:
                q_target = -q_target
            # Orientation smoothing
            q_f = 0.90 * q_old + 0.10 * q_target
            q_f = q_f / (np.linalg.norm(q_f) + 1e-9)
            self._filtered_target[6] = q_f[0]
            self._filtered_target[7] = q_f[1]
            self._filtered_target[8] = q_f[2]
            self._filtered_target[9] = q_f[3]
            target_state_16d = self._filtered_target
        except Exception:
            pass
        
        # Use stored odometry timestamp if available, otherwise use current time
        if self.latest_odom_stamp is not None:
            stamp = self.latest_odom_stamp
        else:
            stamp = self.get_clock().now().to_msg()
        
        # Create messages with synchronized timestamp
        msg_mpc = PoseStamped()
        msg_mpc.header.stamp = stamp
        msg_mpc.header.frame_id = "world"
        msg_mpc.pose.position.x = float(target_state_16d[0])
        msg_mpc.pose.position.y = float(target_state_16d[1])
        msg_mpc.pose.position.z = float(target_state_16d[2])
        msg_mpc.pose.orientation.w = float(target_state_16d[6])
        msg_mpc.pose.orientation.x = float(target_state_16d[7])
        msg_mpc.pose.orientation.y = float(target_state_16d[8])
        msg_mpc.pose.orientation.z = float(target_state_16d[9])
        
        # Create separate message for mppi_debug with same timestamp
        msg_debug = PoseStamped()
        msg_debug.header.stamp = stamp
        msg_debug.header.frame_id = "world"
        msg_debug.pose.position.x = float(target_state_16d[0])
        msg_debug.pose.position.y = float(target_state_16d[1])
        msg_debug.pose.position.z = float(target_state_16d[2])
        msg_debug.pose.orientation.w = float(target_state_16d[6])
        msg_debug.pose.orientation.x = float(target_state_16d[7])
        msg_debug.pose.orientation.y = float(target_state_16d[8])
        msg_debug.pose.orientation.z = float(target_state_16d[9])
        
        self.mpc_target_pub.publish(msg_mpc)
        self.mppi_debug_pub.publish(msg_debug)
        try:
            target_data = {
                'type': 'mpc_target',
                'data': {
                    'position': {'x': msg_mpc.pose.position.x, 'y': msg_mpc.pose.position.y, 'z': msg_mpc.pose.position.z},
                    'orientation': {'w': msg_mpc.pose.orientation.w, 'x': msg_mpc.pose.orientation.x, 'y': msg_mpc.pose.orientation.y, 'z': msg_mpc.pose.orientation.z}
                }
            }
            self.udp_socket.sendto(json.dumps(target_data).encode(), ('localhost', 9092))
        except Exception as e:
            self.get_logger().warn(f"Failed to send target to ROS 1: {e}")

    def publish_mpc_ee_force_target(self, ee_force_xyz):
        try:
            alpha_f = 0.9
            if not hasattr(self, '_filtered_ee_force_target'):
                self._filtered_ee_force_target = np.array(ee_force_xyz, dtype=np.float32)
            else:
                self._filtered_ee_force_target = (
                    alpha_f * self._filtered_ee_force_target + (1 - alpha_f) * np.array(ee_force_xyz, dtype=np.float32)
                )
            f = self._filtered_ee_force_target

            # Gravity-aware star-clip of outgoing EE target (world frame)
            def _quat_to_R(w, x, y, z):
                return np.array([
                    [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
                    [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
                    [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
                ], dtype=np.float32)

            if self._A_body.size > 0 and self._b_tight.size > 0 and self._hover_fz > 0.0:
                q = self.current_state_16d[6:10]
                R = _quat_to_R(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
                f_world = np.array(f, dtype=np.float32)
                f_body = R.T @ f_world
                # Gravity equilibrium in body
                mg_world = np.array([0.0, 0.0, self._hover_fz], dtype=np.float32)
                w_eq_body = R.T @ mg_world
                # Shifted bounds b' = b_tight - A w_eq
                A = self._A_body
                b_prime = self._b_tight - (A @ w_eq_body)
                # Treat EE target as reserve delta and star-clip
                delta = f_body
                Ad = A @ delta
                denom = np.maximum(Ad, 1e-12)
                s_i = np.where(Ad > 0.0, b_prime / denom, np.inf)
                s = min(1.0, float(np.min(s_i)))
                f_body_clipped = s * delta
                f = (R @ f_body_clipped).astype(np.float32)

            msg = WrenchStamped()
            # Use stored odometry timestamp if available, otherwise use current time
            if self.latest_odom_stamp is not None:
                msg.header.stamp = self.latest_odom_stamp
            else:
                msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "world"
            msg.wrench.force.x = float(f[0])
            msg.wrench.force.y = float(f[1])
            msg.wrench.force.z = float(f[2])
            self.mpc_ee_force_target_pub.publish(msg)
            try:
                target_data = {
                    'type': 'mpc_ee_force_target',
                    'data': {
                        'force': {
                            'x': float(msg.wrench.force.x),
                            'y': float(msg.wrench.force.y),
                            'z': float(msg.wrench.force.z)
                        }
                    }
                }
                self.udp_socket.sendto(json.dumps(target_data).encode(), ('localhost', 9092))
            except Exception as e:
                self.get_logger().warn(f"Failed to send ee force target to ROS 1: {e}")
        except Exception as e:
            self.get_logger().error(f"Failed to publish /mpc/ee_force_target: {e}")

    def mppi_planning_loop(self):
        iter_idx = 0
        while rclpy.ok():
            try:
                result = self.run_mppi_planning()
                if result is not None:
                    next_target, u0, planning_ms, stage_cost, term_cost, cost_info = result
                    self.publish_mpc_target(next_target)
                    try:
                        cp = float(cost_info.get('contact_prob', 1.0))
                    except Exception:
                        cp = 1.0
                    threshold = float(os.environ.get('EE_CONTACT_PROB_THRESH', '0.05'))
                    ee_target_present = np.linalg.norm(self.target_state_16d[13:16]) > 1e-3
                    bx = float(self.current_state_16d[0])
                    q = self.current_state_16d[6:10]
                    w, x, y, z = q
                    R = np.array([
                        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
                        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
                        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
                    ], dtype=np.float32)
                    ee_world = np.array([bx, float(self.current_state_16d[1]), float(self.current_state_16d[2])]) + R[:, 0] * 0.12
                    ee_x = float(ee_world[0])
                    wall_front_x = float(os.environ.get('WALL_FRONT_X', '1.82'))
                    clearance = wall_front_x - ee_x
                    near_thresh = float(os.environ.get('EE_CLEARANCE_THRESH', '0.03'))
                    near_wall = clearance <= near_thresh
                    pos_target_mag = float(np.linalg.norm(self.target_state_16d[0:3]))
                    hold_position = pos_target_mag < 1e-3
                    gate = (cp >= threshold or near_wall) and ee_target_present and (not hold_position)
                    ee_cmd = self.target_state_16d[13:16] if gate else np.zeros(3, dtype=np.float32)
                    self.publish_mpc_ee_force_target(ee_cmd)
                    cur = self.current_state_16d
                    tgt = self.target_state_16d
                    self.get_logger().info(
                        f"[EE/WRENCH ITER {iter_idx}] plan={planning_ms:.1f}ms cur=({cur[0]:.2f},{cur[1]:.2f},{cur[2]:.2f}) tgt=({tgt[0]:.2f},{tgt[1]:.2f},{tgt[2]:.2f}) ee_tgt=({tgt[13]:.1f},{tgt[14]:.1f},{tgt[15]:.1f}) cp={cp:.2f} clr={clearance:.3f} u0=({u0[0]:.2f},{u0[1]:.2f},{u0[2]:.2f})"
                    )
                    iter_idx += 1
                else:
                    # Even when planning fails or MPPI is not activated, publish zero ee_force_target
                    # to maintain consistent publishing rate
                    self.publish_mpc_ee_force_target(np.zeros(3, dtype=np.float32))
                time.sleep(0.02)
            except Exception as e:
                self.get_logger().error(f"Error in MPPI-EE (wrench) planning loop: {e}")
                # Publish zero ee_force_target even on error
                try:
                    self.publish_mpc_ee_force_target(np.zeros(3, dtype=np.float32))
                except:
                    pass
                time.sleep(0.02)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MPPIEEWrenchspaceControllerROS2Node()
        rclpy.spin(node)
    except KeyboardInterrupt:
        if node:
            node.get_logger().info("Shutting down MPPI-EE Wrenchspace Controller ROS 2 Node")
    except Exception as e:
        if node:
            node.get_logger().error(f"Error in main: {e}")
        else:
            print(f"Error in main: {e}")
    finally:
        if node:
            try:
                node.destroy_node()
            except:
                pass
        try:
            rclpy.shutdown()
        except:
            pass


if __name__ == '__main__':
    main()


