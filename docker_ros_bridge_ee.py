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

# Set ACADOS environment variables at script startup (kept for parity)
os.environ['ACADOS_SOURCE_DIR'] = '/tmp/acados'
if 'LD_LIBRARY_PATH' in os.environ:
    os.environ['LD_LIBRARY_PATH'] = '/tmp/acados/lib:' + os.environ['LD_LIBRARY_PATH']
else:
    os.environ['LD_LIBRARY_PATH'] = '/tmp/acados/lib'

# Import MPPI EE controller
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import mujoco
from controllers.mppi_controller_ee_jax import MPPIControllerEEJAX, MPPIEEJAXConfig


class MPPIEEControllerROS2Node(Node):
    def __init__(self):
        super().__init__('mppi_controller_ee_node')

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

        self.get_logger().info("MPPI-EE Controller ROS 2 Node initialized successfully")

    def init_controller(self):
        try:
            xml_path = "envs/assets/hexarotor_from_gazebo.xml"
            self.mujoco_model = mujoco.MjModel.from_xml_path(xml_path)
            # EE-aware MPPI config
            cfg = MPPIEEJAXConfig(
                horizon=15,
                num_samples=512,
                temperature=3.0,
                noise_std_f=0.6,
                noise_std_moment=0.006,
                position_weight=6000.0,
                velocity_weight=80.0,
                orientation_weight=30000.0,
                angular_velocity_weight=100.0,
                ee_force_weight=200.0,
                control_weight=1.5,
                terminal_weight=6000.0,
                control_smoothing_alpha=0.9,
                geom_name_ee='end_effector'
            )
            self.mppi_controller = MPPIControllerEEJAX(cfg, self.mujoco_model, mujoco.MjData(self.mujoco_model))
            self.get_logger().info("MPPI-EE controller initialized")
        except Exception as e:
            self.get_logger().error(f"Failed to initialize controller: {e}")
            sys.exit(1)

    def init_ros2_interface(self):
        self.mpc_target_pub = self.create_publisher(PoseStamped, '/mpc/target', 10)
        self.mpc_ee_force_target_pub = self.create_publisher(WrenchStamped, '/mpc/ee_force_target', 10)
        self.mppi_debug_pub = self.create_publisher(PoseStamped, '/mppi_debug/target', 10)

        # Subscribe for EE force target (WrenchStamped) similar to /mppi/target Pose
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
                    # Construct minimal object to reuse callback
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
            # Position
            self.current_state_16d[0:3] = [data['position']['x'], data['position']['y'], data['position']['z']]
            # Velocity
            self.current_state_16d[3:6] = [data['velocity']['x'], data['velocity']['y'], data['velocity']['z']]
            # Orientation quaternion (w,x,y,z)
            self.current_state_16d[6:10] = [data['orientation']['w'], data['orientation']['x'], data['orientation']['y'], data['orientation']['z']]
            # Angular velocity
            self.current_state_16d[10:13] = [data['angular_velocity']['x'], data['angular_velocity']['y'], data['angular_velocity']['z']]
            # EE force (if provided by upstream), else leave as-is (default zeros)
            if 'ee_force' in data:
                self.current_state_16d[13:16] = [data['ee_force'].get('x', 0.0), data['ee_force'].get('y', 0.0), data['ee_force'].get('z', 0.0)]
        except Exception as e:
            self.get_logger().error(f"Error handling odometry message: {e}")

    def handle_activate_message(self, data):
        try:
            self.mppi_activated = data['data']
            self.get_logger().info(f"MPPI-EE {'activated' if self.mppi_activated else 'deactivated'}")
        except Exception as e:
            self.get_logger().error(f"Error handling activate message: {e}")

    def handle_target_message(self, data):
        try:
            # Position
            self.target_state_16d[0:3] = [data['position']['x'], data['position']['y'], data['position']['z']]
            # Orientation quaternion (w,x,y,z)
            self.target_state_16d[6:10] = [data['orientation']['w'], data['orientation']['x'], data['orientation']['y'], data['orientation']['z']]
            # Desired EE force (optional)
            if 'ee_force' in data:
                self.target_state_16d[13:16] = [data['ee_force'].get('x', 0.0), data['ee_force'].get('y', 0.0), data['ee_force'].get('z', 0.0)]
            self.get_logger().info(
                f"MPPI-EE target updated: pos=({self.target_state_16d[0]:.2f},{self.target_state_16d[1]:.2f},{self.target_state_16d[2]:.2f}) ee=({self.target_state_16d[13]:.2f},{self.target_state_16d[14]:.2f},{self.target_state_16d[15]:.2f})"
            )
        except Exception as e:
            self.get_logger().error(f"Error handling target message: {e}")

    def ee_force_target_callback(self, msg: WrenchStamped):
        """ROS2 subscriber for EE force target (WrenchStamped)."""
        try:
            self.target_state_16d[13] = float(msg.wrench.force.x)
            self.target_state_16d[14] = float(msg.wrench.force.y)
            self.target_state_16d[15] = float(msg.wrench.force.z)
            # Optionally also mirror immediately to MPC topic
            self.publish_mpc_ee_force_target(self.target_state_16d[13:16])
        except Exception as e:
            self.get_logger().error(f"Error handling /mppi/ee_force_target: {e}")

    def run_mppi_planning(self):
        if not self.mppi_activated:
            return None
        try:
            planning_dt = 0.1
            # JAX controller expects 13D current and 16D target
            import jax.numpy as jnp
            cur13 = jnp.array(self.current_state_16d[:13], dtype=jnp.float32)
            tgt16 = jnp.array(self.target_state_16d, dtype=jnp.float32)
            optimal_control, cost_info = self.mppi_controller.get_control(cur13, tgt16, planning_dt)
            next_target, u0 = self.forward_simulate_target(optimal_control)
            # Diagnostics not strictly necessary; skip JIT-related cost calls
            stage_cost = float('nan')
            term_cost = float('nan')
            return next_target, u0, planning_dt * 1000.0, stage_cost, term_cost, cost_info
        except Exception as e:
            self.get_logger().error(f"MPPI-EE planning failed: {e}")
            return None

    def forward_simulate_target(self, optimal_control):
        try:
            temp_data = mujoco.MjData(self.mujoco_model)

            # Set initial state from current 16D (ignore ee-force for dynamics)
            temp_data.qpos[:3] = self.current_state_16d[:3]
            temp_data.qpos[3:7] = self.current_state_16d[6:10]
            temp_data.qvel[:3] = self.current_state_16d[10:13]
            temp_data.qvel[3:6] = self.current_state_16d[3:6]
            mujoco.mj_forward(self.mujoco_model, temp_data)

            # Extract control sequence [T,6]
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

            n_forward = min(5, controls_seq.shape[0])
            u0 = controls_seq[0].copy()

            mujoco_dt = self.mujoco_model.opt.timestep
            planning_dt = 0.1
            num_steps = max(1, int(planning_dt / mujoco_dt))

            for i in range(n_forward):
                ui = controls_seq[i].flatten()[:6]
                temp_data.ctrl[:] = ui
                for _ in range(num_steps):
                    mujoco.mj_step(self.mujoco_model, temp_data)

            # Compose next 16D state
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
        # Apply simple EMA filtering to reduce jitter (match original wrapper behavior)
        try:
            alpha_pos = 0.9
            if not hasattr(self, '_filtered_target'):
                self._filtered_target = target_state_16d.copy()
            # Position EMA
            self._filtered_target[0:3] = (
                alpha_pos * self._filtered_target[0:3] + (1 - alpha_pos) * target_state_16d[0:3]
            )
            # Quaternion slerp approx via lerp + renormalize
            q_old = np.array([self._filtered_target[6], self._filtered_target[7], self._filtered_target[8], self._filtered_target[9]])
            q_new = np.array([target_state_16d[6], target_state_16d[7], target_state_16d[8], target_state_16d[9]])
            if np.dot(q_old, q_new) < 0.0:
                q_new = -q_new
            q_f = 0.9 * q_old + 0.1 * q_new
            q_f = q_f / (np.linalg.norm(q_f) + 1e-9)
            self._filtered_target[6] = q_f[0]
            self._filtered_target[7] = q_f[1]
            self._filtered_target[8] = q_f[2]
            self._filtered_target[9] = q_f[3]
            target_state_16d = self._filtered_target
        except Exception:
            pass
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.pose.position.x = float(target_state_16d[0])
        msg.pose.position.y = float(target_state_16d[1])
        msg.pose.position.z = float(target_state_16d[2])
        msg.pose.orientation.w = float(target_state_16d[6])
        msg.pose.orientation.x = float(target_state_16d[7])
        msg.pose.orientation.y = float(target_state_16d[8])
        msg.pose.orientation.z = float(target_state_16d[9])
        self.mpc_target_pub.publish(msg)
        self.mppi_debug_pub.publish(msg)
        # Mirror to ROS 1 via UDP
        try:
            target_data = {
                'type': 'mpc_target',
                'data': {
                    'position': {'x': msg.pose.position.x, 'y': msg.pose.position.y, 'z': msg.pose.position.z},
                    'orientation': {'w': msg.pose.orientation.w, 'x': msg.pose.orientation.x, 'y': msg.pose.orientation.y, 'z': msg.pose.orientation.z}
                }
            }
            self.udp_socket.sendto(json.dumps(target_data).encode(), ('localhost', 9092))
        except Exception as e:
            self.get_logger().warn(f"Failed to send target to ROS 1: {e}")

    def publish_mpc_ee_force_target(self, ee_force_xyz):
        """Publish desired EE force as WrenchStamped on /mpc/ee_force_target."""
        try:
            # Low-pass filter EE force target to reduce jitter
            alpha_f = 0.9
            if not hasattr(self, '_filtered_ee_force_target'):
                self._filtered_ee_force_target = np.array(ee_force_xyz, dtype=np.float32)
            else:
                self._filtered_ee_force_target = (
                    alpha_f * self._filtered_ee_force_target + (1 - alpha_f) * np.array(ee_force_xyz, dtype=np.float32)
                )
            f = self._filtered_ee_force_target
            msg = WrenchStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "world"
            msg.wrench.force.x = float(f[0])
            msg.wrench.force.y = float(f[1])
            msg.wrench.force.z = float(f[2])
            # Torques are unused for target; leave zeros
            self.mpc_ee_force_target_pub.publish(msg)
            # Mirror to ROS1 UDP as well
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
                    # Gate EE force target based on predicted contact probability
                    try:
                        cp = float(cost_info.get('contact_prob', 1.0))
                    except Exception:
                        cp = 1.0
                    threshold = float(os.environ.get('EE_CONTACT_PROB_THRESH', '0.05'))
                    # Only forward EE target when contact is likely OR we are near the wall, and a target was commanded
                    ee_target_present = np.linalg.norm(self.target_state_16d[13:16]) > 1e-3
                    # Estimate EE world x using base pose and body-frame offset 0.12m along +X
                    bx = float(self.current_state_16d[0])
                    q = self.current_state_16d[6:10]  # [w,x,y,z]
                    w, x, y, z = q
                    R = np.array([
                        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
                        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
                        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
                    ], dtype=np.float32)
                    ee_world = np.array([bx, float(self.current_state_16d[1]), float(self.current_state_16d[2])]) + R[:, 0] * 0.12
                    ee_x = float(ee_world[0])
                    # Wall front face x (from xml: pos.x - size.x)
                    wall_front_x = float(os.environ.get('WALL_FRONT_X', '1.82'))
                    clearance = wall_front_x - ee_x
                    near_thresh = float(os.environ.get('EE_CLEARANCE_THRESH', '0.03'))
                    near_wall = clearance <= near_thresh
                    # If position target is essentially zero (hold position), don’t forward EE force unless contact_prob is high
                    pos_target_mag = float(np.linalg.norm(self.target_state_16d[0:3]))
                    hold_position = pos_target_mag < 1e-3
                    gate = (cp >= threshold or near_wall) and ee_target_present and (not hold_position)
                    ee_cmd = self.target_state_16d[13:16] if gate else np.zeros(3, dtype=np.float32)
                    self.publish_mpc_ee_force_target(ee_cmd)
                    cur = self.current_state_16d
                    tgt = self.target_state_16d
                    self.get_logger().info(
                        f"[EE ITER {iter_idx}] plan={planning_ms:.1f}ms cur=({cur[0]:.2f},{cur[1]:.2f},{cur[2]:.2f}) tgt=({tgt[0]:.2f},{tgt[1]:.2f},{tgt[2]:.2f}) ee_tgt=({tgt[13]:.1f},{tgt[14]:.1f},{tgt[15]:.1f}) cp={cp:.2f} clr={clearance:.3f} u0=({u0[0]:.2f},{u0[1]:.2f},{u0[2]:.2f})"
                    )
                    iter_idx += 1
                time.sleep(0.02)
            except Exception as e:
                self.get_logger().error(f"Error in MPPI-EE planning loop: {e}")
                time.sleep(0.02)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = MPPIEEControllerROS2Node()
        rclpy.spin(node)
    except KeyboardInterrupt:
        if node:
            node.get_logger().info("Shutting down MPPI-EE Controller ROS 2 Node")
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


