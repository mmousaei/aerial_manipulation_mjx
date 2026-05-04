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
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool

# Set ACADOS environment variables at script startup
os.environ['ACADOS_SOURCE_DIR'] = '/tmp/acados'
if 'LD_LIBRARY_PATH' in os.environ:
    os.environ['LD_LIBRARY_PATH'] = '/tmp/acados/lib:' + os.environ['LD_LIBRARY_PATH']
else:
    os.environ['LD_LIBRARY_PATH'] = '/tmp/acados/lib'

# Import MPPI and MPC controllers
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import mujoco
from controllers.mppi_controller import MPPIController, MPPIConfig
from controllers.mpc_controller import MPCController

class MPPIControllerROS2Node(Node):
    def __init__(self):
        super().__init__('mppi_controller_node')
        
        # Initialize state variables
        self.current_state_13d = np.zeros(13)  # [pos(3), vel(3), quat(4), ang_vel(3)]
        self.target_state_13d = np.array([-1.5, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.mppi_activated = False
        
        # Initialize MuJoCo model and controllers
        self.init_controllers()
        
        # Initialize ROS 2 publishers and subscribers
        self.init_ros2_interface()
        
        # Initialize network bridge to ROS 1
        self.init_network_bridge()
        
        # Start MPPI planning loop
        self.mppi_thread = threading.Thread(target=self.mppi_planning_loop)
        self.mppi_thread.daemon = True
        self.mppi_thread.start()
        
        self.get_logger().info("MPPI Controller ROS 2 Node initialized successfully")
    
    def init_controllers(self):
        """Initialize MuJoCo model and MPPI/MPC controllers"""
        try:
            # Load MuJoCo model (use the same model as hybrid stack)
            xml_path = "envs/assets/hexarotor_from_gazebo.xml"
            self.mujoco_model = mujoco.MjModel.from_xml_path(xml_path)
            self.mujoco_data = mujoco.MjData(self.mujoco_model)
            # Sanity: expect 6D wrench actuator layout
            if self.mujoco_model.nu != 6:
                self.get_logger().error(f"Invalid actuator layout: nu={self.mujoco_model.nu} (expected 6)")
                raise RuntimeError("MuJoCo model must have 6 actuators (Fx,Fy,Fz,Mx,My,Mz)")
            
            # Initialize MPPI controller with config
            mppi_config = MPPIConfig(
                horizon=20,
                num_samples=1024,
                temperature=3.0,
                noise_std_f=0.6,
                noise_std_moment=0.006,
                position_weight=6000.0,
                velocity_weight=80.0,
                orientation_weight=30000.0,
                angular_velocity_weight=100.0,
                control_weight=1.5,
                terminal_weight=6000.0,
                control_smoothing_alpha=0.9
            )
            self.mppi_controller = MPPIController(mppi_config, self.mujoco_model, self.mujoco_data)
            
            # Initialize MPC controller with parameters
            mpc_params = {
                "dt": 0.01,
                "horizon": 20,
                "mass": 1.0,
                "gravity": 9.81,
                "inertia": [0.1, 0.1, 0.1],  # Ixx, Iyy, Izz
                "tracking_weight_pos": 100,  # Position tracking weight
                "tracking_weight_vel": 1,  # Velocity tracking weight
                "tracking_weight_att": 150,  # Attitude tracking weight
                "tracking_weight_ang_vel": 5,  # Angular velocity tracking weight
                "control_weight": 0.3,  # Control effort weight
                "terminal_weight": 1000,  # Terminal cost weight
                "max_force": 100.0,  # Maximum force limit
                "max_torque": 10.0  # Maximum torque limit
            }
            self.mpc_controller = MPCController(mpc_params)
            
            self.get_logger().info("Controllers initialized successfully")
        except Exception as e:
            self.get_logger().error(f"Failed to initialize controllers: {e}")
            sys.exit(1)
    
    def init_ros2_interface(self):
        """Initialize ROS 2 publishers and subscribers"""
        # ROS 2 publishers (these will publish to ROS 1 via network bridge)
        self.mpc_target_pub = self.create_publisher(PoseStamped, '/mpc/target', 10)
        self.mppi_debug_pub = self.create_publisher(PoseStamped, '/mppi_debug/target', 10)
        
        self.get_logger().info("ROS 2 interface initialized")
    
    def init_network_bridge(self):
        """Initialize network bridge to ROS 1"""
        try:
            # Create UDP socket to receive ROS 1 messages
            self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp_socket.bind(('0.0.0.0', 9091))  # Listen on port 9091
            self.udp_socket.setblocking(False)
            
            # Start network listener thread
            self.network_thread = threading.Thread(target=self.network_listener)
            self.network_thread.daemon = True
            self.network_thread.start()
            
            self.get_logger().info("Network bridge initialized on port 9091")
        except Exception as e:
            self.get_logger().error(f"Failed to initialize network bridge: {e}")
    
    def network_listener(self):
        """Listen for ROS 1 messages via UDP"""
        while rclpy.ok():
            try:
                # Try to receive data
                data, addr = self.udp_socket.recvfrom(4096)
                message = json.loads(data.decode())
                
                # Handle different message types
                if message.get('type') == 'odometry':
                    self.handle_odometry_message(message['data'])
                elif message.get('type') == 'activate':
                    self.handle_activate_message(message['data'])
                elif message.get('type') == 'target':
                    self.handle_target_message(message['data'])
                    
            except socket.error:
                # No data available, continue
                time.sleep(0.01)
            except Exception as e:
                self.get_logger().warn(f"Error processing network message: {e}")
                time.sleep(0.01)
    
    def handle_odometry_message(self, data):
        """Handle odometry message from ROS 1"""
        try:
            # Extract position
            self.current_state_13d[0:3] = [data['position']['x'], 
                                            data['position']['y'], 
                                            data['position']['z']]
            
            # Extract velocity
            self.current_state_13d[3:6] = [data['velocity']['x'], 
                                          data['velocity']['y'], 
                                          data['velocity']['z']]
            
            # Extract quaternion
            self.current_state_13d[6:10] = [data['orientation']['w'],
                                            data['orientation']['x'],
                                            data['orientation']['y'],
                                            data['orientation']['z']]
            
            # Extract angular velocity
            self.current_state_13d[10:13] = [data['angular_velocity']['x'],
                                            data['angular_velocity']['y'],
                                            data['angular_velocity']['z']]
            
            # self.get_logger().info(f"Received odometry: pos=[{self.current_state_13d[0]:.2f}, {self.current_state_13d[1]:.2f}, {self.current_state_13d[2]:.2f}]")
        except Exception as e:
            self.get_logger().error(f"Error handling odometry message: {e}")
    
    def handle_activate_message(self, data):
        """Handle activation message from ROS 1"""
        try:
            self.mppi_activated = data['data']
            self.get_logger().info(f"MPPI {'activated' if self.mppi_activated else 'deactivated'}")
        except Exception as e:
            self.get_logger().error(f"Error handling activate message: {e}")
    
    def handle_target_message(self, data):
        """Handle target message from ROS 1"""
        try:
            # Extract position
            self.target_state_13d[0:3] = [data['position']['x'], 
                                          data['position']['y'], 
                                          data['position']['z']]
            
            # Extract quaternion
            self.target_state_13d[6:10] = [data['orientation']['w'],
                                          data['orientation']['x'],
                                          data['orientation']['y'],
                                          data['orientation']['z']]
            
            self.get_logger().info(f"MPPI target updated: pos=[{self.target_state_13d[0]:.2f}, {self.target_state_13d[1]:.2f}, {self.target_state_13d[2]:.2f}]")
        except Exception as e:
            self.get_logger().error(f"Error handling target message: {e}")
    
    def run_mppi_planning(self):
        """Run MPPI planning and get next target plus diagnostics"""
        if not self.mppi_activated:
            return None
        
        try:
            # Convert NumPy arrays to JAX arrays for MPPI
            import jax.numpy as jnp
            current_state_jax = jnp.array(self.current_state_13d, dtype=jnp.float32)
            target_state_jax = jnp.array(self.target_state_13d, dtype=jnp.float32)
            
            # Get optimal control from MPPI
            # Use a consistent planning dt
            planning_dt = 0.1
            t0 = time.time()
            optimal_control = self.mppi_controller.get_control(
                current_state_jax, 
                target_state_jax,
                planning_dt  # MPPI planning dt
            )
            planning_ms = (time.time() - t0) * 1000.0
            
            # Forward simulate to get next target
            next_target, u0 = self.forward_simulate_target(optimal_control)
            
            # Compute simple diagnostics
            try:
                stage_cost = float(self.mppi_controller._compute_stage_cost_jitted(
                    current_state_jax,
                    jnp.array(u0, dtype=jnp.float32),
                    target_state_jax
                ))
            except Exception:
                stage_cost = float('nan')
            try:
                term_cost = float(self.mppi_controller._compute_terminal_cost_jitted(
                    jnp.array(next_target, dtype=jnp.float32),
                    target_state_jax
                ))
            except Exception:
                term_cost = float('nan')
            
            return next_target, u0, planning_ms, stage_cost, term_cost
            
        except Exception as e:
            self.get_logger().error(f"MPPI planning failed: {e}")
            return None
    
    def forward_simulate_target(self, optimal_control):
        """Forward simulate n planning intervals (n=5) using first n MPPI controls; return (next_state_13d, u0)"""
        try:
            # Create temporary data for forward simulation
            temp_data = mujoco.MjData(self.mujoco_model)
            
            # Set initial state
            temp_data.qpos[:3] = self.current_state_13d[:3]  # position
            temp_data.qpos[3:7] = self.current_state_13d[6:10]  # quaternion
            # FIXED: MuJoCo qvel is [angular(3), linear(3)] - put angular first, then linear
            temp_data.qvel[:3] = self.current_state_13d[10:13]  # angular velocity
            temp_data.qvel[3:6] = self.current_state_13d[3:6]  # linear velocity
            # Ensure derived quantities are consistent before stepping
            mujoco.mj_forward(self.mujoco_model, temp_data)
            
            # Apply MPPI control (take first control from sequence)
            # Convert JAX array to NumPy if needed
            if hasattr(optimal_control, 'device'):  # JAX array
                optimal_control = np.array(optimal_control)
            
            # Extract control sequence [T,6]
            if isinstance(optimal_control, tuple):
                controls_seq = np.array(optimal_control[0])
            else:
                controls_seq = np.array(optimal_control)
            if controls_seq.ndim == 1:
                controls_seq = controls_seq.reshape(1, -1)
            # Guard shape
            if controls_seq.shape[1] < 6:
                # pad to 6 with zeros
                pad = 6 - controls_seq.shape[1]
                controls_seq = np.concatenate([controls_seq, np.zeros((controls_seq.shape[0], pad))], axis=1)
            controls_seq = controls_seq[:, :6]

            # n-step forward using first n controls (settle at 5 to avoid overreaction)
            n_forward = min(5, controls_seq.shape[0])
            u0 = controls_seq[0].copy()
            p0 = np.array(temp_data.qpos[:3])

            mujoco_dt = self.mujoco_model.opt.timestep
            planning_dt = 0.1
            num_steps = max(1, int(planning_dt / mujoco_dt))

            for i in range(n_forward):
                ui = controls_seq[i].flatten()[:6]
                temp_data.ctrl[:] = ui
                for _ in range(num_steps):
                    mujoco.mj_step(self.mujoco_model, temp_data)

            pN = np.array(temp_data.qpos[:3])
            dp = pN - p0
            uN = controls_seq[n_forward - 1]
            self.get_logger().info(
                f"[PROJ] steps={num_steps}x{n_forward} dt={planning_dt:.3f}s u0=({u0[0]:.4f},{u0[1]:.4f},{u0[2]:.4f}) uN=({uN[0]:.4f},{uN[1]:.4f},{uN[2]:.4f}) |u0|={float(np.linalg.norm(u0)):.4f} p0=({p0[0]:.4f},{p0[1]:.4f},{p0[2]:.4f}) pN=({pN[0]:.4f},{pN[1]:.4f},{pN[2]:.4f}) dp=({dp[0]:.6f},{dp[1]:.6f},{dp[2]:.6f})"
            )
            
            # Extract next state
            next_state_13d = np.concatenate([
                temp_data.qpos[:3],  # position
                # FIXED: MuJoCo qvel is [angular(3), linear(3)] - read linear from qvel[3:6], angular from qvel[:3]
                temp_data.qvel[3:6],  # linear velocity
                temp_data.qpos[3:7],  # quaternion
                temp_data.qvel[:3]   # angular velocity
            ])
            
            # Preserve simulated orientation from MuJoCo without forcing level
            return next_state_13d, u0
            
        except Exception as e:
            self.get_logger().error(f"Forward simulation failed: {e}")
            return self.current_state_13d.copy(), np.zeros(6)
    
    def publish_mpc_target(self, target_state_13d):
        """Publish MPC target as PoseStamped"""
        if target_state_13d is None:
            return
 
        # Simple EMA on target to reduce jitter
        alpha_pos = 0.9
        try:
            if not hasattr(self, '_filtered_target'):
                self._filtered_target = target_state_13d.copy()
            # Position EMA
            self._filtered_target[0:3] = (
                alpha_pos * self._filtered_target[0:3] + (1 - alpha_pos) * target_state_13d[0:3]
            )
            # Quaternion slerp (approximate using lerp + renormalize for small steps)
            q_old = np.array([self._filtered_target[6], self._filtered_target[7], self._filtered_target[8], self._filtered_target[9]])
            q_new = np.array([target_state_13d[6], target_state_13d[7], target_state_13d[8], target_state_13d[9]])
            # Ensure shortest path
            if np.dot(q_old, q_new) < 0.0:
                q_new = -q_new
            q_f = 0.9 * q_old + 0.1 * q_new
            q_f = q_f / (np.linalg.norm(q_f) + 1e-9)
            self._filtered_target[6] = q_f[0]
            self._filtered_target[7] = q_f[1]
            self._filtered_target[8] = q_f[2]
            self._filtered_target[9] = q_f[3]
            target_state_13d = self._filtered_target
        except Exception:
            pass

        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        
        # Set position
        msg.pose.position.x = target_state_13d[0]
        msg.pose.position.y = target_state_13d[1]
        msg.pose.position.z = target_state_13d[2]
        
        # Set orientation (quaternion)
        msg.pose.orientation.w = target_state_13d[6]
        msg.pose.orientation.x = target_state_13d[7]
        msg.pose.orientation.y = target_state_13d[8]
        msg.pose.orientation.z = target_state_13d[9]
        
        # Publish to ROS 2 topic
        self.mpc_target_pub.publish(msg)
        self.mppi_debug_pub.publish(msg)
        
        # Also send to ROS 1 via UDP
        try:
            target_data = {
                'type': 'mpc_target',
                'data': {
                    'position': {
                        'x': msg.pose.position.x,
                        'y': msg.pose.position.y,
                        'z': msg.pose.position.z
                    },
                    'orientation': {
                        'w': msg.pose.orientation.w,
                        'x': msg.pose.orientation.x,
                        'y': msg.pose.orientation.y,
                        'z': msg.pose.orientation.z
                    }
                }
            }
            
            # Send to host via localhost
            self.udp_socket.sendto(json.dumps(target_data).encode(), ('localhost', 9092))
            
            # self.get_logger().info(f"Published MPC target: pos=[{msg.pose.position.x:.2f}, {msg.pose.position.y:.2f}, {msg.pose.position.z:.2f}]")
        except Exception as e:
            self.get_logger().warn(f"Failed to send target to ROS 1: {e}")
    
    def mppi_planning_loop(self):
        """Main MPPI planning loop"""
        iter_idx = 0
        while rclpy.ok():
            try:
                # Run MPPI planning
                result = self.run_mppi_planning()
                
                # Publish MPC target
                if result is not None:
                    next_target, u0, planning_ms, stage_cost, term_cost = result
                    self.publish_mpc_target(next_target)
                    cur = self.current_state_13d
                    tgt = self.target_state_13d
                    self.get_logger().info(
                        f"[ITER {iter_idx}] plan={planning_ms:.1f}ms stage={stage_cost:.1f} term={term_cost:.1f} "
                        f"cur=({cur[0]:.2f},{cur[1]:.2f},{cur[2]:.2f}) tgt=({tgt[0]:.2f},{tgt[1]:.2f},{tgt[2]:.2f}) "
                        f"next=({next_target[0]:.2f},{next_target[1]:.2f},{next_target[2]:.2f}) u0=({u0[0]:.2f},{u0[1]:.2f},{u0[2]:.2f})"
                    )
                    iter_idx += 1
                
                time.sleep(0.02)  # 50 Hz
                
            except Exception as e:
                self.get_logger().error(f"Error in MPPI planning loop: {e}")
                time.sleep(0.02)

def main(args=None):
    rclpy.init(args=args)
    node = None
    
    try:
        node = MPPIControllerROS2Node()
        rclpy.spin(node)
    except KeyboardInterrupt:
        if node:
            node.get_logger().info("Shutting down MPPI Controller ROS 2 Node")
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
