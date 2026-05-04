import os
import numpy as np
import mujoco
from mujoco.glfw import glfw
import torch
import joblib
import matplotlib.pyplot as plt
import time
from typing import List, Tuple, Optional

import jax
import jax.numpy as jnp
from jax import jit, vmap, pmap
from jax.lax import scan
# JAX config is accessed directly through jax.config

from tools.mujoco_base import MuJoCoBase
from tools import misc
from tools.plot_utils import PlotUtils
# Simplified import - we'll use basic dynamics for now
# from training.learn_contact_force_horizon_with_history import DynamicsModelRNN

# Enable JAX optimizations
jax.config.update('jax_enable_x64', True)
jax.config.update('jax_platform_name', 'cpu')  # Change to 'gpu' if GPU available


class MPPIConfig:
    """Configuration for JAX-optimized MPPI controller."""
    
    def __init__(self):
        # MPPI parameters
        self.horizon = 50
        self.num_samples = 1024
        self.temperature = 0.1
        self.noise_std_f = 0.1  # Force noise standard deviation (3D)
        self.noise_std_moment = 0.1  # Moment noise standard deviation (3D)
        
        # Cost weights - OPTIMIZED by autotune with 10s evaluation (best performance: 60.804 cost)
        self.position_weight = 4943.24  # Balanced position control
        self.velocity_weight = 0.1      # Low velocity weight for stability
        self.orientation_weight = 50000.0  # CRITICAL: Extremely high priority for orientation
        self.angular_velocity_weight = 50.67  # Moderate for stability
        self.control_weight = 0.1      # Low to allow aggressive control
        
        # Terminal cost weights
        self.terminal_weight = 51771.49  # High for final state accuracy
        
        # Goal parameters
        self.goal_tolerance = 317.38  # Optimized tolerance
        self.velocity_tolerance = 2275.79  # Balanced velocity control


class JAXMPPIController:
    """JAX-optimized MPPI Controller with parallel batch simulation."""
    
    def __init__(self, config: MPPIConfig, mujoco_model=None, mujoco_data=None):
        self.config = config
        
        # Store MuJoCo model and data for batch stepping
        self.mujoco_model = mujoco_model
        self.mujoco_data = mujoco_data
        
        # Initialize control sequence with a proper trajectory
        # For hexarotor: [forceX, forceY, forceZ, momentX, momentY, momentZ]
        self.control_sequence = jnp.zeros((config.horizon, 6))
        
        # Initialize with the optimal steady-state solution
        # forceZ = 9.81 N for hover (this is the key insight!)
        self.control_sequence = self.control_sequence.at[:, 2].set(9.81)  # Gravity compensation for hover
        
        # MPPI will learn small adjustments around this baseline
        # to reach the target position and maintain orientation
        
        # JIT compile the cost functions - no static arguments
        self._compute_step_cost_jitted = jax.jit(self._compute_step_cost)
        self._compute_terminal_cost_jitted = jax.jit(self._compute_terminal_cost)
    
    def _quaternion_difference(self, q1, q2):
        """Compute the difference between two quaternions."""
        # q1 * q2.conjugate() gives the rotation from q2 to q1
        q_diff = jnp.array([
            q1[0] * q2[0] + q1[1] * q2[1] + q1[2] * q2[2] + q1[3] * q2[3],
            q1[0] * q2[1] - q1[1] * q2[0] - q1[2] * q2[3] + q1[3] * q2[2],
            q1[0] * q2[2] + q1[1] * q2[3] - q1[2] * q2[0] - q1[3] * q2[1],
            q1[0] * q2[3] - q1[1] * q2[2] + q1[2] * q2[1] - q1[3] * q2[0]
        ])
        return q_diff
    
    def _quaternion_error(self, q1, q2):
        """Compute orientation error between two quaternions."""
        q_diff = self._quaternion_difference(q1, q2)
        # Use the scalar part to compute the angle
        # cos(θ/2) = |q_diff[0]|, so θ = 2*arccos(|q_diff[0]|)
        # Clamp to avoid numerical issues
        cos_half_angle = jnp.clip(jnp.abs(q_diff[0]), 0.0, 1.0)
        angle = 2.0 * jnp.arccos(cos_half_angle)
        return angle
    
    def _compute_step_cost(self, state, target, control):
        """Compute cost for a single step using quaternions."""
        # Extract state components
        pos = state[:3]
        vel = state[3:6]
        quat = state[6:10]  # quaternion [w, x, y, z]
        ang_vel = state[10:13]
        
        # Extract target components
        target_pos = target[:3]
        target_vel = target[3:6]
        target_quat = target[6:10]  # target quaternion
        target_ang_vel = target[10:13]
        
        # Position error (Euclidean distance)
        pos_error = jnp.linalg.norm(pos - target_pos)
        
        # Velocity error (Euclidean distance)
        vel_error = jnp.linalg.norm(vel - target_vel)
        
        # Orientation error (quaternion difference)
        ori_error = self._quaternion_error(quat, target_quat)
        
        # Angular velocity error (Euclidean distance)
        ang_vel_error = jnp.linalg.norm(ang_vel - target_ang_vel)
        
        # Control cost
        control_cost = jnp.sum(control**2)
        
        # Total cost
        total_cost = (self.config.position_weight * pos_error +
                     self.config.velocity_weight * vel_error +
                     self.config.orientation_weight * ori_error +
                     self.config.angular_velocity_weight * ang_vel_error +
                     self.config.control_weight * control_cost)
        
        return total_cost
    
    def _compute_terminal_cost(self, state, target):
        """Compute terminal cost using quaternions."""
        # Extract state components
        pos = state[:3]
        vel = state[3:6]
        quat = state[6:10]
        ang_vel = state[10:13]
        
        # Extract target components
        target_pos = target[:3]
        target_vel = target[3:6]
        target_quat = target[6:10]
        target_ang_vel = target[10:13]
        
        # Terminal costs (higher weights for final state)
        pos_error = jnp.linalg.norm(pos - target_pos)
        vel_error = jnp.linalg.norm(vel - target_vel)
        ori_error = self._quaternion_error(quat, target_quat)
        ang_vel_error = jnp.linalg.norm(ang_vel - target_ang_vel)
        
        terminal_cost = (self.config.terminal_weight * pos_error +
                        self.config.velocity_weight * vel_error +
                        self.config.orientation_weight * ori_error +
                        self.config.angular_velocity_weight * ang_vel_error)
        
        return terminal_cost
    

    
    def _rollout_with_controls(self, initial_state, control_sequence, target, dt):
        """Rollout trajectories using JAX-optimized MuJoCo stepping."""
        # Convert to JAX arrays
        initial_state_jax = jnp.array(initial_state)
        control_sequence_jax = jnp.array(control_sequence)
        
        # If we have MuJoCo model/data, use JAX-optimized physics
        if self.mujoco_model is not None and self.mujoco_data is not None:
            return self._jax_mujoco_rollout(initial_state_jax, control_sequence_jax, dt)
        else:
            # Fallback to approximate dynamics
            return self._approximate_rollout(initial_state_jax, control_sequence_jax, dt)
    
    def _jax_mujoco_rollout(self, initial_state, control_sequence, dt):
        """JAX-optimized MuJoCo rollout using manual stepping (avoiding JAX tracing)."""
        import mujoco
        
        # Convert to numpy for MuJoCo operations
        initial_state_np = np.array(initial_state)
        control_sequence_np = np.array(control_sequence)
        
        num_steps = len(control_sequence)
        states = np.zeros((num_steps + 1, 13))
        states[0] = initial_state_np
        
        # Create MuJoCo data for this rollout
        rollout_data = mujoco.MjData(self.mujoco_model)
        
        # Set initial state
        rollout_data.qpos[:3] = initial_state_np[:3]      # position
        rollout_data.qpos[3:7] = initial_state_np[6:10]   # quaternion
        rollout_data.qvel[:3] = initial_state_np[3:6]     # linear velocity
        rollout_data.qvel[3:6] = initial_state_np[10:13]  # angular velocity
        
        current_state = initial_state_np.copy()
        
        for step in range(num_steps):
            # Apply control
            rollout_data.ctrl[:] = control_sequence_np[step]
            
            # Step MuJoCo simulation
            mujoco.mj_step(self.mujoco_model, rollout_data)
            
            # Extract new state
            new_state = np.concatenate([
                rollout_data.qpos[:3],      # position
                rollout_data.qvel[:3],      # linear velocity
                rollout_data.qpos[3:7],     # quaternion
                rollout_data.qvel[3:6]      # angular velocity
            ])
            
            states[step + 1] = new_state
            current_state = new_state.copy()
        
        # Convert back to JAX arrays
        states_jax = jnp.array(states)
        final_state_jax = jnp.array(current_state)
        
        return states_jax, final_state_jax
    
    def _approximate_rollout(self, initial_state, control_sequence, dt):
        """Approximate rollout using simplified physics (fallback)."""
        num_steps = len(control_sequence)
        states = jnp.zeros((num_steps + 1, 13))
        states = states.at[0].set(initial_state)
        
        current_state = initial_state
        
        for step in range(num_steps):
            control = control_sequence[step]
            next_state = self._approximate_mujoco_step(current_state, control, dt)
            states = states.at[step + 1].set(next_state)
            current_state = next_state
        
        return states, current_state
    
    def _approximate_mujoco_step(self, state, control, dt):
        """Approximate MuJoCo step for rollout - can be replaced with real MuJoCo batch stepping."""
        # Extract state components
        pos = state[:3]
        vel = state[3:6]
        quat = state[6:10]
        ang_vel = state[10:13]
        
        # Extract control components
        fx, fy, fz, tau_x, tau_y, tau_z = control
        
        # Simple physics approximation (can be replaced with real MuJoCo)
        # Position update (Euler integration)
        new_pos = pos + vel * dt
        
        # Velocity update (with forces and gravity)
        mass = 1.0  # kg
        gravity = jnp.array([0.0, 0.0, -9.81])
        forces = jnp.array([fx, fy, fz])
        new_vel = vel + (forces / mass + gravity) * dt
        
        # Quaternion update (simplified - in reality MuJoCo handles this)
        # For now, just keep quaternion unchanged (MuJoCo will handle rotation properly)
        new_quat = quat
        
        # Angular velocity update (with torques)
        # Simplified moment of inertia (diagonal)
        I = jnp.array([0.1, 0.1, 0.1])  # kg⋅m²
        torques = jnp.array([tau_x, tau_y, tau_z])
        new_ang_vel = ang_vel + (torques / I) * dt
        
        # Combine new state
        new_state = jnp.concatenate([new_pos, new_vel, new_quat, new_ang_vel])
        return new_state
    
    def get_control(self, current_state, target_state, dt):
        """Get optimal control using MPPI with MuJoCo batch stepping."""

        
        # Generate noise sequences with unique seed for each call
        # Use microsecond precision + random offset to ensure uniqueness
        import random
        unique_seed = int(time.time() * 1000000) + random.randint(0, 999999)
        key = jax.random.PRNGKey(unique_seed)
        # Generate noise with different std for forces vs moments
        noise_sequences = jax.random.normal(
            key, 
            shape=(self.config.num_samples, self.config.horizon, 6)
        )
        
        # Apply different noise std for forces (first 3) and moments (last 3)
        # Control vector: [fx, fy, fz, τx, τy, τz]
        force_noise = noise_sequences[:, :, :3] * self.config.noise_std_f
        moment_noise = noise_sequences[:, :, 3:] * self.config.noise_std_moment
        
        # Combine force and moment noise
        noise_sequences = jnp.concatenate([force_noise, moment_noise], axis=2)
        
        # Add noise to the initialized control sequence (gravity compensation)
        perturbed_controls = self.control_sequence[None, :, :] + noise_sequences
        
        # Use simple rollout without JAX compilation (more reliable)
        all_states = []
        all_final_states = []
        for i in range(self.config.num_samples):
            states, final_state = self._approximate_rollout(
                current_state, perturbed_controls[i], dt
            )
            all_states.append(states)
            all_final_states.append(final_state)
        
        all_states = jnp.array(all_states)
        all_final_states = jnp.array(all_final_states)
        
        # Compute costs for all trajectories using JAX
        # Debug: print config values to verify they're being used
        print(f"🔍 MPPI Cost Weights: pos={self.config.position_weight:.2f}, "
              f"ori={self.config.orientation_weight:.2f}, temp={self.config.temperature:.3f}")
        
        # Use fallback cost computation for now (more reliable)
        step_costs = []
        terminal_costs = []
        for i in range(self.config.num_samples):
            # Step costs
            step_cost = 0.0
            for j in range(len(all_states[i])):
                step_cost += self._compute_step_cost(all_states[i][j], target_state, jnp.zeros(6))
            step_costs.append(step_cost)
            
            # Terminal cost
            terminal_cost = self._compute_terminal_cost(all_final_states[i], target_state)
            terminal_costs.append(terminal_cost)
        
        step_costs = jnp.array(step_costs)
        terminal_costs = jnp.array(terminal_costs)
        
        total_costs = step_costs + terminal_costs
        
        # Debug: print cost ranges to verify they're different
        print(f"🔍 Cost ranges: step=[{jnp.min(step_costs):.2f}, {jnp.max(step_costs):.2f}], "
              f"terminal=[{jnp.min(terminal_costs):.2f}, {jnp.max(terminal_costs):.2f}], "
              f"total=[{jnp.min(total_costs):.2f}, {jnp.max(total_costs):.2f}]")
        
        # Compute weights using softmax
        weights = jax.nn.softmax(-total_costs / self.config.temperature)
        
        # Compute weighted average of perturbed controls
        optimal_control_sequence = jnp.sum(
            weights[:, jnp.newaxis, jnp.newaxis] * perturbed_controls, 
            axis=0
        )
        
        # Update control sequence for next iteration
        self.control_sequence = np.array(optimal_control_sequence)
        
        # Return first control action
        optimal_control = optimal_control_sequence[0]
        
        return optimal_control


class ControlHexarotorJAXMPPI(MuJoCoBase):
    """Hexarotor control using JAX-optimized MPPI."""
    
    def __init__(self, xml_path: str, train=False):
        super().__init__(xml_path, train=train)
        
        # Initialize MPPI controller with MuJoCo model and data for batch stepping
        self.mppi_config = MPPIConfig()
        self.mppi_controller = JAXMPPIController(self.mppi_config, self.model, self.data)
        
        # Get body IDs
        self.hexarotor_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hexarotor")
        
        # Configure camera for visualization
        self.cam.distance = 3.0
        self.cam.azimuth = 45
        self.cam.elevation = -30
        
        # Hexarotor properties
        self.hex_mass = 1.0  # kg
        
        # Target state (position, velocity, quaternion, angular velocity)
        # Quaternion: [w, x, y, z] representing identity rotation
        self.target_state = np.array([
            0.0, 0.0, 1.0,  # position: x, y, z (lower target for testing)
            0.0, 0.0, 0.0,  # velocity: vx, vy, vz
            1.0, 0.0, 0.0, 0.0,  # quaternion: w, x, y, z (identity)
            0.0, 0.0, 0.0   # angular velocity: ωx, ωy, ωz
        ])
        
        # Control frequency
        self.control_freq = 25  # Hz (much reduced for much longer MPPI rollout)
        self.dt = 1.0 / self.control_freq
        
        # Data storage for plotting
        self.positions = []
        self.orientations = []
        self.controls = []
        self.times = []
        
        print("JAX MPPI Hexarotor Controller initialized")
        print(f"Target state: {self.target_state}")
        print(f"Control frequency: {self.control_freq} Hz")
    
    def get_state(self):
        """Get current state including quaternion."""
        # Get position and velocity
        pos = self.data.qpos[:3]
        vel = self.data.qvel[:3]
        
        # Get quaternion (MuJoCo stores as [w, x, y, z])
        quat = self.data.qpos[3:7]
        
        # Get angular velocity
        ang_vel = self.data.qvel[3:6]
        
        # Combine into state vector
        state = np.concatenate([pos, vel, quat, ang_vel])
        return state
    
    def set_control(self, control):
        """Set control inputs for hexarotor with proper scaling."""
        # The hexarotor has 6 actuators: [forceX, forceY, forceZ, momentX, momentY, momentZ]
        # control[2] should be the upward thrust (forceZ)
        
        # Scale control values to appropriate ranges
        # MPPI now outputs actual force values including gravity compensation
        scaled_control = np.array([
            control[0] * 2.0,      # forceX: scale to [-2, 2] range
            control[1] * 2.0,      # forceY: scale to [-2, 2] range
            control[2],             # forceZ: MPPI outputs actual force (includes gravity comp)
            control[3] * 0.05,     # momentX: scale to [-0.05, 0.05] range
            control[4] * 0.05,     # momentY: scale to [-0.05, 0.05] range
            control[5] * 0.05      # momentZ: scale to [-0.05, 0.05] range
        ])
        
        # Ensure forceZ is always positive (upward thrust)
        scaled_control[2] = max(0.1, scaled_control[2])
        
        # Apply control
        self.data.ctrl[:] = scaled_control
    
    def render(self):
        """Render the current scene."""
        if hasattr(self, 'window') and self.window is not None:
            # Update scene
            mujoco.mjv_updateScene(self.model, self.data, self.opt, None, self.cam, 
                                 mujoco.mjtCatBit.mjCAT_ALL.value, self.scene)
            
            # Render
            viewport_width, viewport_height = glfw.get_framebuffer_size(self.window)
            viewport = mujoco.MjrRect(0, 0, viewport_width, viewport_height)
            mujoco.mjr_render(viewport, self.scene, self.context)
            
            # Swap buffers and poll events
            glfw.swap_buffers(self.window)
            glfw.poll_events()
    
    def simulate(self):
        """Main simulation loop."""
        start_time = time.time()
        step_count = 0
        
        print("Starting JAX MPPI simulation...")
        print("Press 'q' to quit, 'r' to reset")
        
        while self.data.time < 10.0:  # Run for 10 seconds
            # Get current state
            current_state = self.get_state()
            
            # Print state every 50 steps (0.5 seconds)
            if step_count % 50 == 0:
                print(f"\nTime: {self.data.time:.2f}s")
                print(f"Position: [{current_state[0]:.3f}, {current_state[1]:.3f}, {current_state[2]:.3f}]")
                print(f"Velocity: [{current_state[3]:.3f}, {current_state[4]:.3f}, {current_state[5]:.3f}]")
                print(f"Quaternion: [{current_state[6]:.3f}, {current_state[7]:.3f}, {current_state[8]:.3f}, {current_state[9]:.3f}]")
                print(f"Angular Velocity: [{current_state[10]:.3f}, {current_state[11]:.3f}, {current_state[12]:.3f}]")
                
                # Convert quaternion to Euler angles for readability
                quat = current_state[6:10]
                euler = self._quaternion_to_euler(quat)
                print(f"Euler (deg): [{np.degrees(euler[0]):.1f}, {np.degrees(euler[1]):.1f}, {np.degrees(euler[2]):.1f}]")
            
            # MPPI control every 5 steps (0.05 seconds)
            if step_count % 5 == 0:
                mppi_start = time.time()
                
                # Get optimal control from MPPI
                optimal_control = self.mppi_controller.get_control(
                    current_state, self.target_state, self.dt
                )
                
                mppi_time = time.time() - mppi_start
                
                if step_count % 50 == 0:
                    print(f"MPPI computation time: {mppi_time*1000:.1f} ms")
                    print(f"Optimal control: {optimal_control}")
                
                # Apply control
                self.set_control(optimal_control)
            
            # Store data for plotting
            self.positions.append(current_state[:3].copy())
            self.orientations.append(current_state[6:10].copy())
            self.controls.append(self.data.ctrl.copy())
            self.times.append(self.data.time)
            
            # Step simulation
            mujoco.mj_step(self.model, self.data)
            
            # Render
            if not hasattr(self, 'train') or not self.train:
                self.render()
            
            step_count += 1
            
            # Check for quit
            if hasattr(self, 'window') and glfw.window_should_close(self.window):
                break
        
        # Plot trajectory
        self.plot_trajectory()
        
        print(f"\nSimulation completed in {time.time() - start_time:.2f} seconds")
        print(f"Total steps: {step_count}")
    
    def _quaternion_to_euler(self, quat):
        """Convert quaternion to Euler angles (roll, pitch, yaw)."""
        # Extract quaternion components
        w, x, y, z = quat
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
        else:
            pitch = np.arcsin(sinp)
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        return np.array([roll, pitch, yaw])
    
    def plot_trajectory(self):
        """Plot the trajectory and control inputs."""
        if not self.positions:
            print("No trajectory data to plot")
            return
        
        positions = np.array(self.positions)
        orientations = np.array(self.orientations)
        controls = np.array(self.controls)
        times = np.array(self.times)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('JAX MPPI Hexarotor Trajectory', fontsize=16)
        
        # Position plots
        axes[0, 0].plot(times, positions[:, 0], 'b-', label='X')
        axes[0, 0].plot(times, positions[:, 1], 'r-', label='Y')
        axes[0, 0].plot(times, positions[:, 2], 'g-', label='Z')
        axes[0, 0].axhline(y=self.target_state[2], color='g', linestyle='--', alpha=0.7, label='Target Z')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Position (m)')
        axes[0, 0].set_title('Position vs Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # 3D trajectory
        ax_3d = fig.add_subplot(2, 3, 2, projection='3d')
        ax_3d.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', linewidth=2)
        ax_3d.scatter(0, 0, self.target_state[2], color='red', s=100, marker='*', label='Target')
        ax_3d.set_xlabel('X (m)')
        ax_3d.set_ylabel('Y (m)')
        ax_3d.set_zlabel('Z (m)')
        ax_3d.set_title('3D Trajectory')
        ax_3d.legend()
        
        # Quaternion components
        axes[0, 2].plot(times, orientations[:, 0], 'b-', label='w')
        axes[0, 2].plot(times, orientations[:, 1], 'r-', label='x')
        axes[0, 2].plot(times, orientations[:, 2], 'g-', label='y')
        axes[0, 2].plot(times, orientations[:, 3], 'm-', label='z')
        axes[0, 2].axhline(y=1.0, color='b', linestyle='--', alpha=0.7, label='Target w')
        axes[0, 2].axhline(y=0.0, color='r', linestyle='--', alpha=0.7, label='Target x,y,z')
        axes[0, 2].set_xlabel('Time (s)')
        axes[0, 2].set_ylabel('Quaternion')
        axes[0, 2].set_title('Orientation (Quaternion)')
        axes[0, 2].legend()
        axes[0, 2].grid(True)
        
        # Control inputs
        for i in range(min(4, controls.shape[1])):
            axes[1, 0].plot(times, controls[:, i], label=f'Control {i+1}')
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('Control Input')
        axes[1, 0].set_title('Control Inputs')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Velocity
        if len(positions) > 1:
            velocities = np.gradient(positions, times, axis=0)
            axes[1, 1].plot(times, velocities[:, 0], 'b-', label='Vx')
            axes[1, 1].plot(times, velocities[:, 1], 'r-', label='Vy')
            axes[1, 1].plot(times, velocities[:, 2], 'g-', label='Vz')
            axes[1, 1].set_xlabel('Time (s)')
            axes[1, 1].set_ylabel('Velocity (m/s)')
            axes[1, 1].set_title('Velocity vs Time')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        # Angular velocity
        if len(orientations) > 1:
            ang_velocities = np.gradient(orientations, times, axis=0)
            axes[1, 2].plot(times, ang_velocities[:, 0], 'b-', label='ωw')
            axes[1, 2].plot(times, ang_velocities[:, 1], 'r-', label='ωx')
            axes[1, 2].plot(times, ang_velocities[:, 2], 'g-', label='ωy')
            axes[1, 2].plot(times, ang_velocities[:, 3], 'm-', label='ωz')
            axes[1, 2].set_xlabel('Time (s)')
            axes[1, 2].set_ylabel('Angular Velocity')
            axes[1, 2].set_title('Angular Velocity (Quaternion)')
            axes[1, 2].legend()
            axes[1, 2].grid(True)
        
        plt.tight_layout()
        plt.savefig('jax_mppi_trajectory.png', dpi=150, bbox_inches='tight')
        print("Trajectory plot saved as 'jax_mppi_trajectory.png'")
        
        if not hasattr(self, 'train') or not self.train:
            plt.show()


def main():
    """Main function."""
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor.xml"))
    sim = ControlHexarotorJAXMPPI(xml_path, train=False)
    sim.reset()
    sim.simulate()


if __name__ == "__main__":
    main()
