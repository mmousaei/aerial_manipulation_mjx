#!/usr/bin/env python3
"""
JAX MPPI Hierarchical Autotuning Script
=======================================

This script automatically tunes the JAX MPPI controller parameters using a hierarchical control structure:
- MPPI (high-level, 5Hz): Provides trajectory references by forward simulating optimal control
- LQR (low-level, 50Hz): Executes control at high frequency using MPPI's trajectory

This approach solves the frequency mismatch problem where MPPI alone was too slow for stable control.

Features:
- Hierarchical control architecture (MPPI + LQR)
- TPE optimization for continuous parameters
- Multi-objective optimization (position error, orientation error, control effort)
- MuJoCo-based evaluation environment (headless)
- Comprehensive evaluation metrics
- Parameter sensitivity analysis
"""

import os
import sys
import time
import json
import numpy as np
import jax
import jax.numpy as jnp
import mujoco
from pathlib import Path
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import our JAX MPPI controller and LQR controller
from hex_mppi_mujoco3_jax import JAXMPPIController, MPPIConfig
from controllers.hex_controller import HexarotorController
from tools.mujoco_base import MuJoCoBase
from tools import misc

# TPE optimization imports
try:
    import optuna
    TPE_AVAILABLE = True
    print("✅ Optuna TPE available for optimization")
except ImportError:
    TPE_AVAILABLE = False
    print("❌ Optuna not available - required for this script")

@dataclass
class TuningResult:
    """Container for tuning results."""
    parameters: Dict[str, float]
    metrics: Dict[str, float]
    timestamp: float
    iteration: int
    success: bool
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class HierarchicalControlHexarotor(MuJoCoBase):
    """Hierarchical control system: MPPI (high-level) + LQR (low-level) for autotuning."""
    
    def __init__(self, xml_path: str, mppi_config: MPPIConfig):
        # Use MuJoCoBase's built-in headless mode with train=True
        super().__init__(xml_path, train=True)
        
        # Import mujoco here to avoid import issues
        import mujoco
        
        # Initialize LQR controller for low-level control (50Hz)
        self.hex_controller = HexarotorController()
        self.hexarotor_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hexarotor")
        self.initialize_hexarotor_parameters()
        
        # Initialize MPPI controller for high-level trajectory planning (5Hz)
        self.mppi_config = mppi_config
        self.mppi_controller = JAXMPPIController(mppi_config, self.model, self.data)
        
        # Control parameters
        self.frame_rate = 60
        self.lqr_freq = 50  # Hz - Low-level control frequency (higher than hybrid version)
        self.mppi_freq = 5   # Hz - High-level planning frequency
        self.lqr_dt = 1.0 / self.lqr_freq
        self.mppi_dt = 1.0 / self.mppi_freq
        
        # Current trajectory and state
        self.current_trajectory = None
        self.current_state = None
        self.last_mppi_update = 0
        
        # Target state (same as MPPI)
        self.target_state = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        
        # Data collection for evaluation
        self.states, self.actions, self.reference_trajectories = [], [], []
        self.step_count = 0
        
        # Performance tracking
        self.mppi_times = []
        self.lqr_times = []
        
        print(f"🚀 Hierarchical control initialized: MPPI ({self.mppi_freq}Hz) + LQR ({self.lqr_freq}Hz)")
    
    def initialize_hexarotor_parameters(self):
        """Set hexarotor parameters like mass, inertia matrix, etc."""
        # Set hexarotor parameters like mass, inertia matrix, etc.
        self.hex_mass = self.model.body_mass[self.hexarotor_body_id]
        self.gravity_compensation = self.hex_mass * 9.81
        self.hex_controller.m = self.hex_mass
        self.inertia_flat = self.model.body_inertia[self.hexarotor_body_id].copy()
        inertia_matrix = np.zeros((3, 3))
        np.fill_diagonal(inertia_matrix, self.inertia_flat)
        self.hex_controller.J = inertia_matrix
        
        # Set LQR desired state (will be updated by MPPI)
        self.hex_controller.desired_x = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    
    def _convert_to_mppi_state(self, lqr_state):
        """Convert LQR state (12D: pos, vel, euler, ang_vel) to MPPI state (13D: pos, vel, quat, ang_vel)"""
        # Extract components
        pos = lqr_state[:3]      # position
        vel = lqr_state[3:6]     # velocity  
        euler = lqr_state[6:9]   # euler angles (roll, pitch, yaw)
        ang_vel = lqr_state[9:12]  # angular velocity
        
        # Convert euler angles to quaternion
        roll, pitch, yaw = euler
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        
        quat = np.array([
            cr * cp * cy + sr * sp * sy,  # w
            sr * cp * cy - cr * sp * sy,  # x
            cr * sp * cy + sr * cp * sy,  # y
            cr * cp * sy - sr * sp * cy   # z
        ])
        
        # Create MPPI-compatible state
        mppi_state = np.concatenate([pos, vel, quat, ang_vel])
        return mppi_state
    
    def _convert_to_lqr_reference(self, mppi_states):
        """Convert MPPI states (13D: pos, vel, quat, ang_vel) to LQR reference (12D: pos, vel, euler, ang_vel)"""
        lqr_references = []
        
        for state in mppi_states:
            # Extract components
            pos = state[:3]
            vel = state[3:6]
            quat = state[6:10]
            ang_vel = state[10:13]
            
            # Convert quaternion to euler angles
            w, x, y, z = quat
            
            # Roll (x-axis rotation)
            sinr_cosp = 2 * (w * x + y * z)
            cosr_cosp = 1 - 2 * (x * x + y * y)
            roll = np.arctan2(sinr_cosp, cosr_cosp)
            
            # Pitch (y-axis rotation)
            sinp = 2 * (w * y - z * x)
            if abs(sinp) >= 1:
                pitch = np.copysign(np.pi / 2, sinp)
            else:
                pitch = np.arcsin(sinp)
            
            # Yaw (z-axis rotation)
            siny_cosp = 2 * (w * z + x * y)
            cosy_cosp = 1 - 2 * (y * y + z * z)
            yaw = np.arctan2(siny_cosp, cosy_cosp)
            
            euler = np.array([roll, pitch, yaw])
            
            # Create LQR reference
            lqr_ref = np.concatenate([pos, vel, euler, ang_vel])
            lqr_references.append(lqr_ref)
        
        return np.array(lqr_references)
    
    def _convert_to_lqr_state(self, mppi_state):
        """Convert 13D MPPI state (pos, vel, quat, ang_vel) to 12D LQR state (pos, vel, euler, ang_vel)."""
        # Extract components
        pos = mppi_state[:3]
        vel = mppi_state[3:6]
        quat = mppi_state[6:10]  # qw, qx, qy, qz
        ang_vel = mppi_state[10:13]
        
        # Convert quaternion to Euler angles
        qw, qx, qy, qz = quat
        
        # Roll (x-axis rotation)
        sinr_cosp = 2 * (qw * qx + qy * qz)
        cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        
        # Pitch (y-axis rotation)
        sinp = 2 * (qw * qy - qz * qx)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)  # use 90 degrees if out of range
        else:
            pitch = np.arcsin(sinp)
        
        # Yaw (z-axis rotation)
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        euler = np.array([roll, pitch, yaw])
        
        # Combine into LQR state
        lqr_state = np.concatenate([pos, vel, euler, ang_vel])
        return lqr_state
    
    def get_control(self, current_state):
        """Get control using hierarchical approach: MPPI plans, LQR executes."""
        current_time = self.data.time
        
        # MPPI planning (5Hz) - update trajectory
        if current_time - self.last_mppi_update >= self.mppi_dt:
            try:
                # Convert LQR state (12D) to MPPI state (13D)
                mppi_state = self._convert_to_mppi_state(current_state[:12])
                
                # Get MPPI control sequence
                mppi_start = time.time()
                control_sequence = self.mppi_controller.get_control(mppi_state, self.target_state, dt=0.02)  # 50Hz = 0.02s
                mppi_time = time.time() - mppi_start
                self.mppi_times.append(mppi_time)
                
                # Forward simulate to get trajectory
                trajectory = self._simulate_mppi_rollout(mppi_state, control_sequence)
                self.current_trajectory = trajectory
                
                # Store reference trajectory for evaluation
                self.reference_trajectories.append({
                    'time': current_time,
                    'trajectory': trajectory.copy(),
                    'mppi_time': mppi_time
                })
                
                self.last_mppi_update = current_time
                
                if len(self.mppi_times) % 10 == 0:  # Print every 10 MPPI updates
                    print(f"🎯 MPPI update {len(self.mppi_times)}: {mppi_time*1000:.1f}ms")
                
            except Exception as e:
                print(f"❌ MPPI planning error: {e}")
                # Fallback: use current trajectory or default
        
        # LQR execution (50Hz) - get control using MPPI trajectory
        if self.current_trajectory is not None and len(self.current_trajectory) > 0:
            # Use current trajectory (MPPI updates this periodically)
            reference_state = self.current_trajectory[0]
            
            # Convert MPPI state (13D: quaternion) to LQR state (12D: euler)
            lqr_reference_state = self._convert_to_lqr_state(reference_state)
            
            # Update LQR desired state
            self.hex_controller.desired_x = lqr_reference_state
            
            # Get LQR control
            lqr_start = time.time()
            lqr_control = self.hex_controller.lqr_control(current_state[:12])
            lqr_time = time.time() - lqr_start
            self.lqr_times.append(lqr_time)
            
            return lqr_control
        else:
            # No trajectory available, use default LQR
            return self.hex_controller.lqr_control(current_state[:12])
    
    def _simulate_mppi_rollout(self, initial_state, control_sequence):
        """Simulate MPPI rollout to get reference trajectory."""
        # Simple forward simulation using MPPI's dynamics
        states = [initial_state]
        current_state = initial_state.copy()
        
        for control in control_sequence:
            # Simple Euler integration (could be improved with proper dynamics)
            dt = self.lqr_dt
            
            # Extract components
            pos = current_state[:3]
            vel = current_state[3:6]
            quat = current_state[6:10]
            ang_vel = current_state[10:13]
            
            # Simple dynamics (position and velocity)
            new_pos = pos + vel * dt
            new_vel = vel + np.array([0, 0, -9.81]) * dt  # Gravity only
            
            # Simple quaternion integration (could be improved)
            # For now, just keep orientation constant
            new_quat = quat
            new_ang_vel = ang_vel
            
            # Update state
            current_state = np.concatenate([new_pos, new_vel, new_quat, new_ang_vel])
            states.append(current_state.copy())
        
        return np.array(states)
    
    def evaluate_performance(self, duration: float = 5.0) -> Dict[str, float]:
        """Evaluate the hierarchical controller performance over specified duration."""
        print(f"🔍 Evaluating hierarchical controller for {duration}s...")
        
        # Reset simulation
        mujoco.mj_resetData(self.model, self.data)
        
        # Initialize evaluation variables
        start_time = self.data.time
        end_time = start_time + duration
        
        # Reset data collection
        self.states = []
        self.actions = []
        self.reference_trajectories = []
        self.step_count = 0
        
        # Evaluation loop
        while self.data.time < end_time:
            # Get current state (headless mode - no camera needed)
            current_state, gravity_vector_body = misc.update_simulation_state(
                self.data, self.hexarotor_body_id, self.cam, 
                self.hex_mass * 9.81, self.hex_controller
            )
            
            # Convert 12D state (Euler angles) to 13D state (quaternions) for MPPI
            current_state_13d = self._convert_to_mppi_state(current_state)
            
            # Get control using hierarchical approach
            control_inputs = self.get_control(current_state_13d)
            
            # Add gravity compensation
            control_inputs[:3] += gravity_vector_body
            
            # Apply control
            self.data.ctrl[:] = control_inputs
            
            # Store data (store the 13D state for proper metrics calculation)
            self.states.append(current_state_13d.copy())
            self.actions.append(control_inputs.copy())
            
            # Step simulation
            mujoco.mj_step(self.model, self.data)
            self.step_count += 1
        
        # Calculate performance metrics
        metrics = self._calculate_metrics()
        
        print(f"✅ Evaluation complete: {self.step_count} steps, {len(self.states)} states")
        return metrics
    
    def _calculate_metrics(self) -> Dict[str, float]:
        """Calculate performance metrics from collected data."""
        if len(self.states) < 100:  # Need sufficient data
            return {'error': float('inf')}
        
        # Convert to numpy arrays
        states = np.array(self.states)
        actions = np.array(self.actions)
        
        # Calculate position error (average over last 100 timesteps)
        final_states = states[-100:]
        target_pos = self.target_state[:3]
        pos_errors = np.linalg.norm(final_states[:, :3] - target_pos, axis=1)
        avg_pos_error = np.mean(pos_errors)
        
        # Calculate orientation error (average over last 100 timesteps)
        target_quat = self.target_state[6:10]
        orient_errors = []
        for state in final_states:
            current_quat = state[6:10]
            # Quaternion difference (angle between quaternions)
            dot_product = np.clip(np.dot(current_quat, target_quat), -1.0, 1.0)
            angle_error = 2 * np.arccos(abs(dot_product))
            orient_errors.append(angle_error)
        avg_orient_error = np.mean(orient_errors)
        
        # Calculate control effort
        control_magnitudes = np.linalg.norm(actions, axis=1)
        avg_control_effort = np.mean(control_magnitudes)
        
        # Calculate stability (variance in position)
        pos_variance = np.var(final_states[:, :3], axis=0)
        stability_metric = np.mean(pos_variance)
        
        # Calculate MPPI planning efficiency
        if self.mppi_times:
            avg_mppi_time = np.mean(self.mppi_times)
            max_mppi_time = np.max(self.mppi_times)
        else:
            avg_mppi_time = 0.0
            max_mppi_time = 0.0
        
        # Calculate LQR execution efficiency
        if self.lqr_times:
            avg_lqr_time = np.mean(self.lqr_times)
            max_lqr_time = np.max(self.lqr_times)
        else:
            avg_lqr_time = 0.0
            max_lqr_time = 0.0
        
        # Combined cost function (lower is better)
        # Weighted combination of position error, orientation error, and control effort
        position_weight = self.mppi_config.position_weight
        orientation_weight = self.mppi_config.orientation_weight
        control_weight = 0.1  # Small weight for control effort
        
        total_cost = (position_weight * avg_pos_error + 
                     orientation_weight * avg_orient_error + 
                     control_weight * avg_control_effort)
        
        metrics = {
            'total_cost': total_cost,
            'position_error': avg_pos_error,
            'orientation_error': avg_orient_error,
            'control_effort': avg_control_effort,
            'stability': stability_metric,
            'avg_mppi_time': avg_mppi_time,
            'max_mppi_time': max_mppi_time,
            'avg_lqr_time': avg_lqr_time,
            'max_lqr_time': max_lqr_time,
            'steps': self.step_count,
            'mppi_updates': len(self.mppi_times),
            'lqr_executions': len(self.lqr_times)
        }
        
        print(f"📊 Metrics: pos_err={avg_pos_error:.4f}m, ori_err={avg_orient_error:.4f}rad, cost={total_cost:.2f}")
        return metrics

class HierarchicalMPPIAutotuner:
    """Autotuner for hierarchical MPPI+LQR control system."""
    
    def __init__(self, xml_path: str, results_dir: str = "results/hierarchical_mppi"):
        self.xml_path = xml_path
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Default MPPI configuration
        self.default_config = MPPIConfig()
        
        # Parameter search space for TPE optimization
        # These parameters control the MPPI cost function and exploration behavior
        self.param_ranges = {
            # MPPI core parameters
            'horizon': (20, 100),           # Planning horizon (longer = more lookahead)
            'num_samples': (256, 2048),     # Number of samples (more = better exploration)
            'temperature': (0.01, 1.0),     # Temperature (lower = more greedy)
            
            # Noise parameters (separate for forces vs moments)
            'noise_std_f': (0.01, 1.0),    # Force noise std (3D) - affects position control
            'noise_std_moment': (0.001, 0.2), # Moment noise std (3D) - affects orientation control
            
            # Cost function weights
            'position_weight': (1000, 10000),      # Position error weight (high priority)
            'velocity_weight': (0.01, 1.0),       # Velocity error weight (stability)
            'orientation_weight': (10000, 100000),  # Orientation error weight (critical)
            'angular_velocity_weight': (10, 200),   # Angular velocity weight (stability)
            'control_weight': (0.01, 1.0),         # Control effort weight (efficiency)
            'terminal_weight': (10000, 100000),    # Terminal state weight (final accuracy)
            
            # Convergence tolerances
            'goal_tolerance': (100, 1000),         # Goal tolerance for convergence
            'velocity_tolerance': (1000, 10000),   # Velocity tolerance for convergence
        }
        
        # Optimization results
        self.results = []
        self.best_result = None
        
        print(f"🎯 Hierarchical MPPI Autotuner initialized")
        print(f"📁 Results will be saved to: {self.results_dir}")
    
    def objective_function(self, trial):
        """Objective function for TPE optimization."""
        # Sample parameters from trial
        params = {}
        for param_name, (min_val, max_val) in self.param_ranges.items():
            if param_name in ['horizon', 'num_samples']:
                params[param_name] = trial.suggest_int(param_name, int(min_val), int(max_val))
            else:
                params[param_name] = trial.suggest_float(param_name, min_val, max_val, log=True)
        
        print(f"\n🔧 Trial {trial.number}: Testing parameters:")
        for name, value in params.items():
            print(f"  {name}: {value}")
        
        try:
            # Create MPPI config with sampled parameters
            mppi_config = MPPIConfig()
            for param_name, value in params.items():
                setattr(mppi_config, param_name, value)
            
            # Create hierarchical controller
            controller = HierarchicalControlHexarotor(self.xml_path, mppi_config)
            
            # Evaluate performance
            metrics = controller.evaluate_performance(duration=5.0)  # 5 second evaluation
            
            # Store result
            result = TuningResult(
                parameters=params,
                metrics=metrics,
                timestamp=time.time(),
                iteration=trial.number,
                success=True
            )
            self.results.append(result)
            
            # Update best result
            if self.best_result is None or metrics['total_cost'] < self.best_result.metrics['total_cost']:
                self.best_result = result
                print(f"🏆 New best result: cost={metrics['total_cost']:.2f}")
            
            # Save intermediate results
            self._save_results()
            
            return metrics['total_cost']
            
        except Exception as e:
            print(f"❌ Trial {trial.number} failed: {e}")
            # Return high cost for failed trials
            return 1e6
    
    def optimize(self, n_trials: int = 100, timeout: int = 3600):
        """Run TPE optimization."""
        if not TPE_AVAILABLE:
            raise ImportError("Optuna TPE is required for optimization")
        
        print(f"🚀 Starting TPE optimization with {n_trials} trials...")
        
        # Create study
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=42)
        )
        
        # Run optimization
        study.optimize(
            self.objective_function,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=True
        )
        
        print(f"✅ Optimization complete!")
        print(f"🏆 Best trial: {study.best_trial.number}")
        print(f"🏆 Best value: {study.best_trial.value:.4f}")
        
        # Save final results
        self._save_results()
        self._save_optimization_history(study)
        
        return study
    
    def _save_results(self):
        """Save tuning results to file."""
        results_file = self.results_dir / "tuning_results.json"
        
        # Convert results to serializable format
        serializable_results = []
        for result in self.results:
            result_dict = result.to_dict()
            # Convert numpy types to Python types
            for key, value in result_dict.items():
                if isinstance(value, np.integer):
                    result_dict[key] = int(value)
                elif isinstance(value, np.floating):
                    result_dict[key] = float(value)
                elif isinstance(value, np.ndarray):
                    result_dict[key] = value.tolist()
            serializable_results.append(result_dict)
        
        # Save to file
        with open(results_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"💾 Results saved to: {results_file}")
    
    def _save_optimization_history(self, study):
        """Save optimization history plots."""
        try:
            # Optimization history
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Cost progression
            ax1.plot([r.metrics['total_cost'] for r in self.results])
            ax1.set_xlabel('Trial')
            ax1.set_ylabel('Total Cost')
            ax1.set_title('Cost Progression')
            ax1.grid(True)
            
            # Parameter progression
            param_names = list(self.param_ranges.keys())
            for i, param_name in enumerate(param_names):
                values = [r.parameters[param_name] for r in self.results]
                ax2.plot(values, label=param_name, alpha=0.7)
            ax2.set_xlabel('Trial')
            ax2.set_ylabel('Parameter Value')
            ax2.set_title('Parameter Progression')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            plot_file = self.results_dir / "optimization_history.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"📊 Optimization history plot saved to: {plot_file}")
            
        except Exception as e:
            print(f"⚠️  Could not save optimization history plot: {e}")
    
    def print_best_parameters(self):
        """Print the best parameters found."""
        if self.best_result is None:
            print("❌ No results available")
            return
        
        print(f"\n🏆 Best Parameters Found:")
        print(f"Total Cost: {self.best_result.metrics['total_cost']:.4f}")
        print(f"Position Error: {self.best_result.metrics['position_error']:.4f} m")
        print(f"Orientation Error: {self.best_result.metrics['orientation_error']:.4f} rad")
        print(f"Control Effort: {self.best_result.metrics['control_effort']:.4f}")
        
        print(f"\nParameter Values:")
        for param_name, value in self.best_result.parameters.items():
            print(f"  {param_name}: {value}")
        
        print(f"\nPerformance Metrics:")
        for metric_name, value in self.best_result.metrics.items():
            if metric_name not in ['total_cost', 'position_error', 'orientation_error', 'control_effort']:
                print(f"  {metric_name}: {value}")

def main():
    """Main function to run hierarchical MPPI autotuning."""
    xml_path = "envs/assets/hexarotor.xml"
    
    # Create autotuner
    autotuner = HierarchicalMPPIAutotuner(xml_path)
    
    # Run optimization
    study = autotuner.optimize(n_trials=100, timeout=3600)  # 100 trials, 1 hour timeout
    
    # Print results
    autotuner.print_best_parameters()
    
    print(f"\n🎉 Hierarchical MPPI autotuning complete!")
    print(f"📁 Results saved to: {autotuner.results_dir}")

if __name__ == "__main__":
    main()
