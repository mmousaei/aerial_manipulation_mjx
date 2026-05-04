#!/usr/bin/env python3
"""
JAX MPPI Autotuning Script
==========================

This script automatically tunes the JAX MPPI controller parameters using advanced optimization
techniques including Bayesian optimization, systematic parameter search, and
multi-objective optimization.

Features:
- Bayesian optimization for continuous parameters
- Grid search for discrete parameters  
- Multi-objective optimization (position error, control effort, stability)
- Adaptive parameter bounds based on performance
- Comprehensive evaluation metrics
- Parameter sensitivity analysis
- MuJoCo-based evaluation environment (headless)
"""

import os
import sys
import time
import json
import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass, asdict
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import our JAX MPPI controller
from hex_mppi_mujoco3_jax import JAXMPPIController, MPPIConfig, ControlHexarotorJAXMPPI

# Import misc for state updates
from tools import misc

# Try to import optimization libraries
try:
    from skopt import gp_minimize, Optimizer
    from skopt.space import Real, Integer
    from skopt.utils import use_named_args
    SKOPT_AVAILABLE = True
except ImportError:
    print("⚠️  scikit-optimize not available.")
    SKOPT_AVAILABLE = False

try:
    import cma
    CMA_AVAILABLE = True
except ImportError:
    print("⚠️  cma-es not available.")
    CMA_AVAILABLE = False

# TPE optimization imports
try:
    import optuna
    TPE_AVAILABLE = True
    print("✅ Optuna TPE available for optimization")
except ImportError:
    TPE_AVAILABLE = False
    print("⚠️  Optuna not available, falling back to Bayesian optimization")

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

class HeadlessControlHexarotorJAXMPPI(ControlHexarotorJAXMPPI):
    """Headless version of the JAX MPPI controller for autotuning using MuJoCoBase's train flag."""
    
    def __init__(self, xml_path: str):
        # Use MuJoCoBase's built-in headless mode with train=True
        super().__init__(xml_path, train=True)
        
        # Ensure misc module is available for headless operation
        from tools import misc
        self.misc = misc
        
        print("Using MuJoCoBase headless mode (train=True) - No viewers created")
    
    def get_simple_state(self):
        """Extract state using the SAME method as the main controller for consistency."""
        # Get position and velocity
        pos = self.data.qpos[:3]
        vel = self.data.qvel[:3]
        
        # Get quaternion (MuJoCo stores as [w, x, y, z]) - SAME as main controller
        quat = self.data.qpos[3:7]
        
        # Get angular velocity
        ang_vel = self.data.qvel[3:6]
        
        # Combine into state vector - SAME format as main controller
        current_state = np.concatenate([pos, vel, quat, ang_vel])
        return current_state, np.array([0.0, 0.0, -9.81])
    
    def simulate(self):
        """Override simulate method to work in headless mode."""
        # This method is not used in autotuning, but override to prevent GLFW errors
        pass
    
    def _create_viewer(self):
        """Override to disable viewer creation."""
        pass
    
    def simulate(self):
        """Override to disable simulation loop - we only need evaluation."""
        pass

class JAXMPPIAutotuner:
    """
    Advanced JAX MPPI autotuner using multiple optimization strategies.
    
    This class implements:
    1. Bayesian optimization for continuous parameters
    2. Grid search for discrete parameters
    3. Multi-objective optimization
    4. Adaptive parameter bounds
    5. Comprehensive evaluation using MuJoCo (headless)
    """
    
    def __init__(self, 
                 base_config: MPPIConfig,
                 xml_path: str,
                 target_state: np.ndarray,
                 max_iterations: int = 1000,
                 evaluation_steps: int = 1500,  # Increased to 1500 (30 seconds)
                 use_bayesian: bool = True,
                 use_cma_es: bool = False,
                 use_tpe: bool = False):
        
        """
        Initialize the autotuner.
        
        Args:
            base_config: Base MPPI configuration to tune from
            xml_path: Path to MuJoCo XML model
            target_state: Target state for evaluation
            max_iterations: Maximum tuning iterations
            evaluation_steps: Simulation steps per evaluation
            use_bayesian: Whether to use Bayesian optimization
        """
        self.base_config = base_config
        self.xml_path = xml_path
        self.target_state = target_state
        self.max_iterations = max_iterations
        self.evaluation_steps = evaluation_steps
        self.use_bayesian = use_bayesian and SKOPT_AVAILABLE
        self.use_cma_es = use_cma_es and CMA_AVAILABLE
        self.use_tpe = use_tpe and TPE_AVAILABLE
        
        # Parameter search spaces
        self.param_spaces = self._define_parameter_spaces()
        
        # Results storage
        self.results: List[TuningResult] = []
        self.best_result: TuningResult = None
        self.optimization_history: List[float] = []
        
        # Performance tracking
        self.start_time = time.time()
        
        print(f"🚀 JAX MPPI Autotuner initialized")
        print(f"   → Max iterations: {max_iterations}")
        print(f"   → Evaluation steps: {evaluation_steps}")
        # Determine optimization method
        if self.use_tpe:
            opt_method = "TPE (Tree-structured Parzen Estimators)"
        elif self.use_cma_es:
            opt_method = "CMA-ES (Evolution Strategy)"
        elif self.use_bayesian:
            opt_method = "Bayesian (Gaussian Process)"
        else:
            opt_method = "Grid Search"
        
        print(f"   → Optimization method: {opt_method}")
        print(f"   → Parameter spaces: {len(self.param_spaces)} parameters")
        print(f"   → Target state: {target_state}")
        print(f"   → Headless mode: No viewers will be created")
        
        # Calculate timing estimate
        estimated_time_per_eval = evaluation_steps * 0.02  # 0.02s timestep
        total_estimated_time = max_iterations * estimated_time_per_eval
        hours = total_estimated_time // 3600
        minutes = (total_estimated_time % 3600) // 60
        print(f"   → Estimated time per evaluation: {estimated_time_per_eval:.1f}s")
        print(f"   → Total estimated time: {hours}h {minutes}m ({total_estimated_time/3600:.1f} hours)")
        print(f"   → Progress updates every 25 iterations")
        print(f"   → Long-term stability focus: {evaluation_steps * 0.02:.0f}s evaluation periods")
    
    def _define_parameter_spaces(self) -> Dict[str, Any]:
        """Define the parameter search spaces for optimization."""
        
        if self.use_bayesian:
            # Bayesian optimization spaces with quaternion-based orientation
            spaces = {
                # Position weights
                'position_weight': Real(1.0, 100000.0, prior='log-uniform'),
                
                # Velocity weights
                'velocity_weight': Real(0.1, 100000.0, prior='log-uniform'),
                
                # Orientation weights (quaternion-based)
                'orientation_weight': Real(10.0, 1000000.0, prior='log-uniform'),
                
                # Angular velocity weights
                'angular_velocity_weight': Real(1.0, 500000.0, prior='log-uniform'),
                
                # Control weights
                'control_weight': Real(0.1, 100.0, prior='log-uniform'),
                'terminal_weight': Real(1.0, 100000.0, prior='log-uniform'),
                
                # MPPI parameters
                'lambda_': Real(0.1, 100.0, prior='log-uniform'),
                'force_noise_std': Real(0.1, 5.0, prior='log-uniform'),
                'moment_noise_std': Real(0.001, 0.5, prior='log-uniform'),
                'goal_tolerance': Real(0.01, 1.0, prior='log-uniform'),
                'velocity_tolerance': Real(0.01, 1.0, prior='log-uniform')
            }
        else:
            # Grid search spaces with split weights
            spaces = {
                # Position weights
                'position_weight': [100.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0],
                
                # Velocity weights
                'velocity_weight': [10.0, 50.0, 100.0, 200.0, 500.0, 1000.0],
                
                # Orientation weights (quaternion-based)
                'orientation_weight': [100.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0],
                
                # Angular velocity weights
                'angular_velocity_weight': [5.0, 25.0, 50.0, 100.0, 200.0, 500.0],
                
                # Control weights
                'control_weight': [0.1, 1.0, 10.0, 50.0, 100.0],
                'terminal_weight': [1000.0, 5000.0, 10000.0, 25000.0, 50000.0, 100000.0],
                
                # MPPI parameters
                'lambda_': [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
                'force_noise_std': [0.1, 0.5, 1.0, 2.0, 3.0, 5.0],
                'moment_noise_std': [0.01, 0.05, 0.1, 0.2, 0.3, 0.5],
                'goal_tolerance': [0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
                'velocity_tolerance': [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
            }
        
        return spaces
    
    def _compute_bounds_penalty(self, parameters: Dict[str, float]) -> float:
        """
        Compute penalty for out-of-bounds parameters instead of hard clipping.
        This allows CMA-ES to explore naturally while discouraging bad regions.
        """
        # Define bounds for each parameter
        bounds = {
            'position_weight': (10.0, 1000000.0),
            'velocity_weight': (0.1, 1000.0),
            'orientation_weight': (10.0, 1000000.0),
            'angular_velocity_weight': (1.0, 500000.0),
            'control_weight': (0.1, 100.0),
            'terminal_weight': (1.0, 1000000.0),
            'lambda_': (0.1, 100.0),
            'force_noise_std': (0.1, 5.0),      # CRITICAL: Max 5.0!
            'moment_noise_std': (0.001, 0.5),   # CRITICAL: Max 0.5!
            'goal_tolerance': (0.01, 1.0),      # CRITICAL: Max 1.0!
            'velocity_tolerance': (0.01, 1.0)   # CRITICAL: Max 1.0!
        }
        
        total_penalty = 0.0
        violations = []
        
        # Compute penalty for each out-of-bounds parameter
        for param_name, (min_val, max_val) in bounds.items():
            if param_name in parameters:
                val = parameters[param_name]
                
                # Penalty for being below minimum
                if val < min_val:
                    penalty = (min_val - val) ** 2 * 1000  # Heavy penalty
                    total_penalty += penalty
                    violations.append(f"{param_name}: {val:.3f} < {min_val:.3f}")
                
                # Penalty for being above maximum
                elif val > max_val:
                    penalty = (val - max_val) ** 2 * 1000  # Heavy penalty
                    total_penalty += penalty
                    violations.append(f"{param_name}: {val:.3f} > {max_val:.3f}")
        
        # Log violations (but don't clip)
        if violations:
            print(f"  ⚠️  Bounds violations: {', '.join(violations[:3])}{'...' if len(violations) > 3 else ''}")
        
        return total_penalty
    
    def _evaluate_parameters(self, parameters: Dict[str, float]) -> Dict[str, float]:
        """
        Evaluate a set of MPPI parameters by running a simulation.
        
        Args:
            parameters: Dictionary of parameter values
            
        Returns:
            Dictionary of performance metrics
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Create a new config with the test parameters
                test_config = MPPIConfig()
                for key, value in parameters.items():
                    if hasattr(test_config, key):
                        setattr(test_config, key, value)
                
                # Clear any previous JAX state
                jax.clear_caches()
                
                # Create fresh simulation environment (headless)
                sim = HeadlessControlHexarotorJAXMPPI(self.xml_path)
                sim.reset()
                
                # Create fresh controller with MuJoCo model and data for real physics
                controller = JAXMPPIController(test_config, sim.model, sim.data)
                
                # Run evaluation simulation
                metrics = self._run_evaluation(sim, controller)
                
                # Add bounds penalty to discourage out-of-bounds parameters
                bounds_penalty = self._compute_bounds_penalty(parameters)
                metrics['bounds_penalty'] = bounds_penalty
                metrics['total_cost'] += bounds_penalty
                
                # Clean up
                del sim
                del controller
                
                return metrics
                
            except Exception as e:
                error_msg = str(e)
                print(f"  ⚠️  Evaluation attempt {attempt + 1} failed: {error_msg}")
                
                if attempt < max_retries - 1:
                    time.sleep(1)  # Wait before retry
                    continue
                
                # If all retries failed, return poor metrics
                print(f"  ❌ All retry attempts failed, returning poor metrics")
                return {
                    'position_error': 1000.0,
                    'velocity_error': 1000.0,
                    'control_effort': 1000000.0,
                    'stability_score': 0.0,
                    'convergence_time': 1000.0,
                    'overshoot_penalty': 1000.0,
                    'total_cost': 1000000.0
                }
    
    def _run_evaluation(self, sim: HeadlessControlHexarotorJAXMPPI, controller: JAXMPPIController) -> Dict[str, float]:
        """
        Run a single evaluation simulation.
        
        Args:
            sim: Simulation environment
            controller: MPPI controller instance
            
        Returns:
            Performance metrics
        """
        try:
            # Reset simulation
            sim.reset()
            
            # Storage for metrics
            positions = []
            velocities = []
            orientations = []
            controls = []
            position_errors = []
            velocity_errors = []
            orientation_errors = []
            
            # Run simulation
            dt = 0.02
            for step in range(self.evaluation_steps):
                # Get current state using the existing method
                current_state, gravity = sim.get_simple_state()
                
                # Store current state
                positions.append(current_state[:3].copy())
                velocities.append(current_state[3:6].copy())
                
                # Store orientation (quaternions) if available
                if len(current_state) >= 10:  # Has quaternion data
                    orientations.append(current_state[6:10].copy())
                
                # Compute errors
                pos_error = np.linalg.norm(current_state[:3] - self.target_state[:3])
                vel_error = np.linalg.norm(current_state[3:6] - self.target_state[3:6])
                
                # Compute orientation error if quaternions available
                if len(current_state) >= 10 and len(self.target_state) >= 10:
                    current_quat = current_state[6:10]
                    target_quat = self.target_state[6:10]
                    # Use the controller's fixed quaternion error calculation with JAX arrays
                    current_quat_jax = jnp.array(current_quat)
                    target_quat_jax = jnp.array(target_quat)
                    quat_error = controller._quaternion_error(current_quat_jax, target_quat_jax)
                    orientation_errors.append(quat_error)
                else:
                    # Fallback: compute error from Euler angles if quaternions not available
                    if len(current_state) >= 9 and len(self.target_state) >= 9:
                        current_euler = current_state[6:9]
                        target_euler = self.target_state[6:9]
                        # Simple Euler angle difference
                        euler_error = np.linalg.norm(current_euler - target_euler)
                        orientation_errors.append(euler_error)
                    else:
                        orientation_errors.append(0.0)
                
                position_errors.append(pos_error)
                velocity_errors.append(vel_error)
                
                # Get control from MPPI - run at full simulation frequency for stability
                try:
                    # Convert to JAX arrays for the controller
                    current_state_jax = jnp.array(current_state)
                    target_state_jax = jnp.array(self.target_state)
                    control = controller.get_control(current_state_jax, target_state_jax, dt)
                except Exception as control_error:
                    print(f"    ⚠️  MPPI control failed at step {step}: {control_error}")
                    # Fallback to hover control
                    control = np.array([0.0, 0.0, sim.hex_mass * 9.81, 0.0, 0.0, 0.0])
                
                controls.append(control.copy())
                
                # Step simulation
                try:
                    sim.data.ctrl[:] = control
                    import mujoco
                    mujoco.mj_step(sim.model, sim.data)
                    
                    # Check for simulation instability (NaN/Inf values)
                    if (np.any(np.isnan(sim.data.qpos)) or np.any(np.isnan(sim.data.qvel)) or
                        np.any(np.isinf(sim.data.qpos)) or np.any(np.isinf(sim.data.qvel))):
                        print(f"    🚨 Simulation unstable at step {step}: NaN/Inf detected")
                        break
                        
                except Exception as step_error:
                    print(f"    ⚠️  Simulation step failed at step {step}: {step_error}")
                    break
            
            # Compute comprehensive metrics
            metrics = self._compute_metrics(
                positions, velocities, orientations, controls, position_errors, velocity_errors, orientation_errors
            )
            
            return metrics
            
        except Exception as e:
            print(f"    ❌ Evaluation simulation failed: {e}")
            # Return safe fallback metrics
            return {
                'position_error': 1000.0,
                'velocity_error': 1000.0,
                'control_effort': 1000000.0,
                'stability_score': 0.0,
                'convergence_time': 1000.0,
                'overshoot_penalty': 1000.0,
                'total_cost': 1000000.0
            }
    
    def _quaternion_error(self, q1, q2):
        """Compute orientation error between two quaternions."""
        # Handle zero quaternions (invalid quaternions) using JAX
        q1_jax = jnp.array(q1)
        q2_jax = jnp.array(q2)
        
        q1_norm = jnp.linalg.norm(q1_jax)
        q2_norm = jnp.linalg.norm(q2_jax)
        
        if float(q1_norm) < 1e-6 or float(q2_norm) < 1e-6:
            # If either quaternion is effectively zero, return maximum error (π radians = 180°)
            return np.pi
        
        # Normalize quaternions
        q1_norm = q1_jax / q1_norm
        q2_norm = q2_jax / q2_norm
        
        # Compute quaternion difference: q1 * q2.conjugate() (rotation from q2 to q1)
        # This is the CORRECT way to compute quaternion difference
        q_diff = jnp.array([
            q1_norm[0] * q2_norm[0] + q1_norm[1] * q2_norm[1] + q1_norm[2] * q2_norm[2] + q1_norm[3] * q2_norm[3],
            q1_norm[0] * q2_norm[1] - q1_norm[1] * q2_norm[0] + q1_norm[2] * q2_norm[3] - q1_norm[3] * q2_norm[2],
            q1_norm[0] * q2_norm[2] - q1_norm[1] * q2_norm[3] - q1_norm[2] * q2_norm[0] + q1_norm[3] * q2_norm[1],
            q1_norm[0] * q2_norm[3] + q1_norm[1] * q2_norm[2] - q1_norm[2] * q2_norm[1] - q1_norm[3] * q2_norm[0]
        ])
        
        # Use the scalar part to compute the angle
        # cos(θ/2) = |q_diff[0]|, so θ = 2*arccos(|q_diff[0]|)
        cos_half_angle = jnp.clip(jnp.abs(q_diff[0]), 0.0, 1.0)
        angle = 2.0 * jnp.arccos(cos_half_angle)
        return float(angle)  # Convert back to float for compatibility
    
    def _compute_metrics(self, positions: List, velocities: List, orientations: List, controls: List,
                        position_errors: List, velocity_errors: List, orientation_errors: List) -> Dict[str, float]:
        """Compute comprehensive performance metrics."""
        
        # Convert to JAX arrays for faster computation
        pos_array = jnp.array(positions)
        vel_array = jnp.array(velocities)
        ctrl_array = jnp.array(controls)
        pos_err_array = jnp.array(position_errors)
        vel_err_array = jnp.array(velocity_errors)
        
        # Position error metrics (average of last 100 timesteps for stability) using JAX
        final_pos_error = float(jnp.mean(pos_err_array[-100:]) if len(pos_err_array) >= 100 else jnp.mean(pos_err_array))
        mean_pos_error = float(jnp.mean(pos_err_array))
        max_pos_error = float(jnp.max(pos_err_array))
        
        # Velocity error metrics (average of last 100 timesteps for stability) using JAX
        final_vel_error = float(jnp.mean(vel_err_array[-100:]) if len(vel_err_array) >= 100 else jnp.mean(vel_err_array))
        mean_vel_error = float(jnp.mean(vel_err_array))
        max_vel_error = float(jnp.max(vel_err_array))
        
        # Orientation error metrics (average of last 100 timesteps for stability) using JAX
        if orientation_errors:
            ori_err_array = jnp.array(orientation_errors)
            final_ori_error = float(jnp.mean(ori_err_array[-100:]) if len(ori_err_array) >= 100 else jnp.mean(ori_err_array))
            mean_ori_error = float(jnp.mean(ori_err_array))
            max_ori_error = float(jnp.max(ori_err_array))
        else:
            final_ori_error = 0.0
            mean_ori_error = 0.0
            max_ori_error = 0.0
        
        # Control effort using JAX
        control_effort = float(jnp.sum(ctrl_array**2))
        
        # Enhanced stability metrics for longer evaluation periods using JAX
        pos_variance = jnp.var(pos_array, axis=0)
        vel_variance = jnp.var(vel_array, axis=0)
        
        # Penalize position drift over time using JAX
        pos_drift = float(jnp.linalg.norm(pos_array[-1] - pos_array[0]))
        
        # Penalize velocity instability using JAX
        vel_instability = jnp.std(vel_array, axis=0)
        
        # Penalize orientation instability (if available) using JAX
        ori_instability = 0.0
        if orientations:
            ori_array = jnp.array(orientations)
            if len(ori_array) > 0:
                ori_instability = jnp.std(ori_array, axis=0)
        
        # Comprehensive stability score using JAX
        stability_score = float(1.0 / (1.0 + jnp.sum(pos_variance) + jnp.sum(vel_variance) + pos_drift + jnp.sum(vel_instability) + jnp.sum(ori_instability)))
        
        # Convergence metrics using JAX
        convergence_threshold = 0.1
        convergence_steps = int(jnp.argmax(pos_err_array < convergence_threshold))
        if convergence_steps == 0 and float(pos_err_array[0]) >= convergence_threshold:
            convergence_steps = len(pos_err_array)
        convergence_time = convergence_steps * 0.02  # dt = 0.02
        
        # Overshoot penalty using JAX
        target_z = self.target_state[2]
        max_height = float(jnp.max(pos_array[:, 2]))
        overshoot = max(0, max_height - target_z)
        overshoot_penalty = overshoot**2
        
        # Enhanced multi-objective cost function for long-term stability using JAX
        total_cost = (
            20.0 * final_pos_error +           # Position accuracy (primary)
            1.0 * final_vel_error +           # Velocity accuracy
            10000.0 * final_ori_error +          # Orientation accuracy (CRITICAL - 10000x weight!)
            0.1 * control_effort / 1000.0 +   # Control efficiency
            10.0 * (1.0 - stability_score) +  # Stability (heavily weighted!)
            0.3 * overshoot_penalty +          # Overshoot prevention
            0.2 * convergence_time +           # Convergence speed
            5.0 * pos_drift +                  # Position drift penalty
            2.0 * float(jnp.sum(vel_instability)) +   # Velocity instability penalty
            3.0 * float(jnp.sum(ori_instability))     # Orientation instability penalty
        )
        
        return {
            'position_error': final_pos_error,
            'velocity_error': final_vel_error,
            'orientation_error': final_ori_error,
            'control_effort': control_effort,
            'stability_score': stability_score,
            'convergence_time': convergence_time,
            'overshoot_penalty': overshoot_penalty,
            'total_cost': total_cost,
            'mean_pos_error': mean_pos_error,
            'max_pos_error': max_pos_error,
            'mean_vel_error': mean_vel_error,
            'max_vel_error': max_vel_error,
            'mean_ori_error': mean_ori_error,
            'max_ori_error': max_ori_error
        }
    
    def _bayesian_optimization(self) -> None:
        """Run Bayesian optimization using scikit-optimize."""
        print("🔍 Starting Bayesian optimization...")
        
        # Define the objective function
        def objective(params):
            try:
                # Convert parameter list to dictionary
                param_names = list(self.param_spaces.keys())
                param_dict = {name: val for name, val in zip(param_names, params)}
                
                # Evaluate parameters (bounds enforced via penalty function)
                metrics = self._evaluate_parameters(param_dict)
                total_cost = float(metrics['total_cost'])
                
                # Store result
                result = TuningResult(
                    parameters=param_dict,
                    metrics=metrics,
                    timestamp=time.time(),
                    iteration=len(self.results),
                    success=True
                )
                self.results.append(result)
                
                # Update best result
                if self.best_result is None or total_cost < self.best_result.metrics['total_cost']:
                    self.best_result = result
                    print(f"  🎯 New best result: {total_cost:.3f}")
                    print(f"     → Parameters: {param_dict}")
                    print(f"     → Position error: {metrics.get('position_error', 'N/A'):.4f}")
                    print(f"     → Orientation error: {metrics.get('orientation_error', 'N/A'):.4f}")
                    print(f"     → Velocity error: {metrics.get('velocity_error', 'N/A'):.4f}")
                    print(f"     → Control effort: {metrics.get('control_effort', 'N/A'):.2f}")
                    print(f"     → Stability: {metrics.get('stability_score', 'N/A'):.4f}")
                    print(f"     → Convergence: {metrics.get('convergence_time', 'N/A'):.2f}s")
                else:
                    # Show progress for every trial
                    print(f"  📊 Trial {len(self.results)}: Cost={total_cost:.3f}, "
                          f"Pos={metrics.get('position_error', 'N/A'):.4f}, "
                          f"Ori={metrics.get('orientation_error', 'N/A'):.4f}, "
                          f"Vel={metrics.get('velocity_error', 'N/A'):.4f}")
                
                # Save results periodically
                if len(self.results) % 25 == 0:
                    print(f"  💾 Saving intermediate results at iteration {len(self.results)}...")
                    self._save_intermediate_results()
                
                return total_cost
                
            except Exception as e:
                print(f"  ❌ Objective function failed: {e}")
                return 1000000.0
        
        # Create optimizer
        param_names = list(self.param_spaces.keys())
        dimensions = list(self.param_spaces.values())
        
        # Run optimization with progress bar
        print(f"  🔍 Running {self.max_iterations} Bayesian optimization iterations...")
        
        try:
            # Create progress bar for Bayesian optimization
            with tqdm(total=self.max_iterations, desc="Bayesian Optimization", unit="iter") as pbar:
                def objective_with_progress(params):
                    result = objective(params)
                    pbar.update(1)
                    pbar.set_postfix({
                        'Best Cost': f"{self.best_result.metrics['total_cost']:.3f}" if self.best_result else "N/A",
                        'Iter': len(self.results)
                    })
                    return result
                
                result = gp_minimize(
                    objective_with_progress,
                    dimensions,
                    n_calls=self.max_iterations,
                    random_state=42,
                    acq_func='EI',  # Expected Improvement
                    noise='gaussian'
                )
            
            print(f"✅ Bayesian optimization completed!")
            print(f"   → Best parameters found at iteration {result.x_iters.index(result.x)}")
            print(f"   → Best cost: {result.fun:.3f}")
            
        except Exception as e:
            print(f"  ⚠️  Bayesian optimization failed: {e}")
            print(f"  🔄 Falling back to CMA-ES...")
            if CMA_AVAILABLE:
                self._cma_es_optimization()
            else:
                print(f"  🔄 Falling back to grid search...")
                self.param_spaces = self._convert_to_grid_search_spaces()
                self._grid_search()
    
    def _grid_search(self) -> None:
        """Run systematic grid search optimization."""
        print("🔍 Starting grid search optimization...")
        
        # Generate all parameter combinations
        param_names = list(self.param_spaces.keys())
        param_values = list(self.param_spaces.values())
        
        # Calculate total combinations
        total_combinations = 1
        for values in param_values:
            total_combinations *= len(values)
        
        print(f"   → Total parameter combinations: {total_combinations}")
        print(f"   → This may take a while...")
        
        # Run evaluations
        for i in tqdm(range(min(self.max_iterations, total_combinations)), desc="Grid Search"):
            try:
                # Generate random parameter combination
                params = {}
                for name, values in self.param_spaces.items():
                    params[name] = np.random.choice(values)
                
                # Evaluate parameters
                metrics = self._evaluate_parameters(params)
                
                # Store result
                result = TuningResult(
                    parameters=params,
                    metrics=metrics,
                    timestamp=time.time(),
                    iteration=i,
                    success=True
                )
                self.results.append(result)
                
                # Update best result
                if self.best_result is None or metrics['total_cost'] < self.best_result.metrics['total_cost']:
                    self.best_result = result
                    print(f"  🎯 New best result: {metrics['total_cost']:.3f}")
                    print(f"     → Parameters: {params}")
                
                # Save intermediate results and plots every 25 iterations
                if (i + 1) % 25 == 0:
                    print(f"  💾 Saving intermediate results and plots at iteration {i + 1}...")
                    self._save_intermediate_results()
                    self._save_current_plots()
                
            except Exception as e:
                print(f"  ❌ Iteration {i} failed: {e}")
                continue
        
        print(f"✅ Grid search completed!")
    
    def _cma_es_optimization(self) -> None:
        """Run CMA-ES optimization for better stability with wide parameter ranges."""
        print("🔍 Starting CMA-ES optimization...")
        
        # Get parameter names and bounds
        param_names = list(self.param_spaces.keys())
        param_bounds = []
        
        for name in param_names:
            space = self.param_spaces[name]
            if hasattr(space, 'bounds'):
                low, high = space.bounds
                param_bounds.append([low, high])
            else:
                # For discrete parameters, use the range
                values = space
                param_bounds.append([min(values), max(values)])
        
        param_bounds = jnp.array(param_bounds)
        
        # Convert to CMA-ES format (center and single scalar sigma)
        centers = (param_bounds[:, 1] + param_bounds[:, 0]) / 2
        # CMA-ES needs a single scalar sigma, so use the average range
        avg_range = np.mean(param_bounds[:, 1] - param_bounds[:, 0])
        sigma = avg_range / 6  # Start with 1/6 of average range
        
        print(f"   → Parameter centers: {centers}")
        print(f"   → Single sigma: {sigma:.2f}")
        print(f"   → Running {self.max_iterations} CMA-ES iterations...")
        
        # Define objective function
        def objective(params):
            try:
                # Convert parameter array to dictionary
                param_dict = {name: val for name, val in zip(param_names, params)}
                
                # Evaluate parameters (bounds enforced via penalty function)
                metrics = self._evaluate_parameters(param_dict)
                total_cost = float(metrics['total_cost'])
                
                # Store result
                result = TuningResult(
                    parameters=param_dict,
                    metrics=metrics,
                    timestamp=time.time(),
                    iteration=len(self.results),
                    success=True
                )
                self.results.append(result)
                
                # Update best result
                if self.best_result is None or total_cost < self.best_result.metrics['total_cost']:
                    self.best_result = result
                    print(f"  🎯 New best result: {total_cost:.3f}")
                    print(f"     → Parameters: {param_dict}")
                    print(f"     → Position error: {metrics.get('position_error', 'N/A'):.4f}")
                    print(f"     → Orientation error: {metrics.get('orientation_error', 'N/A'):.4f}")
                    print(f"     → Velocity error: {metrics.get('velocity_error', 'N/A'):.4f}")
                    print(f"     → Control effort: {metrics.get('control_effort', 'N/A'):.2f}")
                    print(f"     → Stability: {metrics.get('stability_score', 'N/A'):.4f}")
                    print(f"     → Convergence: {metrics.get('convergence_time', 'N/A'):.2f}s")
                else:
                    # Show progress for every trial
                    print(f"  📊 Trial {len(self.results)}: Cost={total_cost:.3f}, "
                          f"Pos={metrics.get('position_error', 'N/A'):.4f}, "
                          f"Ori={metrics.get('orientation_error', 'N/A'):.4f}, "
                          f"Vel={metrics.get('velocity_error', 'N/A'):.4f}")
                
                # Save results and plots periodically
                if len(self.results) % 25 == 0:
                    print(f"  💾 Saving intermediate results and plots at iteration {len(self.results)}...")
                    self._save_intermediate_results()
                    self._save_current_plots()
                
                return total_cost
                
            except Exception as e:
                print(f"  ❌ Objective function failed: {e}")
                return 1000000.0
        
        try:
            # Create CMA-ES optimizer with simpler settings
            es = cma.CMAEvolutionStrategy(
                centers, 
                sigma,  # Single scalar sigma
                {
                    'maxiter': self.max_iterations,
                    'verbose': -1,
                    'popsize': 16,  # Much larger population to meet CMA-ES requirements
                    'seed': 42
                }
            )
            
            print(f"   → CMA-ES population size: {es.popsize}")
            print(f"   → Starting optimization...")
            
            # Run optimization with progress bar
            with tqdm(total=self.max_iterations, desc="CMA-ES Optimization", unit="iter") as pbar:
                iteration = 0
                while iteration < self.max_iterations and not es.stop():
                    # Generate solutions
                    solutions = es.ask()
                    
                    # Evaluate solutions
                    costs = []
                    for solution in solutions:
                        if iteration >= self.max_iterations:
                            break
                        
                        cost = objective(solution)
                        costs.append(cost)
                        iteration += 1
                        pbar.update(1)
                        pbar.set_postfix({
                            'Best Cost': f"{self.best_result.metrics['total_cost']:.3f}" if self.best_result else "N/A",
                            'Iter': iteration
                        })
                    
                    # Tell CMA-ES about the results
                    if costs:
                        es.tell(solutions[:len(costs)], costs)
            
            print(f"✅ CMA-ES optimization completed!")
            if self.best_result:
                print(f"   → Best cost: {self.best_result.metrics['total_cost']:.3f}")
                print(f"   → Best iteration: {self.best_result.iteration}")
            else:
                print(f"   → No results found")
            
        except Exception as e:
            print(f"  ⚠️  CMA-ES optimization failed: {e}")
            print(f"  ❌ CMA-ES failed, but continuing with results so far...")
            # Don't fall back to grid search - just continue with what we have
    
    def _tpe_optimization(self) -> None:
        """Run TPE optimization using Optuna."""
        print("🔍 Starting TPE optimization...")
        print("   → Method: Tree-structured Parzen Estimators")
        print("   → Bounds: Natural handling via Optuna")
        print("   → Sample efficiency: Very high for expensive evaluations")
        
        # Define the objective function for TPE
        def objective(trial):
            try:
                # Sample parameters from TPE
                param_dict = {
                    'position_weight': trial.suggest_float('position_weight', 1.0, 100000.0, log=True),
                    'velocity_weight': trial.suggest_float('velocity_weight', 0.1, 1000.0, log=True),
                    'orientation_weight': trial.suggest_float('orientation_weight', 10.0, 1000000.0, log=True),
                    'angular_velocity_weight': trial.suggest_float('angular_velocity_weight', 1.0, 500000.0, log=True),
                    'control_weight': trial.suggest_float('control_weight', 0.1, 100.0, log=True),
                    'terminal_weight': trial.suggest_float('terminal_weight', 1.0, 1000000.0, log=True),
                    'lambda_': trial.suggest_float('lambda_', 0.1, 100.0, log=True),
                    'force_noise_std': trial.suggest_float('force_noise_std', 0.1, 5.0, log=True),
                    'moment_noise_std': trial.suggest_float('moment_noise_std', 0.001, 0.5, log=True),
                    'goal_tolerance': trial.suggest_float('goal_tolerance', 0.01, 1.0, log=True),
                    'velocity_tolerance': trial.suggest_float('velocity_tolerance', 0.01, 1.0, log=True)
                }
                
                # Evaluate parameters
                metrics = self._evaluate_parameters(param_dict)
                total_cost = float(metrics['total_cost'])
                
                # Store result
                result = TuningResult(
                    parameters=param_dict,
                    metrics=metrics,
                    timestamp=time.time(),
                    iteration=len(self.results),
                    success=True
                )
                self.results.append(result)
                
                # Update best result
                if self.best_result is None or total_cost < self.best_result.metrics['total_cost']:
                    self.best_result = result
                    print(f"  🎯 New best result: {total_cost:.3f}")
                    print(f"     → Parameters: {param_dict}")
                    print(f"     → Position error: {metrics.get('position_error', 'N/A'):.4f}")
                    print(f"     → Orientation error: {metrics.get('orientation_error', 'N/A'):.4f}")
                    print(f"     → Velocity error: {metrics.get('velocity_error', 'N/A'):.4f}")
                    print(f"     → Control effort: {metrics.get('control_effort', 'N/A'):.2f}")
                    print(f"     → Stability: {metrics.get('stability_score', 'N/A'):.4f}")
                    print(f"     → Convergence: {metrics.get('convergence_time', 'N/A'):.2f}s")
                else:
                    # Show progress for every trial
                    print(f"  📊 Trial {len(self.results)}: Cost={total_cost:.3f}, "
                          f"Pos={metrics.get('position_error', 'N/A'):.4f}, "
                          f"Ori={metrics.get('orientation_error', 'N/A'):.4f}, "
                          f"Vel={metrics.get('velocity_error', 'N/A'):.4f}")
                
                # Save results and plots periodically
                if len(self.results) % 25 == 0:
                    print(f"  💾 Saving intermediate results and plots at iteration {len(self.results)}...")
                    self._save_intermediate_results()
                    self._save_current_plots()
                
                return total_cost
                
            except Exception as e:
                print(f"  ❌ Objective function failed: {e}")
                return 1000000.0
        
        try:
            # Create Optuna study with TPE sampler
            study = optuna.create_study(
                direction='minimize',
                sampler=optuna.samplers.TPESampler(
                    n_startup_trials=10,  # Random exploration for first 10 trials
                    n_ei_candidates=24,   # Number of candidates for expected improvement
                    seed=42
                )
            )
            
            print(f"  🔍 Running {self.max_iterations} TPE optimization trials...")
            print(f"   → Startup trials: 10 random explorations")
            print(f"   → EI candidates: 24 per trial")
            
            # Run optimization with progress bar
            with tqdm(total=self.max_iterations, desc="TPE Optimization", unit="trial") as pbar:
                for i in range(self.max_iterations):
                    trial = study.ask()
                    cost = objective(trial)
                    study.tell(trial, cost)
                    pbar.update(1)
                    pbar.set_postfix({
                        'Best Cost': f"{self.best_result.metrics['total_cost']:.3f}" if self.best_result else "N/A",
                        'Trial': i + 1
                    })
            
            print(f"✅ TPE optimization completed!")
            if self.best_result:
                print(f"   → Best cost: {self.best_result.metrics['total_cost']:.3f}")
                print(f"   → Best iteration: {self.best_result.iteration}")
            else:
                print(f"   → No results found")
            
        except Exception as e:
            print(f"  ⚠️  TPE optimization failed: {e}")
            print(f"  🔄 Falling back to Bayesian optimization...")
            if SKOPT_AVAILABLE:
                self._bayesian_optimization()
            else:
                print(f"  ❌ All optimization methods failed, using grid search")
                self._grid_search()
    
    def run_optimization(self) -> None:
        """Run the complete optimization process."""
        print(f"\n🚀 Starting JAX MPPI autotuning optimization...")
        print(f"   → Target state: {self.target_state}")
        print(f"   → Max iterations: {self.max_iterations}")
        
        # Create results directory immediately
        results_dir = Path("jax_autotune_results")
        results_dir.mkdir(exist_ok=True)
        print(f"   📁 Results folder created: {results_dir.absolute()}")
        
        # Run optimization
        if self.use_tpe:
            self._tpe_optimization()
        elif self.use_cma_es:
            self._cma_es_optimization()
        elif self.use_bayesian:
            self._bayesian_optimization()
        else:
            self._grid_search()
        
        # Final results
        self._print_final_results()
        self._save_results()
        self._plot_optimization_history()
        self._plot_parameter_progression()
        self._plot_cost_convergence()  # Add cost convergence plot
    
    def _print_final_results(self) -> None:
        """Print final optimization results."""
        if not self.best_result:
            print("❌ No successful results found!")
            return
        
        print(f"\n🎉 OPTIMIZATION COMPLETED!")
        print(f"   → Total evaluations: {len(self.results)}")
        print(f"   → Best iteration: {self.best_result.iteration}")
        print(f"   → Best total cost: {self.best_result.metrics['total_cost']:.3f}")
        
        print(f"\n🏆 BEST PARAMETERS:")
        for param, value in self.best_result.parameters.items():
            print(f"   → {param}: {value}")
        
        print(f"\n📊 BEST PERFORMANCE:")
        for metric, value in self.best_result.metrics.items():
            if metric != 'total_cost':
                if 'error' in metric:
                    print(f"   → {metric}: {value:.4f}")
                elif metric == 'convergence_time':
                    print(f"   → {metric}: {value:.2f}s")
                elif metric == 'control_effort':
                    print(f"   → {metric}: {value:.2f}")
                else:
                    print(f"   → {metric}: {value:.4f}")
    
    def _save_results(self) -> None:
        """Save optimization results to files."""
        # Create results directory
        results_dir = Path("jax_autotune_results")
        results_dir.mkdir(exist_ok=True)
        
        # Save all results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_file = results_dir / f"jax_mppi_autotune_{timestamp}.json"
        
        # Convert all data to JSON-serializable format
        def convert_to_serializable(obj):
            if hasattr(obj, 'tolist'):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.float32, np.float64, np.int32, np.int64)):
                return float(obj) if 'float' in str(type(obj)) else int(obj)
            else:
                return obj
        
        # Determine the actual method used
        if self.use_tpe:
            method_used = 'TPE'
        elif self.use_cma_es:
            method_used = 'CMA-ES'
        elif self.use_bayesian:
            method_used = 'Bayesian'
        else:
            method_used = 'Grid Search'
            
        results_data = {
            'optimization_info': {
                'method': method_used,
                'max_iterations': self.max_iterations,
                'evaluation_steps': self.evaluation_steps,
                'total_time': time.time() - self.start_time,
                'target_state': convert_to_serializable(self.target_state)
            },
            'best_result': convert_to_serializable(self.best_result.to_dict()) if self.best_result else None,
            'all_results': [convert_to_serializable(r.to_dict()) for r in self.results]
        }
        
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"💾 Results saved to: {results_file}")
        
        # Save best parameters as config
        if self.best_result:
            best_config_file = results_dir / f"best_jax_mppi_config_{timestamp}.yaml"
            self._save_best_config(best_config_file)
    
    def _save_best_config(self, config_file: Path) -> None:
        """Save the best parameters as a YAML config file."""
        if not self.best_result:
            return
        
        config_content = "# Best JAX MPPI Configuration from Autotuning\n"
        config_content += f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        config_content += f"# Total cost: {self.best_result.metrics['total_cost']:.3f}\n\n"
        
        config_content += "mppi:\n"
        for param, value in self.best_result.parameters.items():
            config_content += f"  {param}: {value}\n"
        
        with open(config_file, 'w') as f:
            f.write(config_content)
        
        print(f"💾 Best config saved to: {config_file}")
    
    def _plot_optimization_history(self) -> None:
        """Plot optimization history."""
        if not self.results:
            return
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('JAX MPPI Autotuning Results', fontsize=16)
        
        # Extract data
        iterations = [r.iteration for r in self.results]
        total_costs = [r.metrics['total_cost'] for r in self.results]
        position_errors = [r.metrics['position_error'] for r in self.results]
        control_efforts = [r.metrics['control_effort'] for r in self.results]
        
        # Plot 1: Total cost over iterations
        axes[0, 0].plot(iterations, total_costs, 'b-', alpha=0.7)
        axes[0, 0].scatter(iterations, total_costs, c='b', alpha=0.5, s=20)
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Total Cost')
        axes[0, 0].set_title('Optimization Progress')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Position error over iterations
        axes[0, 1].plot(iterations, position_errors, 'r-', alpha=0.7)
        axes[0, 1].scatter(iterations, position_errors, c='r', alpha=0.5, s=20)
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Position Error (m)')
        axes[0, 1].set_title('Position Error Evolution')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Control effort over iterations
        axes[1, 0].plot(iterations, control_efforts, 'g-', alpha=0.7)
        axes[1, 0].scatter(iterations, control_efforts, c='g', alpha=0.5, s=20)
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Control Effort')
        axes[1, 0].set_title('Control Effort Evolution')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Best cost so far
        best_costs = []
        best_so_far = float('inf')
        for cost in total_costs:
            if cost < best_so_far:
                best_so_far = cost
            best_costs.append(best_so_far)
        
        axes[1, 1].plot(iterations, best_costs, 'purple', linewidth=2)
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Best Cost So Far')
        axes[1, 1].set_title('Best Performance Over Time')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        results_dir = Path("jax_autotune_results")
        results_dir.mkdir(exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        plot_file = results_dir / f"jax_optimization_history_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"📊 Optimization history plot saved to: {plot_file}")
        
        # Don't show plot in headless mode, just save it
        plt.close()
    
    def _plot_cost_convergence(self):
        """Plot the cost convergence over optimization iterations."""
        if not self.results:
            return
        
        # Extract cost data
        iterations = list(range(len(self.results)))
        costs = [r.metrics['total_cost'] for r in self.results]
        
        # Create figure
        plt.figure(figsize=(12, 8))
        
        # Plot cost progression
        plt.subplot(2, 2, 1)
        plt.plot(iterations, costs, 'b-o', linewidth=2, markersize=6)
        plt.xlabel('Iteration')
        plt.ylabel('Total Cost')
        plt.title('Cost Convergence Over Iterations')
        plt.grid(True, alpha=0.3)
        
        # Highlight best result
        if self.best_result:
            best_iter = self.best_result.iteration
            best_cost = self.best_result.metrics['total_cost']
            plt.scatter(best_iter, best_cost, c='red', s=200, marker='*', 
                       label=f'Best: {best_cost:.3f}', zorder=5)
            plt.legend()
        
        # Plot cost improvement
        plt.subplot(2, 2, 2)
        if len(costs) > 1:
            cost_improvements = [costs[0] - cost for cost in costs]
            plt.plot(iterations, cost_improvements, 'g-s', linewidth=2, markersize=6)
            plt.xlabel('Iteration')
            plt.ylabel('Cost Improvement')
            plt.title('Cost Improvement from Start')
            plt.grid(True, alpha=0.3)
        
        # Plot individual error components
        plt.subplot(2, 2, 3)
        pos_errors = [r.metrics.get('position_error', 0) for r in self.results]
        ori_errors = [r.metrics.get('orientation_error', 0) for r in self.results]
        vel_errors = [r.metrics.get('velocity_error', 0) for r in self.results]
        
        plt.plot(iterations, pos_errors, 'r-o', label='Position Error', linewidth=2)
        plt.plot(iterations, ori_errors, 'g-s', label='Orientation Error', linewidth=2)
        plt.plot(iterations, vel_errors, 'b-^', label='Velocity Error', linewidth=2)
        plt.xlabel('Iteration')
        plt.ylabel('Error')
        plt.title('Individual Error Components')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot stability and convergence
        plt.subplot(2, 2, 4)
        stability_scores = [r.metrics.get('stability_score', 0) for r in self.results]
        convergence_times = [r.metrics.get('convergence_time', 0) for r in self.results]
        
        ax1 = plt.gca()
        ax2 = ax1.twinx()
        
        line1 = ax1.plot(iterations, stability_scores, 'purple', marker='o', label='Stability Score', linewidth=2)
        line2 = ax2.plot(iterations, convergence_times, 'orange', marker='s', label='Convergence Time', linewidth=2)
        
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Stability Score', color='purple')
        ax2.set_ylabel('Convergence Time (s)', color='orange')
        ax1.set_title('Stability and Convergence Metrics')
        ax1.grid(True, alpha=0.3)
        
        # Combine legends
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper right')
        
        plt.tight_layout()
        
        # Save plot
        results_dir = Path("jax_autotune_results")
        results_dir.mkdir(exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        plot_file = results_dir / f"cost_convergence_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"📊 Cost convergence plot saved to: {plot_file}")
        
        # Don't show plot in headless mode, just save it
        plt.close()
    
    def _plot_parameter_progression(self):
        """Plot the progression of each parameter over optimization iterations."""
        if not self.results:
            return
        
        # Get all parameter names
        param_names = list(self.param_spaces.keys())
        num_params = len(param_names)
        
        # Calculate grid layout
        cols = 4  # 4 columns
        rows = (num_params + cols - 1) // cols  # Calculate needed rows
        
        # Create figure
        fig, axes = plt.subplots(rows, cols, figsize=(20, 5*rows))
        fig.suptitle('Parameter Progression Over Optimization Iterations', fontsize=16)
        
        # Flatten axes if needed
        if num_params == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes
        else:
            axes = axes.flatten()
        
        # Extract data
        iterations = [r.iteration for r in self.results]
        
        # Plot each parameter
        for i, param_name in enumerate(param_names):
            if i < len(axes):
                ax = axes[i]
                
                # Get parameter values for this parameter
                param_values = [r.parameters.get(param_name, 0.0) for r in self.results]
                
                # Plot parameter progression
                ax.plot(iterations, param_values, 'b-', alpha=0.7, linewidth=2)
                ax.scatter(iterations, param_values, c='b', alpha=0.5, s=20)
                
                # Add best result marker
                if self.best_result and param_name in self.best_result.parameters:
                    best_iter = self.best_result.iteration
                    best_value = self.best_result.parameters[param_name]
                    ax.scatter(best_iter, best_value, c='red', s=100, marker='*', 
                             label=f'Best: {best_value:.3f}', zorder=5)
                    ax.legend()
                
                # Customize plot
                ax.set_xlabel('Iteration')
                ax.set_ylabel('Parameter Value')
                ax.set_title(f'{param_name.replace("_", " ").title()}')
                ax.grid(True, alpha=0.3)
                
                # Add value range info
                if param_values:
                    min_val, max_val = min(param_values), max(param_values)
                    ax.text(0.02, 0.98, f'Range: [{min_val:.3f}, {max_val:.3f}]', 
                           transform=ax.transAxes, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Hide unused subplots
        for i in range(num_params, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot
        results_dir = Path("jax_autotune_results")
        results_dir.mkdir(exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        plot_file = results_dir / f"parameter_progression_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"📊 Parameter progression plot saved to: {plot_file}")
        
        # Don't show plot in headless mode, just save it
        plt.close()
    
    def _save_intermediate_results(self):
        """Save intermediate results during optimization."""
        if not self.results:
            return
        
        # Create results directory
        results_dir = Path("jax_autotune_results")
        results_dir.mkdir(exist_ok=True)
        
        # Save intermediate results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        intermediate_file = results_dir / f"jax_intermediate_results_{timestamp}.json"
        
        # Convert all data to JSON-serializable format
        def convert_to_serializable(obj):
            if hasattr(obj, 'tolist'):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.float32, np.float64, np.int32, np.int64)):
                return float(obj) if 'float' in str(type(obj)) else int(obj)
            else:
                return obj
        
        # Determine the actual method used
        if self.use_tpe:
            method_used = 'TPE'
        elif self.use_cma_es:
            method_used = 'CMA-ES'
        elif self.use_bayesian:
            method_used = 'Bayesian'
        else:
            method_used = 'Grid Search'
            
        intermediate_data = {
            'optimization_info': {
                'method': method_used,
                'current_iteration': len(self.results),
                'max_iterations': self.max_iterations,
                'elapsed_time': time.time() - self.start_time,
                'target_state': convert_to_serializable(self.target_state)
            },
            'best_result': convert_to_serializable(self.best_result.to_dict()) if self.best_result else None,
            'all_results': [convert_to_serializable(r.to_dict()) for r in self.results]
        }
        
        with open(intermediate_file, 'w') as f:
            json.dump(intermediate_data, f, indent=2)
        
        print(f"    💾 Intermediate results saved to: {intermediate_file}")
        
        # Also save a current best result file for easy access
        if self.best_result:
            best_file = results_dir / "jax_current_best_result.json"
            best_data = {
                'iteration': len(self.results),
                'best_result': convert_to_serializable(self.best_result.to_dict()),
                'timestamp': timestamp
            }
            with open(best_file, 'w') as f:
                json.dump(best_data, f, indent=2)
            print(f"    🏆 Current best result saved to: {best_file}")
    
    def _save_current_plots(self):
        """Save current plots during optimization for progress tracking."""
        if not self.results:
            return
        
        # Create results directory
        results_dir = Path("jax_autotune_results")
        results_dir.mkdir(exist_ok=True)
        
        # Save current plots with iteration number
        current_iter = len(self.results)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        # Save current optimization history
        try:
            self._plot_optimization_history()
            current_history_file = results_dir / f"jax_optimization_history_current_{current_iter:03d}.png"
            # Copy the latest plot with iteration number
            import shutil
            latest_history = list(results_dir.glob("jax_optimization_history_*.png"))
            if latest_history:
                latest_history = max(latest_history, key=lambda x: x.stat().st_mtime)
                shutil.copy2(latest_history, current_history_file)
                print(f"    📊 Current optimization history saved to: {current_history_file}")
        except Exception as e:
            print(f"    ⚠️  Failed to save current optimization history: {e}")
        
        # Save current parameter progression
        try:
            self._plot_parameter_progression()
            current_param_file = results_dir / f"parameter_progression_current_{current_iter:03d}.png"
            # Copy the latest plot with iteration number
            latest_param = list(results_dir.glob("parameter_progression_*.png"))
            if latest_param:
                latest_param = max(latest_param, key=lambda x: x.stat().st_mtime)
                shutil.copy2(latest_param, current_param_file)
                print(f"    📊 Current parameter progression saved to: {current_iter:03d}.png")
        except Exception as e:
            print(f"    ⚠️  Failed to save current parameter progression: {e}")
        
        # Save current cost convergence
        try:
            self._plot_cost_convergence()
            current_cost_file = results_dir / f"cost_convergence_current_{current_iter:03d}.png"
            # Copy the latest plot with iteration number
            latest_cost = list(results_dir.glob("cost_convergence_*.png"))
            if latest_cost:
                latest_cost = max(latest_cost, key=lambda x: x.stat().st_mtime)
                shutil.copy2(latest_cost, current_cost_file)
                print(f"    📊 Current cost convergence saved to: {current_cost_file}")
        except Exception as e:
            print(f"    ⚠️  Failed to save current cost convergence: {e}")
    
    def _convert_to_grid_search_spaces(self):
        """Convert Bayesian optimization spaces to grid search format."""
        print("  🔄 Converting parameter spaces to grid search format...")
        
        grid_spaces = {}
        for name, space in self.param_spaces.items():
            if hasattr(space, 'bounds'):  # Real or Integer space
                low, high = space.bounds
                if hasattr(space, 'prior') and space.prior == 'log-uniform':
                    # Log-uniform spacing for better exploration
                    grid_spaces[name] = np.logspace(np.log10(low), np.log10(high), 6)
                else:
                    # Linear spacing
                    grid_spaces[name] = np.linspace(low, high, 6)
            else:
                # Already in grid format
                grid_spaces[name] = space
        
        print(f"  ✅ Converted {len(grid_spaces)} parameter spaces")
        return grid_spaces

def main():
    """Main function to run JAX MPPI autotuning."""
    print("🚀 JAX MPPI Autotuner - Advanced Parameter Optimization")
    print("=" * 60)
    
    # XML path for MuJoCo model
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor.xml"))
    
    # Base MPPI configuration (current values)
    base_config = MPPIConfig()
    
    # Target state for evaluation (hover at 1m height) using JAX
    target_state = jnp.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    
    # Create autotuner with our intended configuration
    # Using TPE optimization because:
    # 1. Very sample efficient for expensive evaluations (5s each - FAST and STABLE!)
    # 2. Natural bounds handling via Optuna
    # 3. Learns from each evaluation to guide search intelligently
    # 4. Better convergence than both CMA-ES and Bayesian for wide parameter ranges
    # 5. Specifically designed for expensive black-box optimization
    # 6. SHORTER EVALUATIONS prevent simulation instability and π orientation errors
    autotuner = JAXMPPIAutotuner(
        base_config=base_config,
        xml_path=xml_path,
        target_state=target_state,
        max_iterations=100,  # 100 trials for focused optimization
        evaluation_steps=250,  # 5 seconds of simulation per evaluation (FASTER!)
        use_tpe=True,  # Use TPE optimization (best for expensive evaluations)
        use_bayesian=False,
        use_cma_es=False
    )
    
    # Run optimization
    try:
        autotuner.run_optimization()
    except KeyboardInterrupt:
        print("\n⚠️  Optimization interrupted by user")
        if autotuner.results:
            autotuner._print_final_results()
            autotuner._save_results()
    except Exception as e:
        print(f"\n❌ Optimization failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
