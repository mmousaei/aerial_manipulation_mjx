#!/usr/bin/env python3
"""
Optimized MPPI Controller using JAX vmap for control generation and cost computation.
This version uses JAX vmap for vectorizable operations while keeping MuJoCo rollouts outside JIT.
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")

import numpy as np
import time
import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
from typing import Tuple, Optional
from dataclasses import dataclass
from functools import partial

jax.config.update("jax_platform_name", "gpu")

# Toggle verbose MPPI internal prints with env var MPPI_DEBUG=1
_MPPI_DEBUG = os.environ.get("MPPI_DEBUG", "0") == "1"

def _quat_angle(q, qt):
    """Compute geodesic angle between quaternions in [0, pi]."""
    # Normalize quaternions to avoid numerical issues
    q = q / (jnp.linalg.norm(q) + 1e-9)
    qt = qt / (jnp.linalg.norm(qt) + 1e-9)
    dot = jnp.clip(jnp.dot(q, qt), -1.0, 1.0)
    return 2.0 * jnp.arccos(jnp.abs(dot))

@dataclass
class MPPIConfig:
    """MPPI configuration parameters."""
    horizon: int = 20
    num_samples: int = 1024
    temperature: float = 10
    noise_std_f: float = 0.0
    noise_std_moment: float = 0.0
    position_weight: float = 1000.0
    velocity_weight: float = 10000.0
    orientation_weight: float = 10000.0
    angular_velocity_weight: float = 50.0
    control_weight: float = 10
    terminal_weight: float = 10.0
    noise_smoothing_alpha: float = 0.7  # Temporal smoothing of exploration noise
    control_smoothing_alpha: float = 0.8  # EMA smoothing of control sequence

class MPPIController:
    """
    Optimized MPPI Controller using JAX vmap for vectorizable operations.
    Control generation and cost computation use JAX vmap, MuJoCo rollouts are optimized but not JIT compiled.
    """
    
    def __init__(self, config: MPPIConfig, mujoco_model: mujoco.MjModel, mujoco_data: mujoco.MjData):
        """Initialize the optimized MPPI controller."""
        self.config = config
        self.mujoco_model = mujoco_model
        self.mujoco_data = mujoco_data
        
        # Optional debug
        if _MPPI_DEBUG:
            print(f"🔧 MPPI INIT DEBUG: pos_weight={config.position_weight}, vel_weight={config.velocity_weight}, temp={config.temperature}")
            print(f"🔧 MPPI NOISE DEBUG: noise_std_f={config.noise_std_f}, noise_std_moment={config.noise_std_moment}")
        
        # Assert actuator layout assumptions
        assert self.mujoco_model.nu == 6, "Model must expose a 6-D wrench actuator layout (Fx,Fy,Fz,Mx,My,Mz)."
        
        # Deterministic RNG across timesteps
        self.rng = jax.random.PRNGKey(0)
        
        # MPPI state persistence for receding horizon
        self.previous_optimal_control = None  # Store previous solution
        self.is_first_step = True  # Track if this is the first step
        
        # JIT compile the vectorizable functions
        self._compute_terminal_cost_jitted = jax.jit(self._compute_terminal_cost)
        self._compute_stage_cost_jitted = jax.jit(self._compute_stage_cost)
        self._compute_weights_jitted = jax.jit(self._compute_weights)
        self._update_control_sequence_jitted = jax.jit(self._update_control_sequence)
        
        # Keep actuator ranges available if needed, but do not pre-clip controls in rollouts
        ctrl_rng = np.array(self.mujoco_model.actuator_ctrlrange, dtype=np.float32)
        self._ctrl_min = jnp.array(ctrl_rng[:, 0])
        self._ctrl_max = jnp.array(ctrl_rng[:, 1])
        
        # Create MJX model and base state for efficient JAX operations
        self.mjx_model = mjx.put_model(self.mujoco_model)
        self._mjx_base = mjx.make_data(self.mjx_model)
        
        # Store physics timestep for consistent substeps
        self._sim_dt = float(self.mujoco_model.opt.timestep)
        
        # Microbatch size for rollouts (bounds memory and compile size)
        self._chunk_size = 512  # Keep reasonable microbatch size
        
        # JIT the rollout chunk
        def rollout_chunk(initial_state, control_sequences_chunk, target_state, planning_dt, hover_force_base=None):
            # Helper functions in-scope for JIT compilation
            def vec_to_mjx_state(vec13):
                # Normalize quaternion to avoid numerical issues
                vec13 = vec13.at[6:10].set(vec13[6:10] / (jnp.linalg.norm(vec13[6:10]) + 1e-9))
                qpos = jnp.concatenate([vec13[:3], vec13[6:10]])
                # FIXED: MuJoCo qvel is [angular(3), linear(3)] - put angular first, then linear
                qvel = jnp.concatenate([vec13[10:13], vec13[3:6]])
                if qpos.shape[0] < self.mjx_model.nq:
                    qpos = jnp.pad(qpos, (0, self.mjx_model.nq - qpos.shape[0]))
                if qvel.shape[0] < self.mjx_model.nv:
                    qvel = jnp.pad(qvel, (0, self.mjx_model.nv - qvel.shape[0]))
                return self._mjx_base.replace(qpos=qpos, qvel=qvel)
            
            def mjx_state_to_vec(st):
                pos3 = st.qpos[:3]
                quat4 = st.qpos[3:7]
                # Normalize quaternion
                quat4 = quat4 / (jnp.linalg.norm(quat4) + 1e-9)
                # FIXED: MuJoCo qvel is [angular(3), linear(3)] - read linear from qvel[3:6], angular from qvel[:3]
                ang3 = st.qvel[:3]
                lin3 = st.qvel[3:6]
                return jnp.concatenate([pos3, lin3, quat4, ang3])
            
            B = control_sequences_chunk.shape[0]
            st0 = vec_to_mjx_state(initial_state)
            # Broadcast initial state without materializing repeats
            st0_batched = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), st0)
            
            def step_one(st, u):
                # Simple control application - let MuJoCo handle the physics
                temp_model = self.mjx_model.replace(opt=self.mjx_model.opt.replace(timestep=planning_dt))
                return mjx.step(temp_model, st.replace(ctrl=u))
            
            def rollout_one(st_b, U_T6):
                def one_step(carry_st, u_t):
                    next_st = step_one(carry_st, u_t)
                    st_vec = mjx_state_to_vec(next_st)
                    step_c = self._compute_stage_cost_jitted(st_vec, u_t, target_state)
                    return next_st, step_c
                final_st, step_costs_T = jax.lax.scan(one_step, st_b, U_T6)
                return final_st, jnp.sum(step_costs_T)
            
            # vmap over samples; each gets its own control sequence U_T6
            final_states_b, stage_costs_b = jax.vmap(rollout_one, in_axes=(0, 0), out_axes=(0, 0))(st0_batched, control_sequences_chunk)
            final_vecs_b = jax.vmap(mjx_state_to_vec)(final_states_b)
            return final_vecs_b, stage_costs_b
        
        self._rollout_chunk_jit = jax.jit(rollout_chunk, static_argnums=(3,))  # planning_dt is static
        
        # JIT compile control generation (this can be vectorized)
        # Use static_argnums for horizon and num_samples since they need to be concrete
        self._generate_perturbed_controls_jitted = jax.jit(
            self._generate_perturbed_controls_vectorized,
            static_argnums=(2, 3)  # horizon and num_samples are static
        )
        
        print(f"⚡ Optimized MPPI Controller initialized: horizon={config.horizon}, samples={config.num_samples}, temp={config.temperature}")
    
    def get_control(self, current_state: jnp.ndarray, target_state: jnp.ndarray, dt: float) -> jnp.ndarray:
        """
        Get optimal control using optimized MPPI with JAX vmap for control generation.
        
        Args:
            current_state: Current 13D state [pos(3), vel(3), quat(4), ang_vel(3)]
            target_state: Target 13D state
            dt: Time step
            
        Returns:
            Optimal control sequence [horizon, 6]
        """
        start_time = time.time()
        
        if _MPPI_DEBUG:
            print(f"🔍 GET_CONTROL DEBUG: pos_weight={self.config.position_weight}, vel_weight={self.config.velocity_weight}")
            test_vel = jnp.array([1.0, 1.0, 1.0])
            test_vel_cost = self.config.velocity_weight * jnp.dot(test_vel, test_vel)
            print(f"🔍 VELOCITY TEST: vel_weight={self.config.velocity_weight}, test_vel_cost={test_vel_cost}")
        
        # Use planning dt for internal MJX rollouts (consistent with planning rate)
        planning_dt = dt
        # Note: Internal rollouts now use planning dt for consistency
        
        # Normalize target quaternion
        target_q = target_state[6:10] / (jnp.linalg.norm(target_state[6:10]) + 1e-9)
        target_state = target_state.at[6:10].set(target_q)
        # Persist for hover tail
        self._last_target_quat = target_q
        
        self.rng, key = jax.random.split(self.rng)
        
        # Implement receding horizon: always use a sequence (T,6)
        if self.is_first_step or self.previous_optimal_control is None:
            # Simple hover control - let MPPI learn the optimal control
            total_mass = float(np.sum(self.mujoco_model.body_mass))
            hover_fz = total_mass * 9.81
            u0 = jnp.array([0.0, 0.0, hover_fz, 0.0, 0.0, 0.0], dtype=jnp.float32)
            base_control = jnp.tile(u0[None, :], (self.config.horizon, 1))
        else:
            base_control = self._shift_control_sequence(self.previous_optimal_control)
        
        # Generate perturbed control sequences using JAX vmap (this is JIT compiled!)
        control_sequences = self._generate_perturbed_controls_jitted(
            base_control, key, self.config.horizon, self.config.num_samples
        )
        
        # Run batch rollouts using MJX vmap with microbatching to bound memory
        all_final_states, all_stage_costs = self._batch_rollouts_mjx_vmap(
            current_state, control_sequences, target_state, planning_dt, None
        )
        

        
        # Compute terminal costs using JAX vmap (JIT compiled)
        terminal_costs = jax.vmap(lambda final_state: self._compute_terminal_cost_jitted(
            final_state, target_state
        ))(all_final_states)
        
        # MPPI cost: stage costs + terminal cost
        step_costs = all_stage_costs + terminal_costs
        

        
        # Compute weights using softmax (JIT compiled)
        weights = self._compute_weights_jitted(step_costs)
        
        # Update control sequence using weighted average (JIT compiled)
        optimal_control = self._update_control_sequence_jitted(
            base_control, control_sequences, weights
        )
        
        # Allow lateral forces so MPPI can track x/y targets
        
        # DEBUG: Log the first control for sanity check
        if self.is_first_step:
            print(f"🔍 MPPI u0: {np.asarray(optimal_control[0])}")
        

        
        # Add barrier before stopping timer for accurate timing
        optimal_control.block_until_ready()
        mppi_time = time.time() - start_time
        
        # Store optimal control for receding horizon (next step) with smoothing
        if self.previous_optimal_control is not None:
            self.previous_optimal_control = (
                self.config.control_smoothing_alpha * self.previous_optimal_control + 
                (1 - self.config.control_smoothing_alpha) * optimal_control
            )
        else:
            self.previous_optimal_control = optimal_control.copy()
        self.is_first_step = False
        
        print(f"🚀 Optimized MPPI completed in {mppi_time*1000:.2f}ms")
        
        # Compute cost breakdown for debugging
        cost_info = {
            'ess': 1.0 / jnp.sum(weights * weights),  # Effective Sample Size
            'total_cost': jnp.mean(step_costs),
            'terminal_cost': jnp.mean(terminal_costs),
            'stage_cost': jnp.mean(all_stage_costs),
            'weights': weights
        }
        
        return optimal_control, cost_info
    
    def _generate_perturbed_controls_vectorized(self, base_control: jnp.ndarray, 
                                              key: jax.random.PRNGKey, 
                                              horizon: int, num_samples: int) -> jnp.ndarray:
        """Generate perturbed control sequences with temporal smoothing."""
        # Fix 4: Streamlined RNG generation
        kf, km = jax.random.split(key)
        eps_f = jax.random.normal(kf, (num_samples, horizon, 3)) * self.config.noise_std_f
        eps_m = jax.random.normal(km, (num_samples, horizon, 3)) * self.config.noise_std_moment
        noise = jnp.concatenate([eps_f, eps_m], axis=-1)
        
        # DEBUG: Print actual noise values being used
        print(f"🔍 NOISE DEBUG: noise_std_f={self.config.noise_std_f}, noise_std_moment={self.config.noise_std_moment}")
        print(f"🔍 NOISE DEBUG: eps_f max={jnp.max(jnp.abs(eps_f))}, eps_m max={jnp.max(jnp.abs(eps_m))}")
        
        # Fix 8: Temporal smoothing of exploration noise
        def smooth_noise(eps_T6):
            def filt(carry, e_t):
                n_t = self.config.noise_smoothing_alpha * carry + jnp.sqrt(1 - self.config.noise_smoothing_alpha**2) * e_t
                return n_t, n_t
            _, seq = jax.lax.scan(filt, jnp.zeros(6), eps_T6)
            return seq
        
        noise = jax.vmap(smooth_noise)(noise)
        
        return base_control[None, :, :] + noise
    
    def _batch_rollouts_mjx_vmap(self, initial_state: jnp.ndarray, 
                                control_sequences: jnp.ndarray, 
                                target_state: jnp.ndarray,
                                planning_dt: float,
                                hover_force_base: jnp.ndarray = None) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Microbatched MJX rollouts to bound memory and avoid huge jitted graphs."""
        S = control_sequences.shape[0]
        finals_list = []
        costs_list = []
        
        # microbatch loop with padding to fixed chunk size
        cs = self._chunk_size
        for i in range(0, S, cs):
            chunk = control_sequences[i:i+cs]
            pad = cs - chunk.shape[0]
            if pad > 0:
                chunk = jnp.concatenate([chunk, jnp.repeat(chunk[-1:], pad, axis=0)], axis=0)
            # Forward the base hover force so per-step delta is computed correctly
            f, c = self._rollout_chunk_jit(initial_state, chunk, target_state, planning_dt, None)
            if pad > 0:
                f = f[:-pad]
                c = c[:-pad]
            finals_list.append(f)
            costs_list.append(c)
        
        return jnp.concatenate(finals_list, axis=0), jnp.concatenate(costs_list, axis=0)
    
    def _single_rollout_optimized(self, initial_state: np.ndarray, 
                                 control_sequence: np.ndarray, dt: float, 
                                 rollout_data: mujoco.MjData, target_state: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run single rollout with proper MPPI stage costs over the horizon."""
        
        # Reset to initial state
        mujoco.mj_resetData(self.mujoco_model, rollout_data)
        odome
        rollout_data.qpos[:3] = initial_state[:3]      # position
        rollout_data.qpos[3:7] = initial_state[6:10]   # quaternion
        # FIXED: MuJoCo qvel is [angular(3), linear(3)] - put angular first, then linear
        rollout_data.qvel[:3] = initial_state[10:13]  # angular velocity
        rollout_data.qvel[3:6] = initial_state[3:6]     # linear velocity
        
        # Forward kinematics
        mujoco.mj_forward(self.mujoco_model, rollout_data)
        
        # Run rollout with proper MPPI stage costs
        current_state = initial_state.copy()
        total_stage_cost = 0.0
        
        for step in range(len(control_sequence)):
            # Apply control
            rollout_data.ctrl[:3] = control_sequence[step][:3]  # forces
            rollout_data.ctrl[3:6] = control_sequence[step][3:6]  # moments
            
            # Step simulation
            mujoco.mj_step(self.mujoco_model, rollout_data)
            
            # Extract new state
            current_state = np.concatenate([
                rollout_data.qpos[:3],      # position
                # FIXED: MuJoCo qvel is [angular(3), linear(3)] - read linear from qvel[3:6], angular from qvel[:3]
                rollout_data.qvel[3:6],      # linear velocity
                rollout_data.qpos[3:7],     # quaternion
                rollout_data.qvel[:3]      # angular velocity
            ])
            
            # Compute proper MPPI stage cost for this step
            step_cost = self._compute_stage_cost_jitted(current_state, control_sequence[step], target_state)
            total_stage_cost += step_cost
        
        return current_state, total_stage_cost
    
    def _compute_terminal_cost(self, final_state: jnp.ndarray, target_state: jnp.ndarray) -> float:
        """Compute terminal cost for final state (JIT compiled)."""
        pos_err = final_state[:3] - target_state[:3]
        vel_err = final_state[3:6] - target_state[3:6]
        ang_err = _quat_angle(final_state[6:10], target_state[6:10])
        omg_err = final_state[10:13] - target_state[10:13]
        
        pos_terminal_cost = self.config.position_weight * jnp.dot(pos_err, pos_err)  # Much higher weight
        orientation_terminal_cost = self.config.orientation_weight * ang_err * ang_err  # Reduced from 50000.0
        velocity_terminal_cost = self.config.velocity_weight * jnp.dot(vel_err, vel_err)
        angular_velocity_terminal_cost = self.config.angular_velocity_weight * jnp.dot(omg_err, omg_err)
        
        w = self.config.terminal_weight
        return w * (
            pos_terminal_cost +
            orientation_terminal_cost +
            velocity_terminal_cost +
            angular_velocity_terminal_cost
        )
    
    def _compute_stage_cost(self, state: jnp.ndarray, control: jnp.ndarray, target_state: jnp.ndarray) -> float:
        """JAX version of stage cost for use in vectorized rollouts (JIT compiled)."""
        pos = state[:3]
        vel = state[3:6]
        quat = state[6:10]
        omega = state[10:13]
        
        pos_err = pos - target_state[:3]
        angle = _quat_angle(quat, target_state[6:10])
        
        if _MPPI_DEBUG:
            print(f"🔍 STAGE COST DEBUG: pos_weight={self.config.position_weight}, vel_weight={self.config.velocity_weight}, temp={self.config.temperature}")
        
        # Strong position cost to prevent drift
        # 1. Position cost with very high weight
        pos_cost = self.config.position_weight * jnp.dot(pos_err, pos_err)  # Much higher weight
        
        # 2. Orientation cost using quaternion geodesic distance (reduced weight)
        orientation_cost = self.config.orientation_weight * (angle * angle)  # Reduced from 50000.0
        
        # 3. Velocity damping to prevent excessive movement
        velocity_cost = self.config.velocity_weight * jnp.dot(vel, vel)
        
        # 4. Angular velocity damping to prevent oscillations
        angular_velocity_cost = self.config.angular_velocity_weight * jnp.dot(omega, omega)
        
        return (
            pos_cost +
            orientation_cost +
            velocity_cost +
            angular_velocity_cost +
            self.config.control_weight * jnp.dot(control, control)
        )
    
    def _compute_weights(self, costs: jnp.ndarray) -> jnp.ndarray:
        """Compute weights using softmax with robust spread scaling (JIT compiled)."""
        c = costs - jnp.min(costs)
        # Robust spread to avoid both collapse and over-flattening
        spread = jnp.maximum(jnp.std(c), 1e-6)
        spread = jnp.clip(spread, 1e-3, 1e3)
        temp = jnp.maximum(self.config.temperature, 1e-6)
        weights = jax.nn.softmax(-c / (temp * spread))
        weights = jnp.maximum(weights, 1e-8)
        weights = weights / jnp.sum(weights)
        return weights
    
    def _update_control_sequence(self, base_control: jnp.ndarray, 
                                control_sequences: jnp.ndarray, 
                                weights: jnp.ndarray) -> jnp.ndarray:
        """Update control sequence using weighted average (JIT compiled)."""
        # Expand weights for broadcasting
        weights_expanded = weights[:, jnp.newaxis, jnp.newaxis]  # [num_samples, 1, 1]
        
        # Weighted average across samples
        optimal_control = jnp.sum(weights_expanded * control_sequences, axis=0)
        
        return optimal_control  # Shape: [horizon, 6]
    
    def _shift_control_sequence(self, control_sequence: jnp.ndarray) -> jnp.ndarray:
        """Shift control sequence for receding horizon: remove first control, add hover at end."""
        # Remove first control (already executed)
        shifted = control_sequence[1:]
        
        # Add orientation-consistent hover at the end (extend horizon)
        q = self._last_target_quat if hasattr(self, '_last_target_quat') else None
        if q is None:
            total_mass = float(np.sum(self.mujoco_model.body_mass))
            hover_fz = total_mass * 9.81
            u_hover = jnp.array([0., 0., hover_fz, 0., 0., 0.], dtype=jnp.float32)
        else:
            w, x, y, z = q
            R = jnp.array([
                [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
                [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
                [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
            ], dtype=jnp.float32)
            total_mass = float(np.sum(self.mujoco_model.body_mass))
            g_world = jnp.array([0.0, 0.0, total_mass * 9.81], dtype=jnp.float32)
            f_body = R.T @ g_world
            u_hover = jnp.concatenate([f_body, jnp.zeros(3, dtype=jnp.float32)])
        shifted = jnp.vstack([shifted, u_hover[None, :]])
        
        return shifted
