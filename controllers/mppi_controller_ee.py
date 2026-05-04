#!/usr/bin/env python3
"""
MPPI Controller variant that augments the state with 3D end-effector (EE) contact force
and adds a cost term to track a desired EE force target.

This implementation uses classic MuJoCo rollouts (MjData) so we can query contact forces
via mj_contactForce at each step. It keeps the controller simple and readable while
remaining reasonably fast for moderate sample counts.
"""

import os
import time
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import mujoco

from tools.misc import get_end_effector_contact_force_world


@dataclass
class MPPIEEConfig:
    horizon: int = 20
    num_samples: int = 256
    temperature: float = 5.0
    noise_std_f: float = 0.5
    noise_std_moment: float = 0.005
    position_weight: float = 1000.0
    velocity_weight: float = 100.0
    orientation_weight: float = 10000.0
    angular_velocity_weight: float = 50.0
    ee_force_weight: float = 300.0
    ee_terminal_weight: float = 300.0
    control_weight: float = 1.0
    terminal_weight: float = 10.0
    control_smoothing_alpha: float = 0.8
    geom_name_ee: str = 'end_effector'


class MPPIControllerEE:
    """
    MPPI with EE-force-augmented state. State layout:
      [pos(3), vel(3), quat(4), ang_vel(3), ee_force_world(3)] -> 16D
    Control layout:
      [Fx, Fy, Fz, Mx, My, Mz] -> 6D wrench
    """

    def __init__(self, config: MPPIEEConfig, mujoco_model: mujoco.MjModel):
        self.config = config
        self.mujoco_model = mujoco_model

        assert self.mujoco_model.nu == 6, "Model must have 6 actuators (Fx,Fy,Fz,Mx,My,Mz)"
        self._sim_dt = float(self.mujoco_model.opt.timestep)

        # Receding horizon memory
        self.previous_optimal_control: Optional[np.ndarray] = None  # [T,6]
        self.is_first_step: bool = True

        # Pre-compute actuator ranges
        ctrl_rng = np.array(self.mujoco_model.actuator_ctrlrange, dtype=np.float32)
        self._ctrl_min = ctrl_rng[:, 0]
        self._ctrl_max = ctrl_rng[:, 1]

        # Create one rollout data buffer we reuse (reset per rollout)
        self._rollout_data = mujoco.MjData(self.mujoco_model)

        print(f"⚙️ MPPI-EE initialized: T={config.horizon} S={config.num_samples} temp={config.temperature}")

    # ===================== Public API =====================
    def get_control(self, current_state_16d: np.ndarray, target_state_16d: np.ndarray, planning_dt: float) -> Tuple[np.ndarray, dict]:
        """
        Compute the optimal control sequence with MPPI given current and target 16D states.

        Returns (optimal_control[T,6], cost_info)
        """
        t0 = time.time()

        # Base control (receding horizon warm-start)
        if self.is_first_step or self.previous_optimal_control is None:
            total_mass = float(np.sum(self.mujoco_model.body_mass))
            hover_fz = total_mass * 9.81
            u0 = np.array([0.0, 0.0, hover_fz, 0.0, 0.0, 0.0], dtype=np.float32)
            base_control = np.tile(u0[None, :], (self.config.horizon, 1))
        else:
            base_control = self._shift_control_sequence(self.previous_optimal_control)

        # Sample control sequences
        controls = self._generate_perturbed_controls(base_control, self.config.horizon, self.config.num_samples)

        # Evaluate rollouts and costs
        finals, stage_costs = self._batch_rollouts(current_state_16d, controls, target_state_16d, planning_dt)

        # Terminal costs
        term_costs = np.array([self._compute_terminal_cost(f, target_state_16d) for f in finals], dtype=np.float32)
        total_costs = stage_costs + term_costs

        # Weights (softmax over negative cost)
        weights = self._compute_weights(total_costs)

        # Weighted average update
        optimal_control = np.tensordot(weights, controls, axes=(0, 0))  # [T,6]

        # Smooth with previous optimal
        if self.previous_optimal_control is not None:
            alpha = self.config.control_smoothing_alpha
            optimal_control = alpha * self.previous_optimal_control + (1.0 - alpha) * optimal_control

        self.previous_optimal_control = optimal_control.copy()
        self.is_first_step = False

        elapsed = (time.time() - t0) * 1000.0
        print(f"🚀 MPPI-EE completed in {elapsed:.2f}ms")

        cost_info = {
            'ess': float(1.0 / np.maximum(1e-9, np.sum(weights * weights))),
            'total_cost_mean': float(np.mean(total_costs)),
            'stage_cost_mean': float(np.mean(stage_costs)),
            'terminal_cost_mean': float(np.mean(term_costs)),
        }

        return optimal_control, cost_info

    # ===================== MPPI internals =====================
    def _generate_perturbed_controls(self, base_control: np.ndarray, horizon: int, num_samples: int) -> np.ndarray:
        """Gaussian noise with temporal smoothing on forces and moments."""
        eps_f = np.random.randn(num_samples, horizon, 3).astype(np.float32) * self.config.noise_std_f
        eps_m = np.random.randn(num_samples, horizon, 3).astype(np.float32) * self.config.noise_std_moment
        noise = np.concatenate([eps_f, eps_m], axis=-1)

        # Temporal smoothing (EMA)
        alpha = 0.7
        noise_smoothed = np.zeros_like(noise)
        for s in range(num_samples):
            ema = np.zeros(6, dtype=np.float32)
            for t in range(horizon):
                ema = alpha * ema + np.sqrt(1 - alpha**2) * noise[s, t]
                noise_smoothed[s, t] = ema

        return base_control[None, :, :] + noise_smoothed

    def _batch_rollouts(self, initial_state_16d: np.ndarray, control_sequences: np.ndarray, target_state_16d: np.ndarray, planning_dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Runs classic MuJoCo rollouts per sample to compute final states and cumulative stage costs.
        """
        S = control_sequences.shape[0]
        finals = np.zeros((S, 16), dtype=np.float32)
        costs = np.zeros((S,), dtype=np.float32)

        for s in range(S):
            fstate, scost = self._single_rollout(initial_state_16d, control_sequences[s], planning_dt, target_state_16d)
            finals[s] = fstate
            costs[s] = scost

        return finals, costs

    def _single_rollout(self, initial_state_16d: np.ndarray, control_sequence_T6: np.ndarray, planning_dt: float, target_state_16d: np.ndarray) -> Tuple[np.ndarray, float]:
        data = self._rollout_data
        mujoco.mj_resetData(self.mujoco_model, data)

        # Map 16D to MuJoCo state: [pos3, vel3, quat4, ang3] + [ee_force3]
        data.qpos[:3] = initial_state_16d[:3]
        data.qpos[3:7] = initial_state_16d[6:10]
        data.qvel[:3] = initial_state_16d[10:13]  # angular
        data.qvel[3:6] = initial_state_16d[3:6]   # linear
        mujoco.mj_forward(self.mujoco_model, data)

        mujoco_dt = self._sim_dt
        steps_per_plan = max(1, int(planning_dt / mujoco_dt))

        total_stage_cost = 0.0
        current_state_16d = initial_state_16d.copy()

        for t in range(control_sequence_T6.shape[0]):
            u = control_sequence_T6[t]
            data.ctrl[:6] = np.clip(u, self._ctrl_min, self._ctrl_max)
            for _ in range(steps_per_plan):
                mujoco.mj_step(self.mujoco_model, data)

            # Build state and compute EE force in world
            pos3 = np.array(data.qpos[:3])
            lin3 = np.array(data.qvel[3:6])
            quat4 = np.array(data.qpos[3:7])
            ang3 = np.array(data.qvel[:3])
            ee_f = get_end_effector_contact_force_world(data, self.mujoco_model, geom_name=self.config.geom_name_ee)
            current_state_16d = np.concatenate([pos3, lin3, quat4, ang3, ee_f]).astype(np.float32)

            total_stage_cost += self._compute_stage_cost(current_state_16d, u, target_state_16d)

        return current_state_16d, float(total_stage_cost)

    # ===================== Costs =====================
    def _quat_angle(self, q: np.ndarray, qt: np.ndarray) -> float:
        q = q / (np.linalg.norm(q) + 1e-9)
        qt = qt / (np.linalg.norm(qt) + 1e-9)
        dot = np.clip(np.dot(q, qt), -1.0, 1.0)
        return float(2.0 * np.arccos(np.abs(dot)))

    def _compute_stage_cost(self, state16: np.ndarray, control6: np.ndarray, target16: np.ndarray) -> float:
        pos_err = state16[:3] - target16[:3]
        vel = state16[3:6]
        ang = self._quat_angle(state16[6:10], target16[6:10])
        omg = state16[10:13]
        ee_err = state16[13:16] - target16[13:16]

        return (
            self.config.position_weight * float(np.dot(pos_err, pos_err)) +
            self.config.orientation_weight * (ang * ang) +
            self.config.velocity_weight * float(np.dot(vel, vel)) +
            self.config.angular_velocity_weight * float(np.dot(omg, omg)) +
            self.config.ee_force_weight * float(np.dot(ee_err, ee_err)) +
            self.config.control_weight * float(np.dot(control6, control6))
        )

    def _compute_terminal_cost(self, final_state16: np.ndarray, target16: np.ndarray) -> float:
        pos_err = final_state16[:3] - target16[:3]
        vel_err = final_state16[3:6] - target16[3:6]
        ang_err = self._quat_angle(final_state16[6:10], target16[6:10])
        omg_err = final_state16[10:13] - target16[10:13]
        ee_err = final_state16[13:16] - target16[13:16]

        return self.config.terminal_weight * (
            self.config.position_weight * float(np.dot(pos_err, pos_err)) +
            self.config.orientation_weight * (ang_err * ang_err) +
            self.config.velocity_weight * float(np.dot(vel_err, vel_err)) +
            self.config.angular_velocity_weight * float(np.dot(omg_err, omg_err))
        ) + self.config.ee_terminal_weight * float(np.dot(ee_err, ee_err))

    # ===================== Utilities =====================
    def _compute_weights(self, costs: np.ndarray) -> np.ndarray:
        c = costs - np.min(costs)
        spread = np.clip(np.std(c), 1e-3, 1e3)
        temp = max(self.config.temperature, 1e-6)
        logits = -c / (temp * spread)
        logits -= np.max(logits)
        w = np.exp(logits)
        w = w / np.maximum(1e-9, np.sum(w))
        return w.astype(np.float32)

    def _shift_control_sequence(self, control_sequence: np.ndarray) -> np.ndarray:
        shifted = control_sequence[1:].copy()
        # Create hover consistent with current orientation target (assume world-aligned)
        total_mass = float(np.sum(self.mujoco_model.body_mass))
        hover_fz = total_mass * 9.81
        u_hover = np.array([0.0, 0.0, hover_fz, 0.0, 0.0, 0.0], dtype=np.float32)
        shifted = np.vstack([shifted, u_hover[None, :]])
        return shifted


