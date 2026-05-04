#!/usr/bin/env python3
"""
Fast MJX-based MPPI controller with EE force tracking.
Extends the original JAX-vmap rollout design and adds an EE-force stage cost
by reading contact wrench from mjx Data (cfrc_ext) during jitted rollouts.

Target/state format:
  - current_state: 13D [pos(3), vel(3), quat(4), ang_vel(3)]
  - target_state:  16D [pos(3), vel(3), quat(4), ang_vel(3), ee_force(3)]

Note: EE force is penalized at stage-cost time using mjx Data's cfrc_ext on the
EE body. This keeps the rollout fully on-device and avoids slow Python loops.
"""

import os
import numpy as np
import jax
import jax.numpy as jnp
import mujoco
import mujoco.mjx as mjx
from dataclasses import dataclass
from typing import Tuple


@dataclass
class MPPIEEJAXConfig:
    horizon: int = 20
    num_samples: int = 1024
    temperature: float = 10.0
    noise_std_f: float = 0.0
    noise_std_moment: float = 0.0
    position_weight: float = 1000.0
    velocity_weight: float = 10000.0
    orientation_weight: float = 10000.0
    angular_velocity_weight: float = 50.0
    ee_force_weight: float = 100.0
    control_weight: float = 10.0
    terminal_weight: float = 10.0
    noise_smoothing_alpha: float = 0.7
    control_smoothing_alpha: float = 0.8
    geom_name_ee: str = 'end_effector'
    # Contact approach shaping (encourage approaching wall when EE force target is commanded)
    approach_to_contact_weight: float = 200.0
    wall_front_x: float = 1.82  # front face x = wall center x - size_x (see XML)
    ee_offset_x: float = 0.12   # EE offset along body +X (meters)
    # Contact bonus to make contacting rollouts competitive
    contact_bonus: float = 300.0
    # Downscale attitude/velocity penalties near wall when EE force target is active
    near_wall_weight_scale: float = 0.3
    # Small push toward wall (world +X) when EE force target is active
    push_toward_wall_fx: float = 3.0
    # EE force smoothing (to reduce spikes from contact impulses)
    ee_force_smooth_alpha: float = 0.7
    ee_force_huber_delta: float = 5.0
    ee_force_clip: float = 200.0
    # Penalize control rate to reduce oscillations when in contact
    control_rate_weight: float = 0.05
    # Extra stabilizing weights that activate only when in contact
    contact_z_weight: float = 500.0
    contact_pitch_weight: float = 2000.0


def _quat_angle(q: jnp.ndarray, qt: jnp.ndarray) -> jnp.ndarray:
    q = q / (jnp.linalg.norm(q) + 1e-9)
    qt = qt / (jnp.linalg.norm(qt) + 1e-9)
    dot = jnp.clip(jnp.dot(q, qt), -1.0, 1.0)
    return 2.0 * jnp.arccos(jnp.abs(dot))


class MPPIControllerEEJAX:
    def __init__(self, config: MPPIEEJAXConfig, mujoco_model: mujoco.MjModel, mujoco_data: mujoco.MjData):
        self.config = config
        self.mujoco_model = mujoco_model
        self.mujoco_data = mujoco_data

        assert self.mujoco_model.nu == 6, "Model must expose a 6-D wrench actuator layout (Fx,Fy,Fz,Mx,My,Mz)."

        # Identify EE body id from geom name
        try:
            geom = mujoco.mj_name2id(self.mujoco_model, mujoco.mjtObj.mjOBJ_GEOM, self.config.geom_name_ee)
            self._ee_body_id = int(self.mujoco_model.geom_bodyid[geom])
        except Exception:
            # Fallback: assume geom accessor exists
            geom_id = self.mujoco_model.geom(self.config.geom_name_ee).id
            self._ee_body_id = int(self.mujoco_model.geom_bodyid[geom_id])

        # Deterministic RNG
        self.rng = jax.random.PRNGKey(0)

        # State for receding horizon
        self.previous_optimal_control = None
        self.is_first_step = True

        # Control bounds
        ctrl_rng = np.array(self.mujoco_model.actuator_ctrlrange, dtype=np.float32)
        self._ctrl_min = jnp.array(ctrl_rng[:, 0])
        self._ctrl_max = jnp.array(ctrl_rng[:, 1])

        # MJX model / data templates
        self.mjx_model = mjx.put_model(self.mujoco_model)
        self._mjx_base = mjx.make_data(self.mjx_model)

        # Chunk size for microbatching
        self._chunk_size = 512

        # JIT worth keeping as in the original controller
        self._compute_terminal_cost_jitted = jax.jit(self._compute_terminal_cost)
        self._compute_stage_cost_jitted = jax.jit(self._compute_stage_cost_basic)
        self._compute_weights_jitted = jax.jit(self._compute_weights)
        self._update_control_sequence_jitted = jax.jit(self._update_control_sequence)

        def rollout_chunk(initial_state_13d, control_sequences_chunk, target_state_16d, planning_dt):
            # Helpers to map vec<->mjx.Data
            def vec_to_mjx_state(vec13):
                v = vec13
                v = v.at[6:10].set(v[6:10] / (jnp.linalg.norm(v[6:10]) + 1e-9))
                qpos = jnp.concatenate([v[:3], v[6:10]])
                qvel = jnp.concatenate([v[10:13], v[3:6]])  # ang, lin
                if qpos.shape[0] < self.mjx_model.nq:
                    qpos = jnp.pad(qpos, (0, self.mjx_model.nq - qpos.shape[0]))
                if qvel.shape[0] < self.mjx_model.nv:
                    qvel = jnp.pad(qvel, (0, self.mjx_model.nv - qvel.shape[0]))
                return self._mjx_base.replace(qpos=qpos, qvel=qvel)

            def mjx_state_to_vec(st):
                pos3 = st.qpos[:3]
                quat4 = st.qpos[3:7]
                quat4 = quat4 / (jnp.linalg.norm(quat4) + 1e-9)
                ang3 = st.qvel[:3]
                lin3 = st.qvel[3:6]
                return jnp.concatenate([pos3, lin3, quat4, ang3])

            B = control_sequences_chunk.shape[0]
            st0 = vec_to_mjx_state(initial_state_13d)
            st0_batched = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), st0)

            def step_one(st, u):
                temp_model = self.mjx_model.replace(opt=self.mjx_model.opt.replace(timestep=planning_dt))
                return mjx.step(temp_model, st.replace(ctrl=u))

            ee_body_id = self._ee_body_id  # capture as constant

            def rollout_one(st_b, U_T6):
                def huber_loss(vec, delta):
                    abs_v = jnp.abs(vec)
                    quad = 0.5 * vec * vec
                    lin = delta * (abs_v - 0.5 * delta)
                    return jnp.where(abs_v <= delta, quad, lin).sum()

                def one_step(carry, u_t):
                    carry_st, contact_seen, ee_filt, prev_u = carry
                    next_st = step_one(carry_st, u_t)
                    st_vec = mjx_state_to_vec(next_st)
                    # Basic state tracking cost (pos/orient/vel/angvel + ctrl) with near-wall scaling
                    pos = st_vec[:3]
                    vel = st_vec[3:6]
                    quat = st_vec[6:10]
                    omega = st_vec[10:13]
                    pos_err = pos - target_state_16d[:3]
                    angle = _quat_angle(quat, target_state_16d[6:10])
                    # EE tip x for clearance estimate
                    qw, qx, qy, qz = quat
                    Rx = jnp.array([
                        1 - 2*(qy*qy + qz*qz),
                        2*(qx*qy + qw*qz),
                        2*(qx*qz - qw*qy)
                    ])
                    ee_x = pos[0] + Rx[0] * self.config.ee_offset_x
                    clearance = self.config.wall_front_x - ee_x
                    clearance_pos = jnp.maximum(clearance, 0.0)
                    ee_target_norm = jnp.linalg.norm(target_state_16d[13:16])
                    target_present = ee_target_norm > 1e-3
                    near_gate = jnp.where(jnp.logical_and(target_present, clearance_pos < 0.1), 1.0, 0.0)
                    near30 = clearance_pos < 0.3
                    vel_w = self.config.velocity_weight * (1.0 - (1.0 - self.config.near_wall_weight_scale) * near_gate)
                    ang_w = self.config.angular_velocity_weight * (1.0 - (1.0 - self.config.near_wall_weight_scale) * near_gate)
                    ori_w = self.config.orientation_weight * (1.0 - (1.0 - self.config.near_wall_weight_scale) * near_gate)
                    step_c_basic = (
                        self.config.position_weight * jnp.dot(pos_err, pos_err) +
                        ori_w * (angle * angle) +
                        vel_w * jnp.dot(vel, vel) +
                        ang_w * jnp.dot(omega, omega) +
                        self.config.control_weight * jnp.dot(u_t, u_t)
                    )
                    # Control rate penalty to damp oscillations
                    du = u_t - prev_u
                    step_c_basic = step_c_basic + self.config.control_rate_weight * jnp.dot(du, du)
                    # EE force cost using cfrc_ext (world frame 6D per body). Encourage contact if target present by adding a small attraction toward the wall direction when near but not in contact.
                    ee_wrench = next_st.cfrc_ext[ee_body_id]
                    ee_force_w = ee_wrench[:3]
                    # Clip raw contact force to reduce extreme spikes
                    ee_force_w = jnp.clip(ee_force_w, -self.config.ee_force_clip, self.config.ee_force_clip)
                    # Exponential moving average to smooth force over time
                    ee_filt_new = self.config.ee_force_smooth_alpha * ee_filt + (1.0 - self.config.ee_force_smooth_alpha) * ee_force_w
                    # cfrc_ext is external force on the body (from environment). Desired EE force target
                    # is conventionally the force applied BY the robot on the environment, which is opposite sign.
                    ee_err = (-ee_filt_new) - target_state_16d[13:16]
                    # Gate EE force cost: only apply if (a) non-trivial EE target present and (b) actual contact-like force present
                    ee_mag = jnp.linalg.norm(ee_filt_new)
                    contact_mask = ee_mag > 0.2
                    ee_gate = jnp.where(jnp.logical_and(target_present, contact_mask), 1.0, 0.0)
                    step_c_ee = ee_gate * self.config.ee_force_weight * huber_loss(ee_err, self.config.ee_force_huber_delta)
                    # Mild attraction: if target present and no contact yet, add small penalty to positive clearance to wall front face along x
                    # Encourage approach only if within 30cm of the wall and a non-zero EE target is commanded, and not yet in contact
                    approach_gate = jnp.where(jnp.logical_and(jnp.logical_and(target_present, jnp.logical_not(contact_mask)), near30), 1.0, 0.0)
                    step_c_approach = approach_gate * self.config.approach_to_contact_weight * (clearance_pos * clearance_pos)
                    # Contact bonus to make contacting trajectories competitive, only if within 30cm zone
                    bonus_gate = jnp.where(jnp.logical_and(ee_gate > 0.5, near30), 1.0, 0.0)
                    step_c_bonus = - bonus_gate * self.config.contact_bonus
                    # Extra stabilizing penalties (only when contact present): z and pitch error
                    # Build rotation matrices to extract pitch (ZYX convention: pitch = asin(-R[2,0]))
                    def quat_to_R(qw, qx, qy, qz):
                        return jnp.array([
                            [1 - 2*(qy*qy + qz*qz),     2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
                            [    2*(qx*qy + qw*qz), 1 - 2*(qx*qx + qz*qz),     2*(qy*qz - qw*qx)],
                            [    2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx), 1 - 2*(qx*qx + qy*qy)],
                        ])
                    R_cur = quat_to_R(qw, qx, qy, qz)
                    qw_t, qx_t, qy_t, qz_t = target_state_16d[6:10]
                    R_tgt = quat_to_R(qw_t, qx_t, qy_t, qz_t)
                    pitch_cur = jnp.arcsin(jnp.clip(-R_cur[2, 0], -1.0, 1.0))
                    pitch_tgt = jnp.arcsin(jnp.clip(-R_tgt[2, 0], -1.0, 1.0))
                    z_err = pos[2] - target_state_16d[2]
                    pitch_err = pitch_cur - pitch_tgt
                    step_c_contact = ee_gate * (
                        self.config.contact_z_weight * (z_err * z_err) +
                        self.config.contact_pitch_weight * (pitch_err * pitch_err)
                    )
                    # Total stage cost
                    step_c = step_c_basic + step_c_ee + step_c_approach + step_c_bonus + step_c_contact
                    # Track if any contact-like force seen this rollout
                    # Use a slightly higher threshold to avoid tiny numeric contact noise
                    contact_seen = jnp.logical_or(contact_seen, ee_mag > 0.2)
                    return (next_st, contact_seen, ee_filt_new, u_t), step_c
                (final_st, contact_seen_flag, _, _), step_costs_T = jax.lax.scan(one_step, (st_b, False, jnp.zeros(3), jnp.zeros(6)), U_T6)
                return final_st, jnp.sum(step_costs_T), contact_seen_flag

            final_states_b, stage_costs_b, contact_flags_b = jax.vmap(rollout_one, in_axes=(0, 0), out_axes=(0, 0, 0))(st0_batched, control_sequences_chunk)
            final_vecs_b = jax.vmap(mjx_state_to_vec)(final_states_b)
            return final_vecs_b, stage_costs_b, contact_flags_b

        self._rollout_chunk_jit = jax.jit(rollout_chunk, static_argnums=(3,))

        self._generate_perturbed_controls_jitted = jax.jit(self._generate_perturbed_controls_vectorized, static_argnums=(2, 3))

    def get_control(self, current_state_13d: jnp.ndarray, target_state_16d: jnp.ndarray, dt: float) -> Tuple[jnp.ndarray, dict]:
        planning_dt = dt

        # Normalize target quaternion
        tq = target_state_16d[6:10] / (jnp.linalg.norm(target_state_16d[6:10]) + 1e-9)
        target_state_16d = target_state_16d.at[6:10].set(tq)
        self._last_target_quat = tq

        self.rng, key = jax.random.split(self.rng)

        if self.is_first_step or self.previous_optimal_control is None:
            total_mass = float(np.sum(self.mujoco_model.body_mass))
            hover_fz = total_mass * 9.81
            u0 = jnp.array([0.0, 0.0, hover_fz, 0.0, 0.0, 0.0], dtype=jnp.float32)
            base_control = jnp.tile(u0[None, :], (self.config.horizon, 1))
        else:
            base_control = self._shift_control_sequence(self.previous_optimal_control)

        control_sequences = self._generate_perturbed_controls_jitted(base_control, key, self.config.horizon, self.config.num_samples)

        # Microbatch over samples
        S = control_sequences.shape[0]
        finals_list = []
        costs_list = []
        cs = self._chunk_size
        contact_list = []
        for i in range(0, S, cs):
            chunk = control_sequences[i:i+cs]
            pad = cs - chunk.shape[0]
            if pad > 0:
                chunk = jnp.concatenate([chunk, jnp.repeat(chunk[-1:], pad, axis=0)], axis=0)
            f, c, cf = self._rollout_chunk_jit(current_state_13d, chunk, target_state_16d, planning_dt)
            if pad > 0:
                f = f[:-pad]
                c = c[:-pad]
                cf = cf[:-pad]
            finals_list.append(f)
            costs_list.append(c)
            contact_list.append(cf)

        all_final_states = jnp.concatenate(finals_list, axis=0)
        all_stage_costs = jnp.concatenate(costs_list, axis=0)
        all_contact_flags = jnp.concatenate(contact_list, axis=0).astype(jnp.float32)

        # Terminal state tracking (pos/orient/vel/angvel only)
        terminal_costs = jax.vmap(lambda fs: self._compute_terminal_cost_jitted(fs, target_state_16d[:13]))(all_final_states)

        total_costs = all_stage_costs + terminal_costs
        weights = self._compute_weights_jitted(total_costs)
        optimal_control = self._update_control_sequence_jitted(base_control, control_sequences, weights)

        # Store smoothed control for receding horizon
        if self.previous_optimal_control is not None:
            alpha = self.config.control_smoothing_alpha
            optimal_control = alpha * self.previous_optimal_control + (1 - alpha) * optimal_control
        self.previous_optimal_control = optimal_control.copy()
        self.is_first_step = False

        contact_prob = jnp.sum(weights * all_contact_flags)
        cost_info = {
            'ess': 1.0 / jnp.sum(weights * weights),
            'total_cost': jnp.mean(total_costs),
            'terminal_cost': jnp.mean(terminal_costs),
            'stage_cost': jnp.mean(all_stage_costs),
            'contact_prob': contact_prob,
        }

        return optimal_control, cost_info

    # ============== Costs (basic state tracking) ==============
    def _compute_terminal_cost(self, final_state: jnp.ndarray, target_state_13d: jnp.ndarray) -> float:
        pos_err = final_state[:3] - target_state_13d[:3]
        vel_err = final_state[3:6] - target_state_13d[3:6]
        ang_err = _quat_angle(final_state[6:10], target_state_13d[6:10])
        omg_err = final_state[10:13] - target_state_13d[10:13]
        w = self.config.terminal_weight
        return w * (
            self.config.position_weight * jnp.dot(pos_err, pos_err) +
            self.config.orientation_weight * (ang_err * ang_err) +
            self.config.velocity_weight * jnp.dot(vel_err, vel_err) +
            self.config.angular_velocity_weight * jnp.dot(omg_err, omg_err)
        )

    def _compute_stage_cost_basic(self, state13: jnp.ndarray, control6: jnp.ndarray, target_state_13d: jnp.ndarray) -> float:
        pos = state13[:3]
        vel = state13[3:6]
        quat = state13[6:10]
        omega = state13[10:13]
        pos_err = pos - target_state_13d[:3]
        angle = _quat_angle(quat, target_state_13d[6:10])
        return (
            self.config.position_weight * jnp.dot(pos_err, pos_err) +
            self.config.orientation_weight * (angle * angle) +
            self.config.velocity_weight * jnp.dot(vel, vel) +
            self.config.angular_velocity_weight * jnp.dot(omega, omega) +
            self.config.control_weight * jnp.dot(control6, control6)
        )

    def _compute_weights(self, costs: jnp.ndarray) -> jnp.ndarray:
        c = costs - jnp.min(costs)
        spread = jnp.maximum(jnp.std(c), 1e-6)
        spread = jnp.clip(spread, 1e-3, 1e3)
        temp = jnp.maximum(self.config.temperature, 1e-6)
        weights = jax.nn.softmax(-c / (temp * spread))
        weights = jnp.maximum(weights, 1e-8)
        weights = weights / jnp.sum(weights)
        return weights

    # ============== Control sampling / smoothing ==============
    def _generate_perturbed_controls_vectorized(self, base_control: jnp.ndarray, key: jax.Array, horizon: int, num_samples: int) -> jnp.ndarray:
        kf, km = jax.random.split(key)
        eps_f = jax.random.normal(kf, (num_samples, horizon, 3)) * self.config.noise_std_f
        eps_m = jax.random.normal(km, (num_samples, horizon, 3)) * self.config.noise_std_moment
        noise = jnp.concatenate([eps_f, eps_m], axis=-1)

        def smooth_noise(eps_T6):
            def filt(carry, e_t):
                n_t = self.config.noise_smoothing_alpha * carry + jnp.sqrt(1 - self.config.noise_smoothing_alpha**2) * e_t
                return n_t, n_t
            _, seq = jax.lax.scan(filt, jnp.zeros(6), eps_T6)
            return seq

        noise = jax.vmap(smooth_noise)(noise)
        return base_control[None, :, :] + noise

    def _update_control_sequence(self, base_control: jnp.ndarray, control_sequences: jnp.ndarray, weights: jnp.ndarray) -> jnp.ndarray:
        weights_expanded = weights[:, jnp.newaxis, jnp.newaxis]
        optimal_control = jnp.sum(weights_expanded * control_sequences, axis=0)
        return optimal_control

    def _shift_control_sequence(self, control_sequence: jnp.ndarray) -> jnp.ndarray:
        shifted = control_sequence[1:]
        total_mass = float(np.sum(self.mujoco_model.body_mass))
        hover_fz = total_mass * 9.81
        u_hover = jnp.array([0., 0., hover_fz, 0., 0., 0.], dtype=jnp.float32)
        shifted = jnp.vstack([shifted, u_hover[None, :]])
        return shifted


