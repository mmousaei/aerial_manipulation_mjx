# Old mppi feedforward version

import os
import numpy as np
import mujoco
import glfw
import torch
import joblib
import matplotlib.pyplot as plt
import time

from tools.mujoco_base import MuJoCoBase  # Assuming this provides basic functionality similar to your environment
from tools import misc
from controllers.hex_controller import HexarotorController
from tools.plot_utils import PlotUtils
from training.learn_friction_horizon import DynamicsModelRNN
from controllers.mppi_numba import MPPI_Numba, Config
from controllers.mppi_numba import dynamics_update_sim

class ControlHexarotor(MuJoCoBase):
    def __init__(self, xml_path):
        super().__init__(xml_path)  # Load simulation environment and initialize parameters
        self.hex_controller = HexarotorController()
        self.hexarotor_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hexarotor")
        self.initialize_hexarotor_parameters()
        self.frame_rate = 60
        self.cnt = 0
        
        self.loaded_model = DynamicsModelRNN(12+3+6*50, 128, 3*50)
        model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./training/models", "1_contact_force_model_horizon_full_state.pth"))
        scaler_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./training/models/scalars", "1_scaler_contact_force_horizon_full_state.save"))
        self.loaded_model.load_state_dict(torch.load(model_path))
        self.loaded_scaler = joblib.load(scaler_path)

        # PID controllers
        self.attitude_controller = PIDController(kp=np.array([1.0, 1.0, 1.0]), ki=np.array([0.1, 0.1, 0.1]), kd=np.array([0.05, 0.05, 0.05]))
        self.rate_controller = PIDController(kp=np.array([1.0, 1.0, 1.0]), ki=np.array([0.1, 0.1, 0.1]), kd=np.array([0.05, 0.05, 0.05]))

    def initialize_hexarotor_parameters(self):
        # Set hexarotor parameters like mass, inertia matrix, etc.
        self.hex_mass = self.model.body_mass[self.hexarotor_body_id]
        total_mass = sum(self.model.body_mass)
        print("mass = ", total_mass)
        
        self.gravity_compensation = self.hex_mass * 9.81
        self.states, self.actions, self.contact_forces, self.contact_torques, self.predicted_states, self.predicted_dynamics_agg, self.predicted_contact_forces, self.next_states, self.next_forces = [], [], [], [], [], [], [], [], []
        self.lqr_actions, self.mppi_dynamics_updates = [], []
        self.cfg = Config(
            T=1.0,  # Horizon length in seconds
            dt=0.02,  # Time step
            num_control_rollouts=2048,  # Number of control sequences to sample
            num_controls=6,  # Dimensionality of control inputs
            num_states=12,  # Dimensionality of system states
            num_vis_state_rollouts=20,  # For visualization purposes
            seed=1
        )
        self.mppi_controller = MPPI_Numba(self.cfg)
        # MPPI Parameters
        current_state, _ = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
        self.mppi_params = {
            'dt': self.cfg.dt,
            'x0': current_state,
            'xgoal': np.array([1, -1, 2, 0, 0, 0, 0.03, -0.05, 0, 0, 0, 0]),
            'goal_tolerance': 0.001,
            'dist_weight': 2000,
            'lambda_weight': 20.0,
            'num_opt': 5,
            'u_std': np.array([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) * 0.1,
            'vrange': np.array([-10.0, 10.0]),
            'wrange': np.array([-0.1, 0.1]),
        }
        self.mppi_controller.set_params(self.mppi_params)
        # Extract the inertia matrix for the hexarotor body
        # self.inertia_flat = self.model.body_inertia[self.hexarotor_body_id].copy()
        self.inertia_flat = np.array([0.115125971,  0.116524229,  0.230387752])
        print("inertia: ", self.inertia_flat)
        self.hex_controller.m = self.hex_mass
        self.inertia_matrix = np.zeros((3, 3))
        np.fill_diagonal(self.inertia_matrix, self.inertia_flat)
        self.hex_controller.J = self.inertia_matrix

    def reset(self):
        # Reset simulation to initial state
        # Set initial angle of pendulum
        self.data.qpos[0] = 0

        # Set camera configuration
        self.cam.azimuth = 90.0
        self.cam.distance = 5.0
        self.cam.elevation = -5
        self.cam.lookat = np.array([0.012768, -0.000000, 1.254336])

    def controller(self, current_state, control_inputs):
        # Implement control logic here, similar to the PD controller in the pendulum example
        # This method should compute and return the control inputs for the hexarotor
        pass

    def test_dynamics(self, x, u, dt):
        x_new = x.copy()
        p, v, Psi, omega = np.split(x, 4)
        f_T, m_T = u[:3], u[3:]
        phi, theta, psi = Psi
        R = np.array([
            [np.cos(theta)*np.cos(psi), np.sin(phi)*np.sin(theta)*np.cos(psi) - np.cos(phi)*np.sin(psi), np.cos(phi)*np.sin(theta)*np.cos(psi) + np.sin(phi)*np.sin(psi)],
            [np.cos(theta)*np.sin(psi), np.sin(phi)*np.sin(theta)*np.sin(psi) + np.cos(phi)*np.cos(psi), np.cos(phi)*np.sin(theta)*np.sin(psi) - np.sin(phi)*np.cos(psi)],
            [-np.sin(theta),            np.sin(phi)*np.cos(theta),                                       np.cos(phi)*np.cos(theta)]
        ])
        gravity_world = np.array([0, 0, 9.81])
        gravity_body = np.dot(R.T, gravity_world)  # Rotate gravity to body frame
        x_new[:3] = p + dt * v
        x_new[3:6] = v + dt * ((1/self.hex_mass) * f_T - gravity_body)
        psi_dot = np.dot(R, omega)
        x_new[6:9] = psi + dt * psi_dot
        omega_dot = np.dot(np.linalg.inv(self.inertia_matrix), m_T) # - np.cross(omega, np.dot(self.inertia_matrix, omega)))
        x_new[9:] = omega = dt * omega_dot

        return x_new

    def simulate(self):
        while not glfw.window_should_close(self.window):
            simstart = self.data.time
            timestep_start = time.time()
            current_state, gravity_vector_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
            if self.mppi_dynamics_updates == []:
                current_state_mppi = np.zeros(12)
                current_state_mppi[2] = 1
                self.mppi_dynamics_updates.append(current_state_mppi)
            while (self.data.time - simstart < 1.0/self.frame_rate * self.rtf):
                
                self.cnt+=1
                current_state, gravity_vector_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
                optimal_control_seq = self.mppi_controller.solve()
                control_inputs = optimal_control_seq[0, :]  # Use the first set of control inputs from the optimized sequence
                control_inputs[:3] += gravity_vector_body  # Add rotated gravity vector to the first three control inputs
                mppi_states = current_state + (self.hex_controller.hex_dynamics(current_state, control_inputs) * 0.02)
                # Extract attitude setpoint from MPPI states
                attitude_setpoint = mppi_states[6:9]
                
                # Attitude control
                rate_setpoint = self.attitude_controller.update(current_state[6:9], attitude_setpoint)
                
                # Rate control
                moment_setpoint = self.rate_controller.update(current_state[9:], rate_setpoint)
                
                # Add feedforward moments from MPPI
                total_moment = moment_setpoint + control_inputs[3:]
                control_inputs[3:] = total_moment
                
                self.data.ctrl[:] = control_inputs
                
                self.states.append(current_state)
                self.actions.append(self.data.ctrl.copy())
                self.lqr_actions.append(control_inputs)
                
                dt = time.time()-timestep_start
                ctrl_dyn = self.data.ctrl.copy()
                if self.cnt < 50:
                    current_state_mppi = current_state
                mppi_dynamics_update3 = self.test_dynamics(current_state_mppi, ctrl_dyn, dt)
                current_state_mppi = mppi_dynamics_update3.copy()
                self.mppi_dynamics_updates.append(current_state_mppi.copy())
                misc.update_contact_info(self.model, self.data, self.contact_forces, self.contact_torques)
                next_state, _ = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
                self.next_states.append(next_state)

                self.mppi_controller.shift_and_update(next_state, optimal_control_seq, num_shifts=1)
                print("time = ",self.cnt)
                # if self.cnt > 300:
                #     goal  = np.array([12.8, -1, 2, 0, 0, 0, 0.03, -0.05, 0, 0, 0, 0])
                #     self.mppi_controller.change_goal(goal)
                # if self.cnt > 500:
                #     goal  = np.array([12.8, 0, 2, 0, 0, 0, 0.03, -0.05, 0, 0, 0, 0])
                #     self.mppi_controller.change_goal(goal)
                
                time_taken = time.time() - timestep_start  # Time taken for processing
                time_to_sleep = self.model.opt.timestep - time_taken  # Calculate remaining time to sleep
                if time_to_sleep > 0:
                    time.sleep(time_to_sleep)  # Pause to match the desired timestep duration
                mujoco.mj_step(self.model, self.data)
                timestep_start = time.time()

            # get framebuffer viewport
            viewport_width, viewport_height = glfw.get_framebuffer_size(self.window)
            viewport = mujoco.MjrRect(0, 0, viewport_width, viewport_height)
            # Update scene and render
            mujoco.mjv_updateScene(self.model, self.data, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL.value, self.scene)
            mujoco.mjr_render(viewport, self.scene, self.context)
            # swap OpenGL buffers (blocking call due to v-sync)
            glfw.swap_buffers(self.window)
            # process pending GUI events, call GLFW callbacks
            glfw.poll_events()

        glfw.terminate()
        plot_utils = PlotUtils()
        DoF = self.model.nv
        full_inertia = np.zeros((DoF, DoF))
        mujoco.mj_fullM(self.model, full_inertia, self.data.qM)
        print("full inertia = ", full_inertia[3:, 3:])
        # plot_utils.plot_debug(np.array(self.states), np.array(self.actions), np.array(self.mppi_dynamics_updates))
        plot_utils.plot_results(np.array(self.states), np.array(self.actions), np.array(self.contact_forces), np.array(self.contact_torques), np.array(self.mppi_dynamics_updates), np.array(self.predicted_dynamics_agg), np.array(self.predicted_contact_forces), np.array(self.lqr_actions), False)
        misc.save_dataset(np.array(self.states), np.array(self.actions), np.array(self.next_states), np.array(self.contact_forces), np.array(self.next_forces), "Feb29_1")
        predict_contact_force_horizon = True
        if predict_contact_force_horizon:
            horizon = 50
            predicted_horizons = []
            states = np.array(self.states)
            actions = np.array(self.actions)
            contact_forces = np.array(self.contact_forces)
            timesteps = np.arange(states.shape[0])
            print("contact force size = ", contact_forces.shape)
            fig, axs = plt.subplots(3, 1, figsize=(15, 20))
            axs[0].plot(timesteps, contact_forces[:, 0], label='ground force X', linewidth=4)
            axs[1].plot(timesteps, contact_forces[:, 1], label='ground force Y', linewidth=4)
            axs[2].plot(timesteps, contact_forces[:, 2], label='ground force Z', linewidth=4)
            for i in range(len(states) - horizon - 1):
                hex_state = states[i]
                f_ee = contact_forces[i]
                print("f_ee = ", f_ee)
                controls = actions[i+1:i+1+horizon].flatten()
                model_input = np.concatenate([hex_state, f_ee, controls])
                self.loaded_model.eval()
                model_input_scaled = self.loaded_scaler.transform(model_input.reshape(1, -1))
                model_input_tensor = torch.tensor(model_input_scaled, dtype=torch.float32)
                with torch.no_grad():
                    predicted_horizon = self.loaded_model(model_input_tensor).numpy().reshape(horizon, 3)
                new_predicted_horizon = np.zeros((horizon+1, 3))
                new_predicted_horizon[0] = f_ee
                new_predicted_horizon[1:] = predicted_horizon
                less = 0
                axs[0].plot(timesteps[i:i+1+horizon-less], new_predicted_horizon[0:horizon+1-less, 0], label='predicted force X', alpha=0.3, linewidth=1)
                axs[1].plot(timesteps[i:i+1+horizon-less], new_predicted_horizon[0:horizon+1-less, 1], label='predicted force Y', alpha=0.3, linewidth=1) 
                axs[2].plot(timesteps[i:i+1+horizon-less], new_predicted_horizon[0:horizon+1-less, 2], label='predicted force Z', alpha=0.3, linewidth=1) 
            plt.tight_layout()
            plt.show()

class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = np.zeros_like(kp)
        self.prev_error = np.zeros_like(kp)
    
    def update(self, current, setpoint):
        error = setpoint - current
        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative

def main():
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor_wall.xml"))
    sim = ControlHexarotor(xml_path)
    sim.reset()
    sim.simulate()

if __name__ == "__main__":
    main()
