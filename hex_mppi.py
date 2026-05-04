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
from controllers.mppi_numba_retune import MPPI_Numba, Config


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
        
        # Extract the inertia matrix for the hexarotor body
        self.inertia_flat = self.model.body_inertia[self.hexarotor_body_id].copy()
        # self.inertia_flat = np.array([0.115125971,  0.116524229,  0.230387752])
        print("inertia: ", self.inertia_flat)
        # weights = np.array([150, 150, 300, 15, 1500, 1500, 3000, 100, 1, 5, 5, 1, 100])
        x = 100
        y = 100
        z = 100
        v = 1
        r = 10000
        p = 10000
        y = 10000
        w = 1
        f1 = 1
        f2 = 2
        m2 = 2
        m1 = 1
        t = 50
        self.mppi_params = {
            'dt': self.cfg.dt,
            'x0': current_state,
            'xgoal': np.array([1, -1, 2, 0, 0, 0, -0.1, 0.1, -0.3, 0, 0, 0]),
            'goal_tolerance': 0.001,
            'dist_weight': 2000,
            'lambda_weight': 10.0,
            'num_opt': 5,
            'u_std': np.array([1.0, 1.0, 1.0, 0.01, 0.01, 0.01])*0.05,
            'vrange': np.array([-10.0, 10.0]),
            'wrange': np.array([-0.1, 0.1]),
            'weights' : np.array([4550, 4550, 5300, 150, 750000, 35000, 85000, 500, 1, 5, 5, 1, 500]), # w_pose_x, w_pose_y, w_pose_z, w_vel, w_att_roll, w_att_pitch, w_att_yaw, w_omega, w_cont, w_cont_m, w_cont_f, w_cont_M, w_terminal
            # 'weights' : np.array([x, y, z, v, r, p, y, w, f1, f2, m2, m1, t]), # w_pose_x, w_pose_y, w_pose_z, w_vel, w_att_roll, w_att_pitch, w_att_yaw, w_omega, w_cont, w_cont_m, w_cont_f, w_cont_M, w_terminal
            'inertia_mass' : np.array([self.inertia_flat[0], self.inertia_flat[1], self.inertia_flat[2], self.hex_mass]) # I_xx, I_yy, I_zz, mass
        }
        self.mppi_controller.set_params(self.mppi_params)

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

        # mujoco.set_mjcb_control(self.controller)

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
            start_time = time.time()
            while (self.data.time - simstart < 1.0/self.frame_rate * self.rtf):
                print("timestep = ", self.cnt)
                self.cnt+=1
                current_state, gravity_vector_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
                optimal_control_seq = self.mppi_controller.solve()
                control_inputs = optimal_control_seq[0, :]  # Use the first set of control inputs from the optimized sequence
                control_inputs[:3] += gravity_vector_body  # Add rotated gravity vector to the first three control inputs
                # control_inputs[2] += gravity_vector_body[2]  # Add rotated gravity vector to the first three control inputs
                self.data.ctrl[:] = control_inputs
                self.states.append(current_state)
                self.actions.append(self.data.ctrl.copy())
                dt = time.time()-timestep_start
                ctrl_dyn = self.data.ctrl.copy()

                time_taken = time.time() - timestep_start  # Time taken for processing
                time_to_sleep = self.model.opt.timestep - time_taken  # Calculate remaining time to sleep
                if time_to_sleep > 0:
                    time.sleep(time_to_sleep)  # Pause to match the desired timestep duration
                current_state, _ = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
                self.mppi_controller.shift_and_update(current_state, optimal_control_seq, num_shifts=1)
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

        # Plotting
        duration = time.time() - start_time
        plt.figure(figsize=(10, 6))
        # Time vector for plotting
        dt = 0.0025
        timesteps = np.arange(0, len(self.states)*dt, dt) * duration / (len(self.states)*dt)
        # timesteps = np.arange(len(self.states))
        self.states = np.array(self.states)

        plt.subplot(2, 2, 1)
        plt.plot(timesteps, self.states[:, 0], label='X')
        plt.plot(timesteps, self.states[:, 1], label='Y')
        plt.plot(timesteps, self.states[:, 2], label='Z')
        plt.title('Position Over Time')
        plt.xlabel('Timestep')
        plt.ylabel('Position')
        plt.legend()

        plt.subplot(2, 2, 2)
        plt.plot(timesteps, self.states[:, 6], label='Roll')
        plt.plot(timesteps, self.states[:, 7], label='Pitch')
        plt.plot(timesteps, self.states[:, 8], label='Yaw')
        plt.title('Orientation Over Time')
        plt.xlabel('Timestep')
        plt.ylabel('Angle (rad)')
        plt.legend()

        plt.subplot(2, 2, 3)
        plt.plot(timesteps, self.states[:, 3], label='X Velocity')
        plt.plot(timesteps, self.states[:, 4], label='Y Velocity')
        plt.plot(timesteps, self.states[:, 5], label='Z Velocity')

        plt.title('Velocity Over Time')
        plt.xlabel('Timestep')
        plt.ylabel('Position')
        plt.legend()

        plt.subplot(2, 2, 4)
        plt.plot(timesteps, self.states[:, 9], label='w Roll')
        plt.plot(timesteps, self.states[:, 10], label='w Pitch')
        plt.plot(timesteps, self.states[:, 11], label='w Yaw')

        plt.title('Angular Velocity Over Time')
        plt.xlabel('Timestep')
        plt.ylabel('Angle (rad)')
        plt.legend()
        

        plt.tight_layout()
        plt.show()
def main():
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor_mppi.xml"))
    sim = ControlHexarotor(xml_path)
    sim.reset()
    sim.simulate()

if __name__ == "__main__":
    main()
