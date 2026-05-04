import os
import numpy as np
import mujoco
import glfw
import torch
import joblib
import matplotlib.pyplot as plt
import time
import threading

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
        self.frame_rate = 250
        self.cnt = 0
        self.shared_state = threading.Lock()
        self.current_state = np.zeros(12)
        self.gravity_compensation_body = np.zeros(3)
        self.terminate = False
        self.shared_target = threading.Lock()
        self.lqr_target = np.zeros(12)
        self.mppi_state = np.zeros(12)
        self.mppi_state[2] = 1
        self.lqr_targets = []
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
            'xgoal': np.array([1, -1, 2, 0, 0, 0, 0.0, -0.0, 0, 0, 0, 0]),
            'goal_tolerance': 0.001,
            'dist_weight': 5000,
            'lambda_weight': 20.0,
            'num_opt': 5,
            'u_std': np.array([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) * 0.1,
            'vrange': np.array([-10.0, 10.0]),
            'wrange': np.array([-0.1, 0.1]),
        }
        self.mppi_controller.set_params(self.mppi_params)
        # Extract the inertia matrix for the hexarotor body
        self.inertia_flat = np.array([0.115125971,  0.116524229,  0.230387752])
        self.hex_controller.m = self.hex_mass
        self.inertia_matrix = np.zeros((3, 3))
        np.fill_diagonal(self.inertia_matrix, self.inertia_flat)
        self.hex_controller.J = self.inertia_matrix
        self.mppi_controller.solve()

    def reset(self):
        # Reset simulation to initial state
        self.data.qpos[0] = 0

        # Set camera configuration
        self.cam.azimuth = 90.0
        self.cam.distance = 5.0
        self.cam.elevation = -5
        self.cam.lookat = np.array([0.012768, -0.000000, 1.254336])

    def lqr_loop(self):
        rate_lqr = 0.0025 # 50Hz
        while not self.terminate:
            start_time = time.time()
            with self.shared_target:
                self.hex_controller.desired_x = self.lqr_target.copy()
            with self.shared_state:
                self.current_state, self.gravity_compensation_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
            control_inputs_lqr = self.hex_controller.lqr_control(self.current_state.copy())
            control_inputs_lqr[:3] += self.gravity_compensation_body
            self.data.ctrl[:] = control_inputs_lqr
            self.states.append(self.current_state)
            self.actions.append(self.data.ctrl.copy())
            self.lqr_actions.append(control_inputs_lqr)
            self.lqr_targets.append(self.hex_controller.desired_x)
            time_to_sleep = rate_lqr - (time.time() - start_time)
            mujoco.mj_step(self.model, self.data)
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)
            

    def mppi_loop(self):
        rate_mppi = 0.02 # 50Hz
        while not self.terminate:
            start_time = time.time()
            with self.shared_state:
                current_state_mppi = self.current_state.copy()
                gravity_vector_mppi  = self.gravity_compensation_body.copy()
            optimal_control_seq = self.mppi_controller.solve()
            mppi_control_input = optimal_control_seq[0, :]
            mppi_control_input[:3] += gravity_vector_mppi
            self.mppi_state =  self.mppi_state + (self.hex_controller.hex_dynamics(self.mppi_state, mppi_control_input)) * rate_mppi
            with self.shared_target:
                self.lqr_target[:] = self.mppi_state
            self.mppi_controller.shift_and_update(self.mppi_state, optimal_control_seq, num_shifts=1)
            time_to_sleep = rate_mppi - (time.time() - start_time)
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)                

    def simulate(self):
        mppi_thread = threading.Thread(target=self.mppi_loop)
        lqr_thread = threading.Thread(target=self.lqr_loop)
        mppi_thread.start()
        lqr_thread.start()

        try:
            while not glfw.window_should_close(self.window):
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
        finally:
            self.terminate = True
            mppi_thread.join()
            lqr_thread.join()
            glfw.terminate()

            # Plotting
            plt.figure(figsize=(10, 6))
            # Time vector for plotting
            timesteps = np.arange(len(self.states))
            self.states = np.array(self.states)

            plt.subplot(2, 1, 1)
            plt.plot(timesteps, self.states[:, 0], label='X Position')
            plt.plot(timesteps, self.states[:, 1], label='Y Position')
            plt.plot(timesteps, self.states[:, 2], label='Z Position')
            plt.title('Position Over Time')
            plt.xlabel('Timestep')
            plt.ylabel('Position')
            plt.legend()

            plt.subplot(2, 1, 2)
            plt.plot(timesteps, self.states[:, 6], label='Roll')
            plt.plot(timesteps, self.states[:, 7], label='Pitch')
            plt.plot(timesteps, self.states[:, 8], label='Yaw')
            plt.title('Orientation Over Time')
            plt.xlabel('Timestep')
            plt.ylabel('Angle (rad)')
            plt.legend()

            plt.tight_layout()
            plt.show()
                
def main():
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor_wall.xml"))
    sim = ControlHexarotor(xml_path)
    sim.reset()
    sim.simulate()

if __name__ == "__main__":
    main()
