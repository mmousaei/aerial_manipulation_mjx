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


class PIDController:
    def __init__(self, Kp, Ki, Kd, dt):
        self.Kp = np.array(Kp, dtype=float)  # Ensure Kp, Ki, Kd are float arrays
        self.Ki = np.array(Ki, dtype=float)
        self.Kd = np.array(Kd, dtype=float)
        self.dt = float(dt)  
        self.previous_error = np.zeros_like(Kp)
        self.integral = np.zeros_like(Kp)

    def update(self, current_state, target_state):
        error = target_state - current_state
        self.integral += error * self.dt
        derivative = (error - self.previous_error) / self.dt
        self.previous_error = error
        return self.Kp * error + self.Ki * self.integral + self.Kd * derivative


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
        self.att_target = np.array([0.0, -0.0, 0.0])
        self.rate_target = np.array([0, 0, 0])
        self.pid_targets = []
        self.mppi_action = np.zeros(6)
        self.mppi_state = np.zeros(12)
        self.mppi_state[2] = 1
        self.att_controller_pid = PIDController(np.array([10.0, 10.0, 10.0]),
                                                np.array([0.1, 0.1, 0.1]), 
                                                np.array([2.5, 2.5, 2.5]), 0.0025)

        self.rate_controller_pid = PIDController(np.array([10.0, 10.0, 10.0]),
                                                 np.array([0.1, 0.1, 0.1]), 
                                                 np.array([2.5, 2.5, 2.5]), 0.0025)
                                                    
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
        # self.mppi_state = current_state
        self.mppi_params = {
            'dt': self.cfg.dt,
            'x0': current_state,
            'xgoal': np.array([1, -1, 2, 0, 0, 0, 0.0, -0.0, 0, 0, 0, 0]),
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

    def pid_loop(self):
        rate_pid = 0.0025 # 50Hz
        while not self.terminate:
            start_time = time.time()
            with self.shared_target:
                att_target = self.att_target.copy()
                # rate_target = self.rate_target.copy()
            with self.shared_state:
                self.current_state, self.gravity_compensation_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)

            att_state = np.array([self.current_state[6], self.current_state[7], self.current_state[8]])
            rate_state = np.array([self.current_state[9], self.current_state[10], self.current_state[11]])
            
            rate_target = self.att_controller_pid.update(att_state, att_target)
            control_inputs_pid = self.rate_controller_pid.update(rate_state, rate_target)

            with self.shared_target:
                control_inputs = self.mppi_action
            
            control_inputs[3:] += control_inputs_pid

            self.data.ctrl[:] = control_inputs
            self.states.append(self.current_state)
            self.actions.append(self.data.ctrl.copy())
            time_to_sleep = rate_pid - (time.time() - start_time)
            mujoco.mj_step(self.model, self.data)
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)
            

    def mppi_loop(self):
        rate_mppi = 0.02 # 50Hz
        while not self.terminate:
            start_time = time.time()
            # self.current_state, self.gravity_compensation_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
            with self.shared_state:
                current_state_mppi = self.current_state.copy()
                gravity_vector_mppi  = self.gravity_compensation_body.copy()
            optimal_control_seq = self.mppi_controller.solve()
            mppi_control_input = optimal_control_seq[0, :]
            mppi_control_input[:3] += gravity_vector_mppi
            
            # self.data.ctrl[:] = mppi_control_input
            
            self.mppi_state =  self.mppi_state + (self.hex_controller.hex_dynamics(self.mppi_state, mppi_control_input)) * rate_mppi
            # next_state_mppi =  current_state_mppi + (self.hex_controller.hex_dynamics(current_state_mppi, mppi_control_input)) * rate_mppi
            att_target_mppi = np.array([self.mppi_state[6], self.mppi_state[7], self.mppi_state[8]])
            # att_target_mppi = np.array([next_state_mppi[6], next_state_mppi[7], next_state_mppi[8]])
            with self.shared_target:
                self.mppi_action = mppi_control_input
                self.att_target[:] = att_target_mppi
                self.pid_targets.append(att_target_mppi)
            self.mppi_controller.shift_and_update(self.mppi_state, optimal_control_seq, num_shifts=1)
            # self.mppi_controller.shift_and_update(next_state_mppi, optimal_control_seq, num_shifts=1)
            time_to_sleep = rate_mppi - (time.time() - start_time)
            # mujoco.mj_step(self.model, self.data)
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)                

    def simulate(self):
        mppi_thread = threading.Thread(target=self.mppi_loop)
        pid_thread = threading.Thread(target=self.pid_loop)
        mppi_thread.start()
        pid_thread.start()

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
            pid_thread.join()
            glfw.terminate()

            

            # Plotting
            plt.figure(figsize=(10, 6))
            # Time vector for plotting
            timesteps = np.arange(len(self.states))
            self.states = np.array(self.states)
            self.pid_targets = np.array(self.pid_targets)

            plt.subplot(2, 2, 1)
            plt.plot(timesteps, self.states[:, 0], label='X Position')
            plt.plot(timesteps, self.states[:, 1], label='Y Position')
            plt.plot(timesteps, self.states[:, 2], label='Z Position')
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

            target_timestamps = np.arange(len(self.pid_targets))
            plt.subplot(2, 2, 3)
            plt.plot(target_timestamps, self.pid_targets[:, 0], label='X Position')
            plt.plot(target_timestamps, self.pid_targets[:, 1], label='Y Position')
            plt.plot(target_timestamps, self.pid_targets[:, 2], label='Z Position')
            plt.title('Target Position Over Time')
            plt.xlabel('Timestep')
            plt.ylabel('Position (m)')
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
