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
from controllers.mppi_numba_retune import MPPI_Numba, Config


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
        self.pid_target = np.array([1, -1, 2, 0.0, -0.0, 0.1])
        self.pid_targets = []
        self.mppi_state = np.zeros(12)
        self.mppi_state[2] = 1
        self.mppi_states = []
        self.mppi_cnt = 0
        PP = 10.0
        PI = 6.0
        PD = 0.2

        OP = 5.0
        OI = 1
        OD = 0

        PPP = 1.0
        PPI = 1.5
        PPD = 0
        POP = 1.0
        POI = 0
        POD = 0
        self.pid_position = PIDController(np.array([PPP, PPP, PPP, POP, POP, POP]), 
                                            np.array([PPI, PPI, PPI, POI, POI, POI]), 
                                            np.array([PPD, PPD, PPD, POD, POD, POD]), 0.02)
        self.pid_controller = PIDController(np.array([PP, PP, PP, OP, OP, OP]), 
                                            np.array([PI, PI, PI, OI, OI, OI]), 
                                            np.array([PD, PD, PD, OD, OD, OD]), 0.0025)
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
        
        
        # Extract the inertia matrix for the hexarotor body
        self.inertia_flat = np.array([0.115125971,  0.116524229,  0.230387752])
        self.hex_controller.m = self.hex_mass
        self.inertia_matrix = np.zeros((3, 3))
        np.fill_diagonal(self.inertia_matrix, self.inertia_flat)
        self.hex_controller.J = self.inertia_matrix
        self.mppi_params = {
            'dt': self.cfg.dt,
            'x0': current_state,
            'xgoal': np.array([1, -1, 2, 0, 0, 0, -0.0, 0.0, -0.0, 0, 0, 0]),
            'goal_tolerance': 0.001,
            'dist_weight': 20000,
            'lambda_weight': 10.0,
            'num_opt': 5,
            'u_std': np.array([1.0, 1.0, 1.0, 0.01, 0.01, 0.01])*0.05,
            'vrange': np.array([-10.0, 10.0]),
            'wrange': np.array([-0.1, 0.1]),
            'weights' : np.array([4550, 4550, 5300, 150, 75000, 75000, 155000, 500, 1, 5, 5, 1, 500]), # w_pose_x, w_pose_y, w_pose_z, w_vel, w_att_roll, w_att_pitch, w_att_yaw, w_omega, w_cont, w_cont_m, w_cont_f, w_cont_M, w_terminal
            'inertia_mass' : np.array([self.inertia_flat[0], self.inertia_flat[1], self.inertia_flat[2], self.hex_mass]) # I_xx, I_yy, I_zz, mass
        }
        self.mppi_controller.set_params(self.mppi_params)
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
            # with self.shared_target:
            target_state = self.pid_target.copy()
            # with self.shared_state:
            self.current_state, self.gravity_compensation_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
            pid_state = np.array([self.current_state[3], self.current_state[4], self.current_state[5], self.current_state[9], self.current_state[10], self.current_state[11]])
            control_inputs_pid = self.pid_controller.update(pid_state, target_state)
            control_inputs_pid[:3] += self.gravity_compensation_body
            self.data.ctrl[:] = control_inputs_pid
            self.states.append(self.current_state)
            self.actions.append(self.data.ctrl.copy())
            time_to_sleep = rate_pid - (time.time() - start_time)
            mujoco.mj_step(self.model, self.data)
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)


    def dynamics_update(self, current_state, control_inputs, rate):
        k1 = self.hex_controller.hex_dynamics(current_state, control_inputs) * rate
        k2 = self.hex_controller.hex_dynamics(current_state + k1 / 2, control_inputs) * rate
        k3 = self.hex_controller.hex_dynamics(current_state + k2 / 2, control_inputs) * rate
        k4 = self.hex_controller.hex_dynamics(current_state + k3, control_inputs) * rate
        next_state = current_state + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return next_state

    def mppi_loop(self):
        debug = False
        rate_mppi = 0.02  # 50Hz
        self.mppi_controller.dt = rate_mppi
        while not self.terminate:
            start_time = time.time()
            self.current_state, self.gravity_compensation_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
            print ("cnt = ", self.mppi_cnt)
            self.mppi_cnt += 1
            current_state_mppi = -self.current_state.copy()
            

            

            gravity_vector_mppi  = self.gravity_compensation_body.copy()
            
            optimal_control_seq = self.mppi_controller.solve()
            mppi_control_input = optimal_control_seq[0, :]

            self.mppi_states.append(self.mppi_state)
            # RK4 update
            controls = optimal_control_seq[0, :]
            controls_lqr = self.hex_controller.lqr_control(current_state_mppi.copy())
            controls[:3] += gravity_vector_mppi
            # controls[3:] = controls_lqr[3:]
            self.states.append(self.current_state)
            self.actions.append(self.data.ctrl.copy())
            # self.data.ctrl[:] = controls
            next_state_mppi = self.dynamics_update(current_state_mppi, controls, rate_mppi)
            # pid_target_mppi = np.array([next_state_mppi[3], next_state_mppi[4], next_state_mppi[5], next_state_mppi[9], next_state_mppi[10], next_state_mppi[11]])
            # pid_target_mppi = np.array([next_state_mppi[3], 0, 0, 0, 0, 0])
            # pid_target_mppi = np.array([0, next_state_mppi[4], 0, 0, 0, 0])
            # pid_target_mppi = np.array([0, 0, next_state_mppi[5], 0, 0, 0])
            pid_target_mppi = np.array([next_state_mppi[3], next_state_mppi[4], next_state_mppi[5], next_state_mppi[9], next_state_mppi[10], next_state_mppi[11]])
            cons = 1
            if debug:
                print("mppi control = ", mppi_control_input)
                print("mppi state = ", self.mppi_state)
                print("mppi next state = ", next_state_mppi)
                print("state = ", current_state_mppi)
            self.pid_target[:] = pid_target_mppi
            pid_target_mppi = np.array([next_state_mppi[3], next_state_mppi[4], next_state_mppi[5], next_state_mppi[9], next_state_mppi[10], next_state_mppi[11]])
            self.pid_targets.append(pid_target_mppi)
            mppi_duration = (time.time() - start_time)
            time_to_sleep = rate_mppi - mppi_duration
            # mujoco.mj_step(self.model, self.data)
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)         
    
            self.current_state, self.gravity_compensation_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
            current_state_mppi = -self.current_state.copy()

            self.mppi_controller.shift_and_update(current_state_mppi, optimal_control_seq, num_shifts=1)

    def pid_position_loop(self):
        rate_pid_pos = 0.05 # 50Hz
        while not self.terminate:
            start_time = time.time()
            target_state = np.array([1, -2, 3, 0.1, -0.1, 0.2])
            pid_state = np.array([self.current_state[0], self.current_state[1], self.current_state[2], self.current_state[6], self.current_state[7], self.current_state[8]])
            control_inputs_vel = self.pid_position.update(pid_state, target_state)
            # control_inputs_vel[:3] += self.gravity_compensation_body
            # control_inputs_vel[3:] *= 0
            self.pid_target = control_inputs_vel
            # self.pid_targets.append(control_inputs_vel)
            self.pid_targets.append(self.pid_target)
            time_to_sleep = rate_pid_pos - (time.time() - start_time)
            if time_to_sleep > 0:
                time.sleep(time_to_sleep)

    def simulate(self):
        mppi_thread = threading.Thread(target=self.mppi_loop)
        pid_thread = threading.Thread(target=self.pid_loop)
        # pid_pos_thread = threading.Thread(target=self.pid_position_loop)
        mppi_thread.start()
        pid_thread.start()
        # pid_pos_thread.start()
        start_time = time.time()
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
            # pid_pos_thread.join()
            pid_thread.join()
            glfw.terminate()

            duration = time.time() - start_time
            

            # Plotting
            plt.figure(figsize=(10, 6))
            # Time vector for plotting
            dt = 0.0025
            timesteps = np.arange(0, len(self.states)*dt, dt) * duration / (len(self.states)*dt)
            # timesteps = np.arange(len(self.states))
            dt_mppi = 0.02
            timesteps_mppi = np.arange(0, len(self.mppi_states)*dt_mppi, dt_mppi) * duration / (len(self.mppi_states)*dt_mppi)
            timesteps_pid_targets = np.arange(0, len(self.pid_targets)*dt_mppi, dt_mppi) * duration / (len(self.pid_targets)*dt_mppi)
            self.states = np.array(self.states)
            self.mppi_states = np.array(self.mppi_states)
            self.pid_targets = np.array(self.pid_targets)

            plt.subplot(1, 2, 1)
            plt.plot(self.states[:, 0], label='X')
            plt.plot(self.states[:, 1], label='Y')
            plt.plot(self.states[:, 2], label='Z')
            plt.title('Position Over Time')
            plt.xlabel('Timestep')
            plt.ylabel('Position')
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.plot(self.states[:, 6], label='Roll')
            plt.plot(self.states[:, 7], label='Pitch')
            plt.plot(self.states[:, 8], label='Yaw')
            plt.title('Orientation Over Time')
            plt.xlabel('Timestep')
            plt.ylabel('Angle (rad)')
            plt.legend()

            # plt.subplot(2, 2, 3)
            # plt.plot(timesteps, self.states[:, 3], label='X Velocity')
            # plt.plot(timesteps, self.states[:, 4], label='Y Velocity')
            # plt.plot(timesteps, self.states[:, 5], label='Z Velocity')

            # plt.plot(timesteps_pid_targets, self.pid_targets[:, 0], label='X vel target', linestyle='dashed')
            # plt.plot(timesteps_pid_targets, self.pid_targets[:, 1], label='Y vel target', linestyle='dashed')
            # plt.plot(timesteps_pid_targets, self.pid_targets[:, 2], label='Z vel target', linestyle='dashed')
            # plt.title('Velocity Over Time')
            # plt.xlabel('Timestep')
            # plt.ylabel('Velocity')
            # plt.legend()

            # plt.subplot(2, 2, 4)
            # plt.plot(timesteps, self.states[:, 9], label='w Roll')
            # plt.plot(timesteps, self.states[:, 10], label='w Pitch')
            # plt.plot(timesteps, self.states[:, 11], label='w Yaw')

            # plt.plot(timesteps_pid_targets, self.pid_targets[:, 3], label='Roll rate target', linestyle='dashed')
            # plt.plot(timesteps_pid_targets, self.pid_targets[:, 4], label='Pitch rate target', linestyle='dashed')
            # plt.plot(timesteps_pid_targets, self.pid_targets[:, 5], label='Yaw rate target', linestyle='dashed')

            # plt.title('Angular Velocity Over Time')
            # plt.xlabel('Timestep')
            # plt.ylabel('Angle (rad)')
            # plt.legend()

            plt.tight_layout()
            plt.show()



            
def main():
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor_wall.xml"))
    sim = ControlHexarotor(xml_path)
    sim.reset()
    sim.simulate()

if __name__ == "__main__":
    main()
    

