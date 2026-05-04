import os
import numpy as np
import mujoco
import glfw
import torch
import joblib
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

from tools.mujoco_base import MuJoCoBase  # Assuming this provides basic functionality similar to your environment
from tools import misc
from controllers.hex_controller import HexarotorController
from tools.plot_utils import PlotUtils
from training.learn_friction_horizon import DynamicsModelRNN

class ControlHexarotor(MuJoCoBase):
    def __init__(self, xml_path):
        super().__init__(xml_path)  # Load simulation environment and initialize parameters
        self.hex_controller = HexarotorController()
        self.hex_controller.Q = np.diag([10, 10, 20, 1, 1, 1, 10, 10, 20, 1, 1, 1]) + 1e-5 * np.eye(12)
        self.hex_controller.R = self.R = np.diag([1 ,1, 1, 1, 1, 1]) + 1e-5 * np.eye(6)
        self.hexarotor_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hexarotor")
        self.bolt_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bolt")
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
        self.gravity_compensation = self.hex_mass * 9.81
        self.hex_controller.m = self.hex_mass
        self.inertia_flat = self.model.body_inertia[self.hexarotor_body_id].copy()
        inertia_matrix = np.zeros((3, 3))
        np.fill_diagonal(inertia_matrix, self.inertia_flat)
        self.hex_controller.J = inertia_matrix
        self.states, self.actions, self.contact_forces, self.contact_torques, self.predicted_states, self.predicted_dynamics_agg, self.predicted_contact_forces, self.next_states, self.next_forces = [], [], [], [], [], [], [], [], []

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

    def _calculate_orientation_difference(self, end_effector_quat, bolt_quat):
        # Create rotation objects from quaternions
        if np.linalg.norm(end_effector_quat) == 0:
            end_effector_quat[3] = 1
        if np.linalg.norm(bolt_quat) == 0:
            bolt_quat[3] = 1
        end_effector_rotation = R.from_quat(end_effector_quat)
        bolt_rotation = R.from_quat(bolt_quat)

        # Calculate the relative rotation from end_effector to bolt
        relative_rotation = bolt_rotation * end_effector_rotation.inv()

        # Convert to Euler angles (roll, pitch, yaw) in radians
        roll, pitch, yaw = relative_rotation.as_euler('xyz', degrees=False)

        # Return the differences in roll, pitch, and yaw
        return np.array([roll, pitch, yaw])
    
    def get_geom_position(self, model, data, geom_name):
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        return data.geom_xpos[geom_id]
    
    def simulate(self):
        while not glfw.window_should_close(self.window):
            simstart = self.data.time
            while (self.data.time - simstart < 1.0/self.frame_rate * self.rtf):
                self.cnt+=1
                current_state, gravity_vector_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
                control_inputs = self.hex_controller.lqr_control(current_state.copy())
                control_inputs[:3] += gravity_vector_body  # Add rotated gravity vector to the first three control inputs
                self.data.ctrl[:] = control_inputs
                self.states.append(current_state)
                self.actions.append(control_inputs)
                misc.update_contact_info(self.model, self.data, self.contact_forces, self.contact_torques)
                predicted_dynamics = self.hex_controller.hex_dynamics(current_state, control_inputs)
                self.predicted_dynamics_agg.append(predicted_dynamics)
                next_state, next_force = misc.get_next_state_and_force(self.data, self.hexarotor_body_id, self.model.opt.timestep, current_state[3:6], predicted_dynamics, self.hex_mass)
                self.next_states.append(next_state)
                self.next_forces.append(next_force)
                # Step simulation environment
                print("time = ",self.cnt)
                
                # latch_positions = [self.get_geom_position(self.model, self.data, f"latch{i}") for i in range(1, 7)]
                # centroid = np.mean(latch_positions, axis=0)
                # rel_pos = self.data.xpos[self.bolt_body_id] - centroid
                # rel_att = self._calculate_orientation_difference(self.data.xquat[self.hexarotor_body_id], self.data.xquat[self.bolt_body_id])
                
                # print("pos reward = ", np.linalg.norm(rel_pos))
                # print("att reward = ", np.linalg.norm(rel_att))
                
                # if self.cnt > 500:
                #     self.hex_controller.desired_x[0] = 12
                # if self.cnt > 1500:
                #     self.hex_controller.desired_x[0] = 12.85
                
                # if self.cnt > 2500:
                #     self.hex_controller.desired_x[6] = np.deg2rad(10)
                # if self.cnt > 3500:
                #     self.hex_controller.desired_x[6] = np.deg2rad(0)
                # if self.cnt > 4500:
                #     self.hex_controller.desired_x[0] = 12
                # if self.cnt > 900:
                #     self.hex_controller.desired_x[2] = 4.5
                # if self.cnt > 1200:
                #     self.hex_controller.desired_x[2] = 2.5
                # if self.cnt > 1400:
                #     self.hex_controller.desired_x[1] = 0.5
                misc.phase_based_behavior_bolt(self.cnt, self.hex_controller, 2000)
                mujoco.mj_step(self.model, self.data)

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
        fig, axs = plt.subplots(3, 1, figsize=(15, 20))
        self.next_forces = np.array(self.next_forces)
        print("next forces shape: ", self.next_forces.shape)
        axs[0].plot(self.next_forces[:, 0], label='ground force X')
        axs[1].plot(self.next_forces[:, 1], label='ground force Y')
        axs[2].plot(self.next_forces[:, 2], label='ground force Z')
        plt.show()
        self.contact_forces = plot_utils.plot_results(np.array(self.states), np.array(self.actions), np.array(self.contact_forces), np.array(self.contact_torques), np.array(self.predicted_states), np.array(self.predicted_dynamics_agg), np.array(self.predicted_contact_forces), np.array(self.next_states), False)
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
                # model_input = np.concatenate([hex_state, controls])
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
def main():
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor_bolt.xml"))
    sim = ControlHexarotor(xml_path)
    sim.reset()
    sim.simulate()

if __name__ == "__main__":
    main()
