import os
import numpy as np
import mujoco
import glfw
import torch
import joblib
import matplotlib.pyplot as plt

from tools.mujoco_base import MuJoCoBase  # Assuming this provides basic functionality similar to your environment
from tools import misc
from controllers.hex_controller import HexarotorController
from tools.plot_utils import PlotUtils
from training.learn_friction_horizon import DynamicsModelRNN
from matplotlib.animation import FuncAnimation

class ControlHexarotor(MuJoCoBase):
    def __init__(self, xml_path):
        super().__init__(xml_path)  # Load simulation environment and initialize parameters
        self.frame_rate = 60
        self.cnt = 0
        self.hex_controller = HexarotorController()
        self.hexarotor_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hexarotor")
        self.hex_mass = self.model.body_mass[self.hexarotor_body_id]
                # Load your model
        # Simulate the model (optional, but ensures positions are up to date)
        mujoco.mj_step(self.model, self.data)

        # Access the CoM position of the specific body
        body_com_world = self.data.xipos[self.hexarotor_body_id]
        body_pos_world = self.data.xipos[self.hexarotor_body_id]
        body_rot_world = self.data.ximat[self.hexarotor_body_id].reshape(3, 3)

        body_com_body_frame = np.dot(body_rot_world.T, (body_com_world - body_pos_world))

        print(f"Center of Mass of the hexarotor : {body_com_body_frame}")
        
    def reset(self):
        self.data.qpos[0] = 0

        # Set camera configuration
        self.cam.azimuth = 90.0
        self.cam.distance = 5.0
        self.cam.elevation = -5
        self.cam.lookat = np.array([0.012768, -0.000000, 1.254336])
        self.states = []

        # mujoco.set_mjcb_control(self.controller)

    def controller(self, current_state, control_inputs):
        # Implement control logic here, similar to the PD controller in the pendulum example
        # This method should compute and return the control inputs for the hexarotor
        pass

    def simulate(self):
        while not glfw.window_should_close(self.window):
            simstart = self.data.time
            while (self.data.time - simstart < 1.0/self.frame_rate * self.rtf):
                self.cnt+=1
                current_state, gravity_vector_body = misc.update_simulation_state(self.data, self.hexarotor_body_id, self.cam, self.hex_mass * 9.81, self.hex_controller)
                # self.data.qpos[0] = 0
                # self.data.qpos[1] = 0
                self.data.qpos[2] = 4
                if self.cnt < 50:
                    self.data.ctrl[:] = np.array([0, 0, 0, 0.0, 0.0, 0.1])
                else:
                    self.data.ctrl[:] = np.array([0, 0, 0, 0, 0, 0])
                mujoco.mj_step(self.model, self.data)
                self.states.append(current_state)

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

        # Plotting
        plt.figure(figsize=(10, 6))
        self.states = np.array(self.states)

        plt.subplot(1, 2, 1)
        plt.plot(self.states[:, 8], label='Yaw')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(self.states[:, 11], label='Yaw rate')
        plt.legend()
        plt.show()

        glfw.terminate()

        
def main():
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor_wall.xml"))
    sim = ControlHexarotor(xml_path)
    sim.reset()
    sim.simulate()

if __name__ == "__main__":
    main()
