import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
import mujoco
import glfw
import math
import torch
import joblib
from datetime import datetime
import random

from controllers.hex_controller import HexarotorController
from training.network_structures.fully_connected import DynamicsModel
from training.network_structures.deeper_fully_connected import DynamicsModelDeeper
from training.network_structures.RNN_horizon import DynamicsModelRNN
from tools import misc
from tools.plot_utils import PlotUtils

def main():
    xml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./envs/assets", "hexarotor_wall.xml"))
    model, data = misc.load_simulation(xml_path)
    hex_controller = HexarotorController()

    hexarotor_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hexarotor")
    hex_mass = model.body_mass[hexarotor_body_id]
    print("Mass =", hex_mass)
    gravity_compensation = hex_mass * 9.81
    hex_controller.m = hex_mass

    inertia_flat = model.body_inertia[hexarotor_body_id].copy()
    inertia_matrix = np.zeros((3, 3))
    np.fill_diagonal(inertia_matrix, inertia_flat)
    hex_controller.J = inertia_matrix

    print("Full body inertia matrix of the hexarotor:")
    print(inertia_flat)

    positions, orientations, control_inputs_list, contact_forces, contact_torques = [], [], [], [], []
    predicted_dynamics_agg, predicted_contact_forces = [], []

    predict, predict_horizon, predict_contact_force_horizon, data_set_generation = False, False, False, True
    predict_contact_force_next_step = False

    # Initialize lists to store data
    states, actions, next_states, next_forces, est_cont_forces, predicted_states = [], [], [], [], [], []
    bolt_states = []

    closed, dt, i = False, model.opt.timestep, 0
    if not glfw.init():
        return

    window = glfw.create_window(1200, 900, "MuJoCo Simulation", None, None)
    if not window:
        glfw.terminate()
        return

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    scene = mujoco.MjvScene(model, maxgeom=1000)
    cam, option, context = mujoco.MjvCamera(), mujoco.MjvOption(), mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
    cam.distance = 5  # Distance from the target
    cam.azimuth = 45  # Azimuth angle in degrees
    cam.elevation = -25  # Elevation angle in degrees
    while not closed:
        i += 1
        current_state, gravity_vector_body = misc.update_simulation_state(data, hexarotor_body_id, cam, gravity_compensation, hex_controller)

        # if data_set_generation:
        #     misc.phase_based_behavior(i, hex_controller)

        control_inputs = hex_controller.lqr_control(current_state.copy())
        control_inputs[:3] += gravity_vector_body  # Add rotated gravity vector to the first three control inputs
        misc.apply_control_limits(control_inputs)

        # data.ctrl[:] = control_inputs
        c = np.zeros(6)
        c[0] = 20
        c[2] = hex_mass * 9.81
        data.ctrl[:] = c
        states.append(current_state.copy())
        actions.append(control_inputs.copy())
        misc.update_contact_info(model, data, contact_forces, contact_torques)

        predicted_dynamics = hex_controller.hex_dynamics(current_state, control_inputs)
        predicted_dynamics_agg.append(predicted_dynamics)
        
        option = mujoco.MjvOption()
        closed = misc.perform_simulation_step(window, model, data, scene, context, cam, i)

        next_state, next_force = misc.get_next_state_and_force(data, hexarotor_body_id, dt, current_state[3:6], predicted_dynamics, hex_mass)
        next_states.append(next_state)
        next_forces.append(next_force)

    plot_utils = PlotUtils()
    plot_utils.plot_results(np.array(states), np.array(actions), np.array(contact_forces), np.array(contact_torques), np.array(predicted_states), np.array(predicted_dynamics_agg), np.array(predicted_contact_forces), np.array(next_states), predict)

    if data_set_generation:
        misc.save_dataset(np.array(states), np.array(actions), np.array(next_states), np.array(contact_forces), np.array(next_forces))

# Auxiliary functions like misc.phase_based_behavior, misc.update_simulation_state, etc., should be defined outside of the main function to handle specific tasks.

if __name__ == "__main__":
    main()
