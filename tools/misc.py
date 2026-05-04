import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
import glfw
import random
import os
import torch

def quaternion_to_euler(quat):
    """
    Convert a quaternion into Euler angles (roll, pitch, yaw) in radians.
    """
    x, y, z, w = quat
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x*x + y*y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y**2 + z**2))

    if roll > np.pi/2:
            roll -= np.pi
    if roll < -np.pi/2:
        roll += np.pi
    temp = yaw
    yaw = -roll
    roll = temp
    pitch = -pitch

    return roll, pitch, yaw


def load_simulation(xml_path):
    """
    Load the MuJoCo model and simulation.
    """
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    # viewer = mujoco.MjViewer(sim)
    # viewer.cam.distance = 20.0
    # viewer.cam.azimuth = 0.0
    # viewer.cam.elevation = -30.0
    return model, data

def get_total_forces_and_torques(data, model):
    geom_name = 'end_effector'
    geom_id = model.geom(geom_name).id
    
    contact_forces_torques = []

    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 == geom_id or contact.geom2 == geom_id:
            # Pre-allocate a NumPy array for the result
            force_torque_result = np.zeros(6)  # 6D vector for force and torque
            
            # Call mj_contactForce with the pre-allocated array
            mujoco.mj_contactForce(model, data, i, force_torque_result)
            
            contact_forces_torques.append(force_torque_result)

    total_force_torque = np.sum(contact_forces_torques, axis=0) if contact_forces_torques else np.zeros(6)
    # return total_force_torque[:3], total_force_torque[3:]  # Split into force and torque components
    return np.clip(total_force_torque[:3], -20, 20), total_force_torque[3:]  # Split into force and torque components

def get_total_forces_and_torques_bolt_latching(data, model):
    geom_names = ['end_effector', 'latch1', 'latch2', 'latch3', 'latch4', 'latch5', 'latch6']
    geom_ids = [model.geom(name).id for name in geom_names]
    
    contact_forces_torques = []

    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 in geom_ids or contact.geom2 in geom_ids:
            # Pre-allocate a NumPy array for the result
            force_torque_result = np.zeros(6)  # 6D vector for force and torque
            
            # Call mj_contactForce with the pre-allocated array
            mujoco.mj_contactForce(model, data, i, force_torque_result)
            
            contact_forces_torques.append(force_torque_result)

    total_force_torque = np.sum(contact_forces_torques, axis=0) if contact_forces_torques else np.zeros(6)
    # return total_force_torque[:3], total_force_torque[3:]  # Split into force and torque components
    return np.clip(total_force_torque[:3], -20, 20), np.clip(total_force_torque[3:], -20, 20)  # Split into force and torque components

def get_total_forces_and_torques_bolt_latching_using_contact(data, model):
    geom_names = ['end_effector', 'latch1', 'latch2', 'latch3', 'latch4', 'latch5', 'latch6']
    geom_ids = [model.geom(name).id for name in geom_names]
    
    contact_forces_torques = []

    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 in geom_ids or contact.geom2 in geom_ids:
            # Pre-allocate a NumPy array for the result
            force_torque_result = np.zeros(6)  # 6D vector for force and torque
            
            # Call mj_contactForce with the pre-allocated array
            mujoco.mj_contactForce(model, data, i, force_torque_result)
            
            contact_forces_torques.append(force_torque_result)

    total_force_torque = np.sum(contact_forces_torques, axis=0) if contact_forces_torques else np.zeros(6)
    return np.clip(total_force_torque[:3], -20, 20), np.clip(total_force_torque[3:], -20, 20)  # Split into force and torque components


def get_end_effector_contact_force_world(data, model, geom_name='end_effector'):
    """
    Compute the total end-effector contact force expressed in the world frame.

    Notes:
    - Uses mj_contactForce which returns forces in the contact frame; we rotate to world via contact.frame.
    - Sums forces for all contacts involving the specified geom.
    - Clamps the resulting force to a reasonable range to avoid outliers due to solver spikes.
    """
    try:
        geom_id = model.geom(geom_name).id
    except Exception:
        return np.zeros(3)

    total_world_force = np.zeros(3)
    for i in range(data.ncon):
        contact = data.contact[i]
        if contact.geom1 == geom_id or contact.geom2 == geom_id:
            # Force in contact frame
            ft_cf = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, ft_cf)
            f_cf = ft_cf[:3]
            # Rotate to world using contact frame (row-major 3x3)
            try:
                R_cf2w = np.array(contact.frame).reshape(3, 3)
                f_w = R_cf2w @ f_cf
            except Exception:
                # Fallback: if frame not available, approximate as-is
                f_w = f_cf
            total_world_force += f_w

    # Clip for robustness
    return np.clip(total_world_force, -200.0, 200.0)


def get_body_external_force_world(data, model, body_name: str) -> np.ndarray:
    """
    Return net external force on a body in world frame using data.cfrc_ext (6D per body).
    """
    try:
        body_id = model.body(body_name).id
        return np.array(data.cfrc_ext[body_id][:3])
    except Exception:
        return np.zeros(3)


def estimate_end_effector_force(contact_normal, actuator_force):
    """
    Estimate the force at the end-effector by projecting the exerted forces by the actuators
    onto the contact plane's normal vector.
    
    Parameters:
    - contact_normal: np.array, the normal vector of the contact plane at the end-effector.
    - actuator_forces: np.array, the magnitudes of forces exerted by each actuator.
    - actuator_directions: np.array, the direction vectors of forces exerted by each actuator.
    
    Returns:
    - float: Estimated force magnitude at the end-effector in the direction of the contact normal.
    """
    
    # Normalize the contact normal vector to ensure it's a unit vector
    contact_normal = contact_normal / np.linalg.norm(contact_normal)
    
    # Project the net force vector onto the contact normal
    force_projection = np.dot(actuator_force, contact_normal)
    
    return force_projection

def predict_next_state(loaded_model, loaded_scaler, current_state, control_input, ee_force, bolt_state):
    loaded_model.eval()  # Set the model to evaluation mode
    input_features = np.concatenate([current_state, control_input, ee_force, bolt_state])
    input_features_scaled = loaded_scaler.transform(input_features.reshape(1, -1))
    input_tensor = torch.tensor(input_features_scaled, dtype=torch.float32)
    with torch.no_grad():
        predicted_next_state = loaded_model(input_tensor).numpy()
    return predicted_next_state


def update_simulation_state(data, hexarotor_body_id, cam, gravity_compensation, hex_controller):
    """
    Update the simulation state including position, velocity, and camera positioning.
    """
    position = data.xpos[hexarotor_body_id]
    velocity = data.qvel[:3]
    orientation_quat = data.xquat[hexarotor_body_id]
    if np.linalg.norm(orientation_quat) == 0:
            orientation_quat = np.array([1, 0, 0, 0])  # Default quaternion
    angular_velocity = data.qvel[3:6]
    if angular_velocity.shape[0] == 0:
        angular_velocity = np.zeros(3)

    cam.lookat[0], cam.lookat[1], cam.lookat[2] = position

    orientation_euler = quaternion_to_euler(orientation_quat)
    current_state = np.concatenate([position, velocity, orientation_euler, angular_velocity])

    rotation_matrix = Rotation.from_euler('xyz', orientation_euler).as_matrix()
    gravity_vector_world = np.array([0, 0, gravity_compensation])
    gravity_vector_body = rotation_matrix.T.dot(gravity_vector_world)

    # Only update controller state if controller is provided
    if hex_controller is not None:
        hex_controller.current_state = current_state
        hex_controller.gravity_vector_body = gravity_vector_body

    return current_state, gravity_vector_body

def apply_control_limits(control_inputs, min_limits=np.array([-20, -20, 0, -10, -10, -10]), max_limits=np.array([20, 20, 40, 10, 10, 10])):
    """
    Apply clipping to ensure control inputs are within specified limits.
    """
    return np.clip(control_inputs, min_limits, max_limits)

def update_contact_info(model, data, contact_forces, contact_torques):
    """
    Update lists of contact forces and torques based on simulation data.
    """
    total_force, total_torque = get_total_forces_and_torques(data, model)
    # total_force, total_torque = get_total_forces_and_torques_bolt_latching(data, model)
    # total_force, total_torque = get_total_forces_and_torques_bolt_latching_using_contact(data, model)
    contact_forces.append(total_force.copy())
    contact_torques.append(total_torque.copy())

def perform_simulation_step(window, model, data, scene, context, cam, i):
    """
    Perform a step in the simulation, including rendering and event polling.
    """
    option = mujoco.MjvOption()
    try:
        mujoco.mj_step(model, data)
        # Ensure `option` is correctly initialized and passed instead of None
        mujoco.mjv_updateScene(model, data, option, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
        width, height = glfw.get_framebuffer_size(window)
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), scene, context)

        glfw.swap_buffers(window)
        glfw.poll_events()
    except Exception as e:
        print(f"Error during simulation step: {e}")
        return True

    if glfw.window_should_close(window):
        return True


def get_next_state_and_force(data, hexarotor_body_id, dt, velocity, predicted_dynamics, hex_mass):
    """
    Calculate next state and force based on current simulation data.
    """
    position_next = data.xpos[hexarotor_body_id]
    velocity_next = data.qvel[hexarotor_body_id * 3:hexarotor_body_id * 3 + 3]
    orientation_quat_next = data.xquat[hexarotor_body_id]
    angular_velocity_next = data.qvel[hexarotor_body_id * 3 + 3:hexarotor_body_id * 3 + 6]

    # Safety checks for array shapes
    if len(velocity_next) == 0:
        velocity_next = np.zeros(3)
    if len(velocity) == 0:
        velocity = np.zeros(3)
    if len(position_next) == 0:
        position_next = np.zeros(3)
    if len(angular_velocity_next) == 0:
        angular_velocity_next = np.zeros(3)

    next_state = np.concatenate([position_next, velocity_next, quaternion_to_euler(orientation_quat_next), angular_velocity_next])
    
    # Safety check for predicted_dynamics shape
    if len(predicted_dynamics) >= 6:
        predicted_acceleration = predicted_dynamics[3:6]
    else:
        predicted_acceleration = np.zeros(3)  # Fallback to zero acceleration
    
    estimated_contact_force = hex_mass * ((velocity_next - velocity) / dt - predicted_acceleration)

    return next_state, -estimated_contact_force


def save_dataset(states, actions, next_states, contact_forces, next_forces, filename="dataset.npz", directory="./data"):
    """
    Save the provided datasets to a compressed NumPy array file (.npz).

    Parameters:
    - states: NumPy array of states.
    - actions: NumPy array of actions.
    - next_states: NumPy array of next states.
    - contact_forces: NumPy array of contact forces.
    - next_forces: NumPy array of next forces.
    - filename: String, the name of the file to save the data to.
    - directory: String, the directory where the file will be saved.
    """
    # Ensure the directory exists, if not, create it
    if not os.path.exists(directory):
        os.makedirs(directory)

    filepath = os.path.join(directory, filename)

    # Save the arrays to a .npz file
    np.savez(filepath, states=states, actions=actions, next_states=next_states, contact_forces=contact_forces, next_forces=next_forces)

    print(f"Dataset saved to {filepath}")

def phase_based_behavior(i, hex_controller, phase_length=300, total_phases=6):
    """
    Define behavior based on the current phase of the simulation.
    """
    current_phase = (i % (phase_length * total_phases)) // phase_length
    
    rpy_angles = np.zeros(3)
    # Phase 0: Approach contact point and set random attitude
    if current_phase == 0:
        print(f'phase{current_phase}, goal = p : {hex_controller.desired_x[:3]}, att : {hex_controller.desired_x[6:9]}')
        if i % phase_length == 0:
            hex_controller.desired_x[0] = 12.7
            # Generate random roll, pitch, yaw angles within [-15, 15] degrees
            # rpy_angles = [np.radians(random.uniform(-15, 15)) for _ in range(3)]
            # hex_controller.desired_x[6:9] = rpy_angles
        # Further computations needed to adjust x for contact based on rpy
    
    # Phase 1: Make contact at adjusted x position
    elif current_phase == 1:
        print(f'phase{current_phase}, goal = p : {hex_controller.desired_x[:3]}, att : {hex_controller.desired_x[6:9]}')
        if i % phase_length == 0:  # At the start of the phase
            # Compute and set the adjusted x position for contact
            # Placeholder: Need to calculate based on rpy
            hex_controller.desired_x[0] = 12.85#/(np.cos(rpy_angles[0])*np.cos(rpy_angles[1]))
    
    # Phase 2: Random movement decision
    elif current_phase == 2:
        print(f'phase{current_phase}, goal = p : {hex_controller.desired_x[:3]}, att : {hex_controller.desired_x[6:9]}')
        if i % phase_length == 0:
            action = random.choice(['y', 'z', 'yz'])
            if action == 'y':
                hex_controller.desired_x[1] = random.choice([-1, 1])  # Move 1m left/right
            elif action == 'z':
                hex_controller.desired_x[2] = random.choice([2, 4])  # Move 1m up/down
            elif action == 'yz':
                hex_controller.desired_x[1] = random.choice([-1, 1])  # Move in both y
                hex_controller.desired_x[2] = random.choice([2, 4])  # and z
                
    # Phase 3: Disconnect from contact
    elif current_phase == 3:
        print(f'phase{current_phase}, goal = p : {hex_controller.desired_x[:3]}, att : {hex_controller.desired_x[6:9]}')
        hex_controller.desired_x[0] = 12.5

def phase_based_behavior_bolt(i, hex_controller, phase_length=1500, total_phases=4):
    """
    Define behavior based on the current phase of the simulation.
    """
    current_phase = (i % (phase_length * total_phases)) // phase_length
    
    rpy_angles = np.zeros(3)
    # Phase 0: Approach bolt
    if current_phase == 0:
        print(f'phase{current_phase}, goal = p : {hex_controller.desired_x[:3]}, att : {hex_controller.desired_x[6:9]}')
        if i % phase_length == 0:
            hex_controller.desired_x[0] = 12
            
    # Phase 1: Latch
    elif current_phase == 1:
        print(f'phase{current_phase}, goal = p : {hex_controller.desired_x[:3]}, att : {hex_controller.desired_x[6:9]}')
        if i % phase_length == 0:  # At the start of the phase
            hex_controller.desired_x[0] = 12.85
    
    # Phase 2: Turn the bolt
    elif current_phase == 2:
        print(f'phase{current_phase}, goal = p : {hex_controller.desired_x[:3]}, att : {hex_controller.desired_x[6:9]}')
        if i % phase_length == 0:
            hex_controller.desired_x[6] = np.deg2rad(10)
                
    # Phase 3: Unturn the bolt
    elif current_phase == 3:
        print(f'phase{current_phase}, goal = p : {hex_controller.desired_x[:3]}, att : {hex_controller.desired_x[6:9]}')
        hex_controller.desired_x[6] = np.deg2rad(0)