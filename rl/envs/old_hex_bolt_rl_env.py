import gym
from gym import spaces
import numpy as np
import os
import mujoco
import sys
import glfw
import quaternion
from scipy.spatial.transform import Rotation as R

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

sys.path.append(os.path.abspath('/home/mohammad/workspace/aerial_manipulation_mujoco'))
from controllers.hex_controller import HexarotorController
from tools.mujoco_base import MuJoCoBase
from tools import misc

log_dir = "./logs/"

class HexarotorBoltEnv(gym.Env):
    """Custom Environment that follows gym interface"""
    metadata = {'render.modes': ['human', 'offscreen']}

    def __init__(self, xml_file='/home/mohammad/workspace/aerial_manipulation_mujoco/envs/assets/hexarotor_bolt_rl.xml', train=False):
        super(HexarotorBoltEnv, self).__init__()

        # Load the Mujoco model
        self.mj_sim = MuJoCoBase(xml_file, train=train)
        
        # Initialize HexarotorController
        self.hex_controller = HexarotorController()
        self.hexarotor_body_id = mujoco.mj_name2id(self.mj_sim.model, mujoco.mjtObj.mjOBJ_BODY, "hexarotor")
        self.bolt_body_id = mujoco.mj_name2id(self.mj_sim.model, mujoco.mjtObj.mjOBJ_BODY, "bolt")
        self.hex_mass = self.mj_sim.model.body_mass[self.hexarotor_body_id]
        # Define action and observation space
        # They must be gym.spaces objects

        # low = np.array([-1.0, -1.0, -1.0, np.deg2rad(-1), np.deg2rad(-1), np.deg2rad(-1)], dtype=np.float32)
        # high = np.array([1.0, 1.0, 1.0, np.deg2rad(1), np.deg2rad(1), np.deg2rad(1)], dtype=np.float32)
        
        low = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        
        self.action_space = spaces.Box(low=low, high=high, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)

        self.viewer = None
        self.current_step = 0
        self.max_steps = 400

    def step(self, action):
        self.current_step += 1
        # Execute one time step within the environment
        # Apply action
        current_state, gravity_vector_body = misc.update_simulation_state(self.mj_sim.data, self.hexarotor_body_id, self.mj_sim.cam, self.hex_mass * 9.81, self.hex_controller)
        self.hex_controller.desired_x[:3] = current_state[:3] + action[:3]
        # self.hex_controller.desired_x[6:9] = current_state[6:9] + action[3:]
        control_inputs = self.hex_controller.lqr_control(current_state.copy())
        control_inputs[:3] += gravity_vector_body
        self.mj_sim.data.ctrl[:] = control_inputs
        mujoco.mj_step(self.mj_sim.model, self.mj_sim.data)
        
        # Calculate observation
        observation = self._get_obs()
        
        
        # Calculate reward
        reward = self._get_reward(observation)
        
        # Check if episode is done
        done = self._is_done(observation)
        
        # Optional: provide additional info
        info = {}
        
        return observation, reward, done, info

    def reset(self, **kwargs):
        seed = kwargs.get('seed')
        if seed is not None:
            self.seed(seed)
        # Reset the state of the environment to an initial state
        self.mj_sim.reset()
        return self._get_obs()  # return initial observation

    def render(self, mode='human'):
        # Render the environment to the screen
        # if self.viewer is None:
        #     if mode == 'human':
        #         self.viewer = mujoco.MjViewer(self.sim)
        #     elif mode == 'offscreen':
        #         self.viewer = mujoco.MjRenderContextOffscreen(self.sim, device_id=0)
        # elif mode == 'human':
        #     self.viewer.render()

        # get framebuffer viewport
        viewport_width, viewport_height = glfw.get_framebuffer_size(self.mj_sim.window)
        viewport = mujoco.MjrRect(0, 0, viewport_width, viewport_height)
        # Update scene and render
        mujoco.mjv_updateScene(self.mj_sim.model, self.mj_sim.data, self.mj_sim.opt, None, self.mj_sim.cam, mujoco.mjtCatBit.mjCAT_ALL.value, self.mj_sim.scene)
        mujoco.mjr_render(viewport, self.mj_sim.scene, self.mj_sim.context)
        # swap OpenGL buffers (blocking call due to v-sync)
        glfw.swap_buffers(self.mj_sim.window)
        # process pending GUI events, call GLFW callbacks
        glfw.poll_events()

    def close(self):
        if self.viewer is not None:
            # There's no close method for MjViewer in the newer Mujoco bindings, 
            # but we can manually deallocate resources if needed.
            self.viewer = None

    def seed(self, seed=None):
        """
        Set the seed for this env's random number generator(s).

        :param seed: (int) The seed; if None, do not set the seed.
        :return: (list) List of seeds used in this env's random number generators.
        """
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        # Set the seed for other libraries you might be using (e.g., random, np)
        # Example: np.random.seed(seed) if you're using numpy's RNG
        return [seed]
    
    def _get_obs(self):
        # Implement how to get the current observation
        # Example: position, velocity, etc.
        # return np.concatenate([self.mj_sim.data.xpos[self.hexarotor_body_id], self.mj_sim.data.xquat[self.hexarotor_body_id], \
                            #    self.mj_sim.data.xpos[self.bolt_body_id], self.mj_sim.data.xquat[self.bolt_body_id]])
        
        
        return np.concatenate([np.array([11, 1, 3]) - self.mj_sim.data.xpos[self.hexarotor_body_id], self.mj_sim.data.qvel[:3]])

    def _get_reward(self, observation):
        # Implement reward function
        # print("observation = ", observation)
        # Simplified distance calculation (replace with actual calculation)
        hex_pos = observation[:3]
        # hex_quat = observation[3:7]
        # bolt_pos = observation[7:10]
        # bolt_quat = observation[10:]
        bolt_pos = np.array([11, 1, 3])
        bolt_quat = np.array([1, 0, 0, 0])
        distance_to_bolt = np.linalg.norm(hex_pos - bolt_pos)
        # orientation_difference = self._calculate_orientation_difference(hex_quat, bolt_quat)

        # Distance reward (more negative the farther the end effector is from the bolt)
        reward = -1*distance_to_bolt
        
        # Orientation reward (optional)
        # orientation_reward = -abs(orientation_difference)  # Example calculation
        # reward += orientation_reward
        
        
        
        if distance_to_bolt < 1: 
            reward += 10
        
        # if orientation_difference < 0.1:
        #     reward += 10

        if distance_to_bolt < 0.1:
            reward += 100

        # if distance_to_bolt < 0.01 and orientation_difference < 0.01:
        #     reward += 1000
        

        # Successful latching reward
        # if self._is_latched():
        #     reward += 100  # Large positive reward for latching

        # Example penalty for excessive movement or force (optional)
        # reward -= np.sum(np.abs(self.sim.data.ctrl)) * penalty_factor
        print("dist = ", distance_to_bolt)
        # print("ori dist = ", orientation_difference)
        print("reward = ", reward)

        return reward


    def _is_done(self, observation):
        # Implement logic to determine when an episode is finished
        # Example: reaching the bolt or exceeding a time limit
        # if self._is_latched():
        #     return True  # Episode ends if successfully latched

        if np.linalg.norm(observation[:3] - np.array([11, 1, 3])) < 0.1:
            return True
        
        if self.current_step >= self.max_steps:
            return True  # Time limit condition

        # Example out-of-bounds condition (optional)
        # if not self._is_within_operational_bounds():
        #     return True

        return False
    
    def _is_latched(self):
        # Determine if the end effector has successfully latched onto the bolt
        # This would involve checking if the distance and orientation to the bolt are within acceptable thresholds
        distance_to_bolt = np.linalg.norm(self.mj_sim.data.xpos[self.hexarotor_body_id] - self.mj_sim.data.xpos[self.bolt_body_id])
        orientation_difference = self._calculate_orientation_difference(self.mj_sim.data.xquat[self.hexarotor_body_id], self.mj_sim.data.xquat[self.bolt_body_id])

        distance_threshold = 0.005  # Example threshold
        orientation_threshold = np.deg2rad(2)  # Example threshold
        
        return distance_to_bolt < distance_threshold and orientation_difference < orientation_threshold

    def _calculate_orientation_difference(self, end_effector_quat, bolt_quat):
        """
        Calculates the angular difference between the end effector's orientation and the bolt's orientation using quaternions.
        
        Parameters:
        - end_effector_quat: Quaternion representing the end effector's orientation as [x, y, z, w].
        - bolt_quat: Quaternion representing the bolt's orientation as [x, y, z, w].
        
        Returns:
        - The angular difference in radians.
        """
        # Create rotation objects from quaternions
        end_effector_rotation = R.from_quat(end_effector_quat)
        bolt_rotation = R.from_quat(bolt_quat)
        
        # Calculate the relative rotation from end_effector to bolt
        relative_rotation = bolt_rotation * end_effector_rotation.inv()
        
        # Convert to Euler angles or use magnitude of rotation vector to find the angle
        angle = relative_rotation.magnitude()
        
        # The magnitude gives the smallest angle of rotation needed to align the two orientations
        return angle



if __name__ == "__main__":

    train = True

    if train:
        # Step 1: Wrap your environment with make_vec_env for vectorized operations
        n_envs = 4
        env = make_vec_env(lambda: HexarotorBoltEnv(train=train), n_envs=n_envs)
        # env = make_vec_env(lambda: Monitor(HexarotorBoltEnv()), n_envs=n_envs)

        # Step 2: Instantiate the model with PPO and the vectorized environment
        # model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=log_dir)
        # model = PPO("MlpPolicy", env, verbose=1, ent_coef=0.1, learning_rate=0.01)
        model = PPO("MlpPolicy", env, verbose=1)

        # Setup tensorboard evaluation callback
        eval_env = Monitor(HexarotorBoltEnv(train=train))
        eval_callback = EvalCallback(eval_env, best_model_save_path='./logs/best_model/',
                                    log_path='./logs/results/', eval_freq=500,
                                    deterministic=True, render=False)
        
        # Step 3: Train the model
        # model.learn(total_timesteps=10000, callback=eval_callback)
        model.learn(total_timesteps=10000, progress_bar=True)

        # Step 4: Evaluate the trained agent
        mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10)
        print(f"Mean reward: {mean_reward} +/- {std_reward}")

        # Optional: Save the model
        model.save("ppo_hexarotor")

    else:
        # Optional: Load the model
        model = PPO.load("ppo_hexarotor")

    # Step 5: Test the trained agent
    test_env = HexarotorBoltEnv()  # Create a new instance for testing
    obs = test_env.reset()
    for _ in range(1000):
        action, _states = model.predict(obs, deterministic=True)
        print("action = ", action)
        obs, rewards, dones, info = test_env.step(action)
        test_env.render()
        if dones:
            obs = test_env.reset()

    test_env.close()