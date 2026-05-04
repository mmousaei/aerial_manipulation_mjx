import gym
from gym import spaces
import numpy as np
import os
import mujoco
import sys
import glfw
import quaternion
from scipy.spatial.transform import Rotation as R
import xml.etree.ElementTree as ET

from stable_baselines3 import PPO
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.evaluation import evaluate_policy

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback

import getpass
sys.path.append(os.path.abspath(f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco'))
from controllers.hex_controller import HexarotorController
from tools.mujoco_base import MuJoCoBase
from tools import misc

log_dir = "./logs/"

class HexarotorBoltEnv(gym.Env):
    """Custom Environment that follows gym interface"""
    metadata = {'render.modes': ['human', 'offscreen']}

    def __init__(self, xml_file=f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco/envs/assets/hexarotor_bolt.xml', train=False):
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

        low = np.array([-1.0, -1.0, -1.0, np.deg2rad(-1), np.deg2rad(-1), np.deg2rad(-1)], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, np.deg2rad(1), np.deg2rad(1), np.deg2rad(1)], dtype=np.float32)
        
        # low = np.array([-1.0, -1.0, -1.0])
        # high = np.array([1.0, 1.0, 1.0])
        
        self.action_space = spaces.Box(low=low, high=high, shape=(6,), dtype=np.float32)
        # self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32)

        self.viewer = None
        self.current_step = 0
        self.max_steps = 200

        # Tensorboard logs
        self.reward = 0
        self.successful_latches = 0

    def step(self, action):
        self.current_step += 1
        # Execute one time step within the environment
        # Apply action
        # self.hex_controller.desired_x[:3] = action[:3]
        current_state, gravity_vector_body = misc.update_simulation_state(self.mj_sim.data, self.hexarotor_body_id, self.mj_sim.cam, self.hex_mass * 9.81, self.hex_controller)
        self.hex_controller.desired_x[:3] = current_state[:3] + action[:3]
        self.hex_controller.desired_x[6:9] = action[3:]
        # self.hex_controller.desired_x[6:9] = np.array([0, 0, 0])

        pos_threshold = 0.1
        ori_threshold = 0.02
        cstep = 0
        current_state, gravity_vector_body = misc.update_simulation_state(self.mj_sim.data, self.hexarotor_body_id, self.mj_sim.cam, self.hex_mass * 9.81, self.hex_controller)
        while cstep < 10:
            cstep += 1
            reached = (np.linalg.norm(current_state[:3] - self.hex_controller.desired_x[:3]) > pos_threshold or \
                        np.linalg.norm(current_state[6:9] - self.hex_controller.desired_x[6:9]) > ori_threshold)
            current_state, gravity_vector_body = misc.update_simulation_state(self.mj_sim.data, self.hexarotor_body_id, self.mj_sim.cam, self.hex_mass * 9.81, self.hex_controller)
            control_inputs = self.hex_controller.lqr_control(current_state.copy())
            control_inputs[:3] += gravity_vector_body
            self.mj_sim.data.ctrl[:] = control_inputs
            mujoco.mj_step(self.mj_sim.model, self.mj_sim.data)
        
        # Calculate observation
        observation = self._get_obs()
        
        
        # Calculate reward
        self.reward = self._get_reward(observation, reached)
        
        
        # Check if episode is done
        done = self._is_done(observation, reached)
        
        # Optional: provide additional info
        info = {}
        
        return observation, self.reward, done, info

    def reset(self, **kwargs):
        self.current_step = 0
        self.successful_latches = 0
        seed = kwargs.get('seed')
        if seed is not None:
            self.seed(seed)
        # Reset the state of the environment to an initial state
        self.mj_sim.reset()
        random_position = np.array([np.random.uniform(10, 12.8), np.random.uniform(-1, 1), np.random.uniform(3, 5)])
        self.mj_sim.data.xpos[self.hexarotor_body_id, :] = random_position
        self.mj_sim.data.qpos[:3] = random_position
        print("random poooooooooooooosition: ", random_position)
        print("xpos: ", self.mj_sim.data.xpos[self.hexarotor_body_id])
        print("qpos: ", self.mj_sim.data.qpos)
        # hexarotor_qpos_start = self.mj_sim.model.get_joint_qpos_addr("hexarotor_joint_name")[0]
        # self.mj_sim.data.qpos[hexarotor_qpos_start:hexarotor_qpos_start+3] = random_position
        # mujoco.mj_forward(self.mj_sim.model, self.mj_sim.data)
        return self._get_obs()  # return initial observation

    def render(self, mode='human'):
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
            self.viewer = None

    def seed(self, seed=None):
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]
    
    
    def _get_obs(self):
        latch_positions = [self._get_geom_position(f"latch{i}") for i in range(1, 7)]
        ee_pos = np.mean(latch_positions, axis=0)
        rel_pos = self.mj_sim.data.xpos[self.bolt_body_id] - ee_pos
        rel_att = self._calculate_orientation_difference(self.mj_sim.data.xquat[self.hexarotor_body_id], self.mj_sim.data.xquat[self.bolt_body_id])
        
        return np.concatenate([rel_pos, rel_att, self.mj_sim.data.qvel[:6]])

    def _get_reward(self, observation, reached):
        # Reward function
        rel_pos = observation[:3]
        rel_ori = observation[3:6]
        distance_to_bolt = np.linalg.norm(rel_pos)

        # Distance reward (more negative the farther the end effector is from the bolt)
        reward = -10*distance_to_bolt
        
        # Orientation reward
        orientation_reward = -abs(np.linalg.norm(rel_ori))  # Example calculation
        reward += orientation_reward
        
        if reached:
            reward += 10
        else:
            reward -= 10

        if distance_to_bolt < 2:
            reward += 10
        if distance_to_bolt < 1:
            reward += 50
        if distance_to_bolt < 0.5:
            reward += 100
        if distance_to_bolt < 0.1:
            reward += 1000
        # Successful latching reward
        if self._is_latched(observation):
            reward += 100000  # Large positive reward for latching

        # Penalty for excessive movement or force (optional)
        # reward -= np.sum(np.abs(self.sim.data.ctrl)) * penalty_factor
        # print("dist = ", distance_to_bolt)
        # print("ori dist = ", np.linalg.norm(rel_ori))
        # print("reward = ", reward)

        return reward


    def _is_done(self, observation, reached):
        # Implement logic to determine when an episode is finished
        # Example: reaching the bolt or exceeding a time limit
        if self._is_latched(observation):
            print("latched")
            return True  # Episode ends if successfully latched
        
        if self._get_reward(observation, reached) < -100:
            print("low reward")
            return True

        if self.current_step >= self.max_steps:
            print("timeout")
            return True  # Time limit condition

        return False
    
    def _get_geom_position(self, geom_name):
        geom_id = mujoco.mj_name2id(self.mj_sim.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        return self.mj_sim.data.geom_xpos[geom_id]

    def _is_latched(self, observation):
        # Determine if the end effector has successfully latched onto the bolt
        # This would involve checking if the distance and orientation to the bolt are within acceptable thresholds
        rel_pos = observation[:3]
        rel_ori = observation[3:6]
        distance_threshold = 0.05  # threshold (m)
        orientation_threshold = 0.1  # threshold (degrees)
        
        latched = np.linalg.norm(rel_pos) < distance_threshold and np.linalg.norm(rel_ori) < orientation_threshold
        if latched:
            print("successful latch!!!!!!!!")
            self.successful_latches += 1
        return latched

    def _calculate_orientation_difference(self, end_effector_quat, bolt_quat):
        # Create rotation objects from quaternions
        end_effector_rotation = R.from_quat(end_effector_quat)
        bolt_rotation = R.from_quat(bolt_quat)

        # Calculate the relative rotation from end_effector to bolt
        relative_rotation = bolt_rotation * end_effector_rotation.inv()

        # Convert to Euler angles (roll, pitch, yaw) in radians
        roll, pitch, yaw = relative_rotation.as_euler('xyz', degrees=False)

        # Return the differences in roll, pitch, and yaw
        return np.array([roll, pitch, yaw])



if __name__ == "__main__":

    train = False
    class ExtendedTensorboardCallback(BaseCallback):
        """
        Custom callback for plotting additional values in tensorboard.
        """
        def __init__(self, verbose=0):
            super().__init__(verbose)

        def _on_step(self) -> bool:
            # Log average reward
            average_reward = np.mean(self.training_env.get_attr('reward')[0])
            self.logger.record("reward", average_reward)

            # Increment and log successful latches if latch occurred during the step
            successful_latches = sum(self.training_env.get_attr('successful_latches'))
            self.logger.record("successful_latches", successful_latches)

            return True
        
    def create_environment():
        def _init():
            xml_file = f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco/envs/assets/hexarotor_bolt.xml'
            return HexarotorBoltEnv(xml_file=xml_file, train=train)
        return _init
    if train:
        # Step 1: Wrap your environment with make_vec_env for vectorized operations
        n_envs = 2
        env = make_vec_env(lambda: HexarotorBoltEnv(train=train), n_envs=n_envs)
        # Step 2: Instantiate the model with PPO and the vectorized environment
        model_path = f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco/rl/envs/ppo_hexarotor.zip'
        # model_path = f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco/rl/envs/sac_hexarotor.zip'
        if os.path.exists(model_path):  # Check if the model file exists
            print("Loading the last trained model...")
            model = PPO.load(model_path, env=env)  # Load the model
            # model = SAC.load(model_path, env=env)  # Load the model
        else:
            print("Creating a new model...")
            model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./logs/", ent_coef=0.05, clip_range=0.5)
            # model = SAC("MlpPolicy", env, verbose=1, tensorboard_log="./logs/")
        

        # Step 3: Train the model
        model.learn(total_timesteps=n_envs*2048, tb_log_name='first_run', log_interval=10, callback=ExtendedTensorboardCallback(), progress_bar=True)
        # Step 4: Evaluate the trained agent
        mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=1)
        print(f"Mean reward: {mean_reward} +/- {std_reward}")
        # Save the model
        model.save("ppo_hexarotor")
        # model.save("sac_hexarotor")

    else:
        # Load the model
        model = PPO.load("ppo_hexarotor")
        # model = SAC.load("sac_hexarotor")
    
    # Step 5: Test the trained agent
    test_env = HexarotorBoltEnv()  # Create a new instance for testing
    obs = test_env.reset()
    for _ in range(1000):
        action, _states = model.predict(obs, deterministic=True)
        # print("action pos = ", action[:3])
        # print("action ori = ", action[3:])
        obs, rewards, dones, info = test_env.step(action)
        print("reward = ", rewards)
        test_env.render()
        if dones:
            obs = test_env.reset()

    test_env.close()