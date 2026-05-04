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
        self.last_action = []
        # self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)

        self.viewer = None
        self.current_step = 0
        self.max_steps = 350

        # Tensorboard logs
        self.reward = 0
        self.successful_latches = 0

    def step(self, action):
        self.last_action = action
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
        # random_position = np.array([np.random.uniform(10, 12.8), np.random.uniform(-1, 1), np.random.uniform(3, 5)])
        # self.mj_sim.data.xpos[self.hexarotor_body_id, :] = random_position
        # self.mj_sim.data.qpos[:3] = random_position
        # print("random poooooooooooooosition: ", random_position)
        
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
        bolt_pos = self.mj_sim.data.xpos[self.bolt_body_id] #+ np.random.normal(0, 0.1, self.mj_sim.data.xpos[self.bolt_body_id].shape)
        rel_pos = bolt_pos - ee_pos
        rel_att = self._calculate_orientation_difference(self.mj_sim.data.xquat[self.hexarotor_body_id], self.mj_sim.data.xquat[self.bolt_body_id])
        ee_force, _ = misc.get_total_forces_and_torques_bolt_latching(self.mj_sim.data, self.mj_sim.model)
        return np.concatenate([rel_pos, rel_att, self.mj_sim.data.qvel[:6], ee_force])

    def _get_reward(self, observation, reached):
        # Reward function
        rel_pos = observation[:3]
        rel_ori = observation[3:6]
        distance_to_bolt = np.linalg.norm(rel_pos)

        # Distance reward (more negative the farther the end effector is from the bolt)
        reward = -10*distance_to_bolt
        
        # Orientation reward
        orientation_reward = -100*abs(np.linalg.norm(rel_ori))  # Example calculation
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
        # if distance_to_bolt < 0.1:
        #     reward += 1000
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
        rel_ori = observation[3:6]
        latch_positions = [self._get_geom_position(f"latch{i}") for i in range(1, 7)]
        ee_pos = np.mean(latch_positions, axis=0)
        bolt_pos = self.mj_sim.data.xpos[self.bolt_body_id]
        rel_pos = bolt_pos - ee_pos
        distance_threshold = 0.05  # threshold (m)
        orientation_threshold = 0.1  # threshold (degrees)
        
        # latched = np.linalg.norm(rel_pos) < distance_threshold and np.linalg.norm(rel_ori) < orientation_threshold
        latched = np.linalg.norm(rel_pos) < distance_threshold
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


class SaveOnBestTrainingRewardCallback(BaseCallback):
    """
    Callback for saving a model every N steps, if it is the best model based on the average reward.
    """
    def __init__(self, check_freq, save_path, verbose=1):
        super(SaveOnBestTrainingRewardCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.save_path = save_path
        self.best_mean_reward = -np.inf

    def _on_step(self) -> bool:
        # Check if it's time to save based on frequency
        if self.n_calls % self.check_freq == 0:
            # Retrieve reward from all environments
            rewards = self.training_env.get_attr('reward')
            # Calculate the average reward across all parallel environments
            mean_reward = np.mean([np.mean(r) for r in rewards])
            # Check if the new average reward is better than the best one we've seen
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                self.model.save(self.save_path)
                if self.verbose > 0:
                    print(f"Saving new best model with mean reward {mean_reward} at {self.n_calls} steps")
        return True


if __name__ == "__main__":

    train = True
    class ExtendedTensorboardCallback(BaseCallback):
        """
        Custom callback for logging extensive metrics to TensorBoard, with controlled frequency.
        """
        def __init__(self, check_freq, log_dir, verbose=0):
            super(ExtendedTensorboardCallback, self).__init__(verbose)
            self.check_freq = check_freq
            self.log_dir = log_dir
            self.episode_rewards = []
            self.episode_lengths = []
            self.total_rewards = 0
            self.episode_lengths = 0
            self.episode_count = 0

        def _on_step(self) -> bool:
            # Accumulate rewards and track episode lengths
            self.total_rewards += np.sum(self.locals['rewards'])
            self.episode_lengths += np.sum(self.locals['dones'])
            # Only log every 'check_freq' calls
            if self.n_calls % self.check_freq == 0:
                if self.episode_lengths > 0:
                    average_reward = self.total_rewards / self.episode_lengths
                    self.logger.record('reward/mean_episode_reward', average_reward)
                    self.logger.record('environment/mean_episode_length', self.episode_lengths / self.episode_count)
                    self.total_rewards = 0
                    self.episode_lengths = 0
                if np.any(self.locals['dones']):
                    self.episode_count += np.sum(self.locals['dones'])
                actions = self.training_env.get_attr('last_action', None)
                if actions is not None:
                    self.logger.record('actions/mean_action_value', np.mean(actions))
                    self.logger.record('actions/std_action_value', np.std(actions))
                # Ensure all logs are written to TensorBoard
                self.logger.dump(self.num_timesteps)
                if 'info' in self.locals and self.locals['info']:
                    info_keys = self.locals['info'][0].keys()  # Assuming info is not empty and uniform across steps
                    for key in info_keys:
                        values = [info[key] for info in self.locals['info'] if key in info]
                        if values:
                            self.logger.record(f'info/{key}', np.mean(values))
                if hasattr(self.model, 'log_interval') and self.n_calls % self.model.log_interval == 0:
                    # Example: Log learning rate, if applicable
                    if hasattr(self.model, 'lr_schedule'):
                        self.logger.record('algorithm/learning_rate', self.model.lr_schedule(self.num_timesteps))
                    # Other potential logs could include entropy, value loss, etc.
                    if hasattr(self.model, 'entropy_loss'):
                        self.logger.record('algorithm/entropy_loss', self.model.entropy_loss)
                    if hasattr(self.model, 'value_loss'):
                        self.logger.record('algorithm/value_loss', self.model.value_loss)
            return True

        def _on_rollout_end(self):
            # This can be used to log end of rollout specific metrics
            self.logger.dump(self.num_timesteps)
        
    def create_environment():
        def _init():
            xml_file = f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco/envs/assets/hexarotor_bolt.xml'
            return HexarotorBoltEnv(xml_file=xml_file, train=train)
        return _init
    if train:
        # Step 1: Wrap your environment with make_vec_env for vectorized operations
        n_envs = 64*2
        env = make_vec_env(lambda: HexarotorBoltEnv(train=train), n_envs=n_envs)
        # Step 2: Instantiate the model with PPO and the vectorized environment
        model_path = f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco/rl/envs/ppo_hexarotor_force.zip'
        # model_path = f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco/rl/envs/sac_hexarotor.zip'
        if os.path.exists(model_path):  # Check if the model file exists
            print("Loading the last trained model...")
            model = PPO.load(model_path, env=env)  # Load the model
            # model = SAC.load(model_path, env=env)  # Load the model
        else:
            print("Creating a new model...")
            model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./logs/", ent_coef=0.1, clip_range=0.5)
            # model = SAC("MlpPolicy", env, verbose=1, tensorboard_log="./logs/")
        
        # Initialize callback for periodic saving
        save_callback = SaveOnBestTrainingRewardCallback(check_freq=1000, save_path=f'/home/{getpass.getuser()}/workspace/aerial_manipulation_mujoco/rl/policies/noise/best_while_training')
        tensorboard_callback = ExtendedTensorboardCallback(check_freq=1, log_dir="./logs/")
        # Step 3: Train the model
        model.learn(total_timesteps=n_envs*2048, tb_log_name='force_obs', log_interval=10, callback=[save_callback, tensorboard_callback], progress_bar=True)
        # Step 4: Evaluate the trained agent
        mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=1)
        print(f"Mean reward: {mean_reward} +/- {std_reward}")
        # Save the model
        model.save("ppo_hexarotor_force")
        # model.save("sac_hexarotor")

    else:
        # Load the model
        model = PPO.load("ppo_hexarotor_force")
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