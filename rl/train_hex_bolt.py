from stable_baselines3 import PPO  # or SAC, TD3
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

# Assuming your environment class is HexarotorEnv
env = HexarotorEnv()
# Wrap it if necessary
env = DummyVecEnv([lambda: env])

# Check the environment
check_env(env)

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100000)
