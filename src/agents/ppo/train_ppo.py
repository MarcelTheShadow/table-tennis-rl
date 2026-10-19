from ball_fallen_lassen.envs.ball_drop import BallDrop
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env

raw_env = FlattenObservation(BallDrop())
check_env(raw_env, warn=True)
raw_env.close()


def make_env():
    return FlattenObservation(BallDrop())


env = make_vec_env(make_env, n_envs=1)

model = PPO("MlpPolicy", env, verbose=1)

model.learn(total_timesteps=1_000_000)

model.save("ppo_ball_drop")
env.close()
