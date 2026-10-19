from ball_fallen_lassen.envs.ball_drop import BallDrop
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize


def make_env():
    return FlattenObservation(BallDrop(render_mode="human"))


env = make_vec_env(make_env, n_envs=1)

env = VecNormalize.load("vec_normalize.pkl", env)

env.training = False
env.norm_reward = False

model = PPO.load("ppo_ball_drop", env=env)

successful_count = 0

episode_count = 0
target_episodes = 100

obs = env.reset()
while episode_count < target_episodes:
    # deterministic=True wählt die beste Aktion statt Sampling
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, dones, info = env.step(action)

    if dones[0]:
        episode_count += 1
        if reward[0] > 0:
            successful_count += 1

env.close()
print(f"Success rate: {successful_count/target_episodes * 100}%")
