from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


def make_env(render_mode=None):
    return FlattenObservation(TableTennisEnv(render_mode=render_mode))


env = make_vec_env(make_env, n_envs=1)

model = PPO.load(
    "checkpoints/paddle-positioning-static-start/train_190000_steps", env=env
)

env = make_vec_env(lambda: make_env(render_mode="human"), n_envs=1)


for _ in range(10):
    total_reward = 0
    observation = env.reset()
    done = False

    while not done:
        action, _states = model.predict(observation, deterministic=True)
        observation, reward, dones, infos = env.step(action)
        total_reward += reward
        done = dones[0]
    print(total_reward)
env.close()
