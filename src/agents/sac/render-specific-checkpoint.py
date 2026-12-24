from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env


def make_env(render_mode=None):
    return FlattenObservation(TableTennisEnv(render_mode=render_mode))


env = make_vec_env(lambda: make_env(render_mode="human"), n_envs=1)

try:
    model = SAC.load("checkpoints/training-4/train_1065000_steps", env=env)

    for episode in range(1, 11):
        total_reward = 0.0
        observation = env.reset()
        done = False

        while not done:
            action, _states = model.predict(observation, deterministic=True)
            observation, reward, dones, infos = env.step(action)
            total_reward += float(reward[0])
            done = bool(dones[0])

        print(f"Episode {episode:2d}: {total_reward:.2f}")
finally:
    env.close()
