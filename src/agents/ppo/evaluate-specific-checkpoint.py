from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


def make_env(render_mode=None):
    return FlattenObservation(TableTennisEnv(render_mode=render_mode))


env = make_vec_env(lambda: make_env(render_mode=None), n_envs=1)

model = PPO.load("checkpoints/training-2/train_1280000_steps", env=env)

success_count = 0

for _ in range(100):
    total_reward = 0
    observation = env.reset()
    done = False

    while not done:
        action, _states = model.predict(observation, deterministic=True)
        observation, reward, dones, infos = env.step(action)
        total_reward += reward
        done = dones[0]
    if total_reward > 100:
        success_count += 1
print(f"Erfolgreiche Versuche: { success_count} / 100")
env.close()
