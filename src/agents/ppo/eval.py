from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


def make_env(render_mode=None):
    return FlattenObservation(TableTennisEnv(render_mode=render_mode))


env = make_vec_env(make_env, n_envs=1)

model = PPO.load(
    "checkpoints/paddle-positioning-static-start/train_120000_steps", env=env
)

# successful_count = 0

# episode_count = 0
# target_episodes = 100

# obs = env.reset()
# while episode_count < target_episodes:
#     # deterministic=True wählt die beste Aktion statt Sampling
#     action, _states = model.predict(obs, deterministic=True)
#     obs, reward, dones, info = env.step(action)

#     if dones[0]:
#         episode_count += 1
#         if reward[0] > 9:
#             successful_count += 1

# env.close()
# print(f"Success rate: {successful_count/target_episodes * 100}%")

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
