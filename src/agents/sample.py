from table_tennis_rl.envs.table_tennis import TableTennisEnv
import gymnasium as gym
from gymnasium.wrappers import FlattenObservation
from gymnasium.utils.env_checker import check_env

# raw_env = gym.make(
#     "table_tennis_rl/TableTennis-v0"
# )  # Standard-Wrapper OrderEnforcing und PassiveEnvChecker

# # check_env(raw_env.unwrapped, skip_render_check=True)

# env = FlattenObservation(
#     raw_env
# )  # FlattenObservation verwandelt observation space von dictionary zu space

# check_env(env, skip_render_check=True)

# successful_count = 0
# episode_count = 10000

# for _ in range(episode_count):
#     observation, info = env.reset()
#     # print("Normierter Startzustand:", observation) # Falls man den Startzustand sehen möchte, kann man diese Zeile auskommentieren

#     done = False

#     while not done:
#         action = env.action_space.sample()
#         observation, reward, terminated, truncated, info = env.step(action)

#         if terminated or truncated:
#             if reward > 5:
#                 successful_count += 1
#             done = True

# env.close()

# print(f"Success rate: {successful_count / episode_count * 100}%")


env = FlattenObservation(TableTennisEnv(render_mode="video"))
for _ in range(10):
    observation, info = env.reset()
    done = False

    while not done:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            done = True
env.close()
