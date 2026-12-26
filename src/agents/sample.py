from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from gymnasium.utils.env_checker import check_env

env = FlattenObservation(TableTennisEnv(render_mode="human"))
for _ in range(10):
    observation, info = env.reset()
    done = False

    while not done:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            done = True
env.close()
