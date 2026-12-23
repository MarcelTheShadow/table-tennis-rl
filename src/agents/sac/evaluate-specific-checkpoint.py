from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env


def make_env(render_mode=None):
    return FlattenObservation(TableTennisEnv(render_mode=render_mode))


env = make_vec_env(lambda: make_env(render_mode=None), n_envs=1)

try:
    model = SAC.load("checkpoints/training-3/train_30000_steps", env=env)

    success_count = 0
    rewards = []

    for _ in range(100):
        total_reward = 0.0
        observation = env.reset()
        done = False

        while not done:
            action, _states = model.predict(observation, deterministic=True)
            observation, reward, dones, infos = env.step(action)
            total_reward += float(reward[0])
            done = bool(dones[0])

        rewards.append(total_reward)
        # In training-3 gibt gegnerische Platte +10 (+ Speed/Spin), erster Ballkontakt +1
        if total_reward > 10:
            success_count += 1

    avg_reward = sum(rewards) / len(rewards)
    print(f"Erfolgreiche Versuche: {success_count} / 100")
    print(f"Durchschnittlicher Reward: {avg_reward:.2f}")
finally:
    env.close()
