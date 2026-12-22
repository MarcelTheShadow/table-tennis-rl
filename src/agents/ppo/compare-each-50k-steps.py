from pathlib import Path
from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


def make_env(render_mode=None):
    return FlattenObservation(TableTennisEnv(render_mode=render_mode))


checkpoint_dir = Path("checkpoints/training-2")
episodes_per_checkpoint = 10

env = make_vec_env(lambda: make_env(render_mode=None), n_envs=1)

try:
    for steps in range(50_000, 1_200_001, 50_000):
        checkpoint_path = checkpoint_dir / f"train_{steps}_steps.zip"
        if not checkpoint_path.exists():
            print(f"{steps:,} Steps: Datei nicht gefunden, übersprungen ===")
            continue

        model = PPO.load(checkpoint_path, env=env)
        success_count = 0

        for episode in range(1, episodes_per_checkpoint + 1):
            total_reward = 0.0
            observation = env.reset()
            done = False

            while not done:
                action, _states = model.predict(observation, deterministic=True)
                observation, reward, dones, infos = env.step(action)
                total_reward += float(reward[0])
                done = bool(dones[0])

            if total_reward > 100:
                success_count += 1

        print(f"{steps:,}: {success_count} / {episodes_per_checkpoint}")
finally:
    env.close()
