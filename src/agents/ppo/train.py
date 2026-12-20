from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
from pathlib import Path
import re

raw_env = FlattenObservation(TableTennisEnv())
check_env(raw_env, warn=True)
raw_env.close()


def make_env():
    return FlattenObservation(TableTennisEnv())


env = make_vec_env(make_env, n_envs=1)

# Checkpoints, damit Training an letztem Vielfachen von 10.000 Steps weitermacht
checkpoint_dir = Path("./checkpoints/paddle-positioning-static-start")
checkpoints = list(checkpoint_dir.glob("train_*_steps.zip"))

# Falls es schon Checkoints gibt
if checkpoints:
    # Finde Checkpoint mit größtem Steps-Wert via RegEx
    latest = max(
        checkpoints,
        key=lambda p: int(re.search(r"_(\d+)_steps\.zip$", p.name).group(1)),
    )
    print(f"Setze Training fort von: {latest}")
    model = PPO.load(latest, env=env)
    reset_num_timesteps = False
else:
    # Sonst neu anfangen
    print("Kein Checkpoint gefunden – starte neues Training.")
    model = PPO("MlpPolicy", env, verbose=1)
    reset_num_timesteps = True

checkpoint_callback = CheckpointCallback(
    save_freq=10_000,
    save_path=str(checkpoint_dir),
    name_prefix="train",
)

model.learn(
    total_timesteps=500_000,
    callback=checkpoint_callback,
    reset_num_timesteps=reset_num_timesteps,  # Wenn Checkpoint vorhanden NICHT neu anfangen!!!
)

env.close()
