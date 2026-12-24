import os

os.environ.setdefault("OMP_NUM_THREADS", "1")


from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from pathlib import Path
import re


def make_env():
    return FlattenObservation(TableTennisEnv())


# Das soll nur im Hauptprozess laufen, nicht bei den 6 einzelnen Environments (import aber nötig wegen make_env()-Funktion)
if __name__ == "__main__":
    raw_env = FlattenObservation(TableTennisEnv())
    check_env(raw_env, warn=True)
    raw_env.close()

    n_envs = 6
    env = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)

    # Checkpoints, damit Training an letztem Checkpoint weitermacht
    checkpoint_dir = Path("./checkpoints/training-4")
    checkpoints = list(checkpoint_dir.glob("train_*_steps.zip"))

    # Falls es schon Checkpoints gibt
    if checkpoints:
        # Finde Checkpoint mit größtem Steps-Wert via RegEx (nur einmal parsen)
        latest_steps, latest = max(
            (int(re.search(r"_(\d+)_steps\.zip$", p.name).group(1)), p)
            for p in checkpoints
        )
        replay_buffer_path = (
            checkpoint_dir / f"train_replay_buffer_{latest_steps}_steps.pkl"
        )
        if not replay_buffer_path.exists():
            raise FileNotFoundError(
                f"Replay Buffer nicht gefunden: {replay_buffer_path}"
            )

        print(f"Setze Training fort von: {latest}")
        model = SAC.load(latest, env=env)
        print(f"Lade Replay Buffer: {replay_buffer_path}")
        model.load_replay_buffer(replay_buffer_path)
        reset_num_timesteps = False
    else:
        # Sonst neu anfangen
        print("Kein Checkpoint gefunden – starte neues Training.")
        model = SAC(
            "MlpPolicy",
            env,
            buffer_size=200_000,
            gradient_steps=n_envs,
            verbose=1,
        )
        reset_num_timesteps = True

    checkpoint_callback = CheckpointCallback(
        save_freq=2_500,  # Daher Speichern tatsächlich erst bei 6 * 2_500 = 15_000 Steps
        save_path=str(checkpoint_dir),
        name_prefix="train",
        save_replay_buffer=True,
    )

    model.learn(
        total_timesteps=10_000_000,
        callback=checkpoint_callback,
        reset_num_timesteps=reset_num_timesteps,  # Wenn Checkpoint vorhanden NICHT neu anfangen!!!
        log_interval=50,  # Nur alle 50 Episoden loggen
    )

    env.close()
