import gymnasium as gym
from gymnasium.spaces import Box
import numpy as np


class NormalizeObservation(gym.ObservationWrapper):
    """Skaliert Box-Observations linear auf das Intervall [0, 1].

    Formel: (obs - low) / (high - low)
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)

        # Prüfen, ob der Observation Space ein Box-Space ist
        if not isinstance(env.observation_space, Box):
            raise ValueError(
                f"NormalizeObservation unterstützt nur Box-Spaces, erhalten: {type(env.observation_space)}"
            )

        # Prüfen, ob die Schranken endlich sind
        if np.any(np.isneginf(env.observation_space.low)) or np.any(
            np.isposinf(env.observation_space.high)
        ):
            raise ValueError(
                "Für statische Min-Max-Normalisierung müssen alle Bounds endlich sein. "
                "Falls unbeschränkt: RunningMeanStd-Normalisierung (z. B. via SB3 VecNormalize) nutzen."
            )

        self.orig_low = env.observation_space.low.astype(np.float32)
        self.orig_high = env.observation_space.high.astype(np.float32)

        # Nulldivision absichern, falls high == low
        self.range = self.orig_high - self.orig_low
        self.range[self.range == 0] = 1.0

        # Wichtig: Den Observation Space des Wrappers auf [0, 1] updaten
        self.observation_space = Box(
            low=0.0,
            high=1.0,
            shape=env.observation_space.shape,
            dtype=np.float32,
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        # Min-Max Normalisierung auf [0, 1]
        norm_obs = (obs.astype(np.float32) - self.orig_low) / self.range
        # Clipping verhindert Rundungs-/Numerikfehler außerhalb von [0, 1]
        return np.clip(norm_obs, 0.0, 1.0)