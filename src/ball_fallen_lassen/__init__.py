from gymnasium.envs.registration import register

from .envs import BallDrop

register(
    id="ball_fallen_lassen/ball-drop-v0",
    entry_point="ball_fallen_lassen.envs:BallDrop",
)

__all__ = ["BallDrop"]