from gymnasium.envs.registration import register

from .envs import TableTennisEnv

register(
    id="table_tennis_rl/TableTennis-v0",
    entry_point="table_tennis_rl.envs:TableTennisEnv",
)

__all__ = ["TableTennisEnv"]
