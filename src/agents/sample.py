from ball_fallen_lassen.envs.ball_drop import BallDrop
from gymnasium.wrappers import FlattenObservation

raw_env = BallDrop()
env = FlattenObservation(
    raw_env
)  # FlattenObservation verwandelt observation space von dictionary zu space und NormalizeObservation normalisiert die Werte

successful_count = 0
episode_count = 10000

for _ in range(episode_count):
    observation, info = env.reset()
    # print("Normierter Startzustand:", observation) # Falls man den Startzustand sehen möchte, kann man diese Zeile auskommentieren

    done = False

    while not done:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            if reward > 5:
                successful_count += 1
            done = True

env.close()

print(f"Success rate: {successful_count / episode_count * 100}%")

env = FlattenObservation(BallDrop(render_mode="human"))
for _ in range(10):
    observation, info = env.reset()
    done = False

    while not done:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            done = True
env.close()
