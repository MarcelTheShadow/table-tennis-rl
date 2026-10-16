from ball_fallen_lassen.envs.ball_drop import BallDrop
from gymnasium.wrappers import FlattenObservation, NormalizeObservation

raw_env = BallDrop()
env = NormalizeObservation(FlattenObservation(raw_env), epsilon=1e-8) # FlattenObservation verwandelt observation space von dictionary zu space und NormalizeObservation normalisiert die Werte auf einen Bereich von 0 bis 1 (Standardisierung, kann überlaufen)

successfull_count = 0
total_episodes = 10000
remaining_episodes = total_episodes

while remaining_episodes > 0:
    observation, info = env.reset()
    # print("Normierter Startzustand:", observation) # Falls man den Startzustand sehen möchte, kann man diese Zeile auskommentieren

    done = False

    while not done:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            remaining_episodes -= 1
            if reward > 0:
                successfull_count += 1
            done = True
            
    env.close()
print(f"Success rate: {successfull_count / total_episodes * 100}%")