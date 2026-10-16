from ball_fallen_lassen.envs.ball_drop import BallDrop

env = BallDrop()

successfull_count = 0
total_episodes = 10000
remaining_episodes = total_episodes

while remaining_episodes > 0:
    observation, info = env.reset()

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