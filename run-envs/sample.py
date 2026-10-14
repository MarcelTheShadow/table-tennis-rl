from ball_fallen_lassen.envs.ball_drop import BallDrop

env = BallDrop(render_mode="human")

observation, info = env.reset()

for _ in range(10):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break

env.close()