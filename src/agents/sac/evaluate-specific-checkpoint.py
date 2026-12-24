import numpy as np
from table_tennis_rl.envs.table_tennis import TableTennisEnv
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import SAC

checkpoint_path = "checkpoints/training-4/train_1065000_steps"
n_episodes = 100

# Direkt ohne make_vec_env: unterstützt reset(seed=...) und verhindert Auto-Reset
# vor dem Auslesen von Ball-Speed, Spin und Kontakt-Zählern am Episodenende.
env = FlattenObservation(TableTennisEnv(render_mode=None))

try:
    model = SAC.load(checkpoint_path)

    success_count = 0
    paddle_hit_count = 0
    double_hit_count = 0
    handle_hit_count = 0
    rewards = []
    speeds = []
    spins = []

    for seed in range(n_episodes):
        observation, _ = env.reset(seed=seed)
        total_reward = 0.0
        done = False

        while not done:
            action, _states = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            step_reward = float(reward)
            total_reward += step_reward
            done = terminated or truncated

        rewards.append(total_reward)

        raw_env = env.unwrapped
        if raw_env.hits_paddle >= 1:
            paddle_hit_count += 1
        if raw_env.hits_paddle >= 2:
            double_hit_count += 1
        if raw_env.last_paddle_handle_hit_time >= 0:
            handle_hit_count += 1

        # Gegnerische Platte getroffen (in training-3/4 gibt das +10 im letzten Step)
        if step_reward >= 10.0:
            success_count += 1
            _, ball_vel, ball_ang_vel = raw_env.sim.get_ball_state()
            speeds.append(float(np.linalg.norm(ball_vel)))
            spins.append(float(np.linalg.norm(ball_ang_vel)))

    avg_reward = sum(rewards) / n_episodes
    print(f"Checkpoint: {checkpoint_path} ({n_episodes} feste Seeds)")
    print(
        f"Erfolgreiche Versuche: {success_count} / {n_episodes} ({success_count / n_episodes * 100:.1f}%)"
    )
    print(f"Ballkontakte (Schläger): {paddle_hit_count} / {n_episodes}")
    print(f"Doppeltreffer: {double_hit_count} / {n_episodes}")
    print(f"Grifftreffer: {handle_hit_count} / {n_episodes}")
    print(f"Ø Reward: {avg_reward:.2f}")

    if speeds:
        print(
            f"Ø Speed (bei Treffer): {sum(speeds) / len(speeds):.2f} m/s (max {max(speeds):.2f} m/s)"
        )
        print(
            f"Ø Spin  (bei Treffer): {sum(spins) / len(spins):.1f} rad/s (max {max(spins):.1f} rad/s)"
        )
finally:
    env.close()
