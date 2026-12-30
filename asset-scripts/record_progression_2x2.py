"""Erzeugt das 2x2-Vergleichsvideo über alle 4 Trainingsstufen aus den echten Git-Commits.
Als Teil der Dokumentation vollständig mit KI generiert und hinsichtlich der Simulation und Ergebnisse auf Korrektheit validiert.

Für die früheren Trainingsstufen (Training 1–3) wird die jeweilige historische
`TableTennisEnv`-Klasse unverändert direkt per `git show <commit>:src/table_tennis_rl/envs/table_tennis.py`
geladen (`mujoco_simulation.py` ist über alle vier Stufen byte-identisch).
Jede Episode läuft 1:1 über `FlattenObservation(EnvCls(render_mode="video"))`, `env.reset(seed=seed)`
und `env.step(action)` bis `terminated` – ohne eigene Physik- oder Adapter-Logik.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import subprocess
import types
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO, SAC
from table_tennis_rl.envs.table_tennis import TableTennisEnv as CurrentTableTennisEnv
from record_showcase import encode_mp4_and_gif, _load_font

SEEDS = [0, 1]
RECORD_FPS = 120
PLAYBACK_FPS = 60  # 0,5x-Zeitlupe
FREEZE_FRAMES = 20
MAX_EPISODE_FRAMES = 140  # Deckelt sehr lange Fehlschläge im 2x2-Raster optisch


def load_historical_env_class(commit_hash: str | None):
    if commit_hash is None:
        return CurrentTableTennisEnv

    source = subprocess.check_output(
        ["git", "show", f"{commit_hash}:src/table_tennis_rl/envs/table_tennis.py"],
        text=True,
    )
    module = types.ModuleType(f"table_tennis_rl.envs.table_tennis_{commit_hash}")
    module.__package__ = "table_tennis_rl.envs"
    exec(compile(source, f"git:{commit_hash}/table_tennis.py", "exec"), module.__dict__)
    return module.TableTennisEnv


def run_stage_episode(
    env_cls, algo_cls, ckpt_path: str, seed: int, hit_threshold: float
):
    raw_env = env_cls(render_mode="video")
    raw_env.metadata = {**raw_env.metadata, "render_fps": RECORD_FPS}
    env = FlattenObservation(raw_env)
    model = algo_cls.load(ckpt_path)

    try:
        obs, _ = env.reset(seed=seed)
        total_reward = 0.0
        last_reward = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            last_reward = float(reward)
            total_reward += last_reward
            done = terminated or truncated

        frames = list(raw_env.video_frames)
        raw_env.video_frames.clear()
        _, ball_vel, _ = raw_env.sim.get_ball_state()
        speed = float(np.linalg.norm(ball_vel))
        is_hit = last_reward >= hit_threshold
        return frames, is_hit, speed, total_reward
    finally:
        env.close()


def main() -> None:
    stages = [
        (
            "Training 1 · PPO (250k, Commit 2d28400)",
            "Statischer Start · 3D-Position",
            "2d28400",
            PPO,
            "checkpoints/training-1/train_250000_steps.zip",
            100.0,
            (56, 189, 248),
        ),
        (
            "Training 2 · PPO (3,04M, Commit 511f862)",
            "Zufallsstart · 3D-Position (>90 %)",
            "511f862",
            PPO,
            "checkpoints/training-2/train_3040000_steps.zip",
            100.0,
            (250, 204, 21),
        ),
        (
            "Training 3 · SAC (480k, Commit 8f5c7a9)",
            "13D-Action überfordert Exploration",
            "8f5c7a9",
            SAC,
            "checkpoints/training-3/train_480000_steps.zip",
            10.0,
            (248, 113, 113),
        ),
        (
            "Training 4 · SAC (1,065M, aktueller Stand)",
            "7D (Pos + Quaternion) · 100 % Treffer",
            None,
            SAC,
            "checkpoints/training-4/train_1065000_steps.zip",
            10.0,
            (52, 211, 153),
        ),
    ]

    env_classes = [load_historical_env_class(c[2]) for c in stages]
    pw, ph = 480, 360  # Original 4:3 Seitenverhältnis (640x480 -> 480x360)
    header_h = 42

    font_h1 = _load_font(13, bold=True)
    font_h2 = _load_font(11, bold=False)
    font_tag = _load_font(12, bold=True)

    grid_frames: list[np.ndarray] = []

    for seed in SEEDS:
        round_results = []
        for (title, sub, commit, algo, ckpt, thresh, accent), env_cls in zip(
            stages, env_classes
        ):
            frames, is_hit, spd, tot_r = run_stage_episode(
                env_cls, algo, ckpt, seed, thresh
            )
            if len(frames) > MAX_EPISODE_FRAMES:
                frames = frames[:MAX_EPISODE_FRAMES]
            n_live = len(frames)
            frames_ext = frames + [frames[-1]] * FREEZE_FRAMES
            print(
                f"Seed {seed} | {title}: {n_live} Frames, Treffer={is_hit}, "
                f"Speed={spd:.2f} m/s, Reward={tot_r:.2f}"
            )
            round_results.append((frames_ext, n_live, is_hit, spd, title, sub, accent))

        max_len = max(len(r[0]) for r in round_results)
        for t in range(max_len):
            canvas = Image.new("RGB", (pw * 2, (ph + header_h) * 2), (15, 23, 42))
            draw = ImageDraw.Draw(canvas)

            for idx, (frames_ext, n_live, is_hit, spd, title, sub, accent) in enumerate(
                round_results
            ):
                col = idx % 2
                row = idx // 2
                x0 = col * pw
                y0 = row * (ph + header_h)

                fi = min(t, len(frames_ext) - 1)
                panel = Image.fromarray(frames_ext[fi]).resize(
                    (pw, ph), Image.Resampling.LANCZOS
                )
                canvas.paste(panel, (x0, y0 + header_h))

                draw.rectangle(
                    [(x0, y0), (x0 + pw - 1, y0 + header_h - 1)], fill=(15, 23, 42)
                )
                draw.rectangle([(x0, y0), (x0 + 5, y0 + header_h - 1)], fill=accent)
                draw.text((x0 + 12, y0 + 5), title, font=font_h1, fill=(248, 250, 252))
                draw.text(
                    (x0 + 12, y0 + 23),
                    f"{sub} · seed={seed}",
                    font=font_h2,
                    fill=(148, 163, 184),
                )

                if fi >= n_live - 1:
                    if is_hit:
                        tag = f"✓ {spd:.1f} m/s"
                        bg, fg, border = (6, 78, 59), (236, 253, 245), (16, 185, 129)
                    else:
                        tag = "✗ vorbei"
                        bg, fg, border = (127, 29, 29), (254, 242, 242), (248, 113, 113)
                    tb = draw.textbbox((0, 0), tag, font=font_tag)
                    tw = tb[2] + 18
                    draw.rounded_rectangle(
                        [(x0 + pw - 10 - tw, y0 + 9), (x0 + pw - 10, y0 + 33)],
                        radius=6,
                        fill=bg,
                        outline=border,
                        width=1,
                    )
                    draw.text(
                        (x0 + pw - 10 - tw + 9, y0 + 13), tag, font=font_tag, fill=fg
                    )

                draw.rectangle(
                    [(x0, y0), (x0 + pw - 1, y0 + ph + header_h - 1)],
                    outline=(51, 65, 85),
                    width=1,
                )

            ai_note = "Echte Simulation · Videoskript KI-generiert (validiert)"
            nb = draw.textbbox((0, 0), ai_note, font=font_h2)
            draw.text(
                (canvas.width - (nb[2] - nb[0]) - 10, canvas.height - (nb[3] - nb[1]) - 6),
                ai_note,
                font=font_h2,
                fill=(226, 232, 240),
            )

            grid_frames.append(np.asarray(canvas))

    encode_mp4_and_gif(
        grid_frames,
        "assets/training_progression_2x2.mp4",
        "assets/training_progression_2x2.gif",
        fps_in=PLAYBACK_FPS,
        gif_fps=24,
        gif_width=840,
    )
    print(
        "Gespeichert: assets/training_progression_2x2.mp4 und assets/training_progression_2x2.gif"
    )


if __name__ == "__main__":
    main()
