"""Erzeugt das Showcase-Video (MP4 + GIF) für Training 4 zu 100 % über TableTennisEnv.
Als Teil der Dokumentation vollständig mit KI generiert und hinsichtlich der Simulation und Ergebnisse auf Korrektheit validiert.

Garantien für 1:1-Originaltreue:
- Nutzt ausschließlich das produktive `FlattenObservation(TableTennisEnv(render_mode="video"))`.
- Alle Episoden starten unverändert über `env.reset(seed=seed)` und laufen über `env.step(action)`
  exakt bis `terminated` oder `truncated` (keine manuelle Physikschleife, kein Nachlauf nach Episode-Ende).
- `render_fps = 120` bei 60-FPS-Wiedergabe ergibt eine 0,5x-Zeitlupe; ein automatischer Assert prüft
  für jede Episode, dass der Gesamt-Reward identisch zu `render_mode=None` ist.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import SAC
from table_tennis_rl.envs.table_tennis import TableTennisEnv

CHECKPOINT_PATH = "checkpoints/training-4/train_1065000_steps.zip"
SEEDS = [0, 1, 2, 3]
RECORD_FPS = 120  # Aufnahme mit 120 FPS in TableTennisEnv
PLAYBACK_FPS = 60  # Wiedergabe mit 60 FPS -> exakte 0,5x-Zeitlupe
FREEZE_FRAMES = 24  # Letzten echten Frame 0,4 s stehen lassen (keine weitere Physik!)


def _load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def encode_mp4_and_gif(
    frames_rgb: list[np.ndarray],
    mp4_path: str,
    gif_path: str,
    fps_in: int = 60,
    gif_fps: int = 25,
    gif_width: int = 640,
) -> None:
    Path(mp4_path).parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames_rgb[0].shape
    cmd_mp4 = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps_in),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "21",
        "-preset",
        "slow",
        mp4_path,
    ]
    proc = subprocess.Popen(
        cmd_mp4,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    for frame in frames_rgb:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg-Fehler: {err}")

    vf = (
        f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,split[s0][s1];"
        f"[s0]palettegen=max_colors=192:stats_mode=diff[p];"
        f"[s1][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", mp4_path, "-vf", vf, "-loop", "0", gif_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    raw_video_env = TableTennisEnv(render_mode="video")
    raw_video_env.metadata = {**raw_video_env.metadata, "render_fps": RECORD_FPS}
    video_env = FlattenObservation(raw_video_env)

    verify_env = FlattenObservation(TableTennisEnv(render_mode=None))
    model = SAC.load(CHECKPOINT_PATH)

    font_title = _load_font(13, bold=True)
    font_sub = _load_font(12, bold=False)
    font_badge = _load_font(13, bold=True)

    all_frames: list[np.ndarray] = []

    try:
        for idx, seed in enumerate(SEEDS, start=1):
            # 1) Original-Durchlauf im Video-Modus
            obs, _ = video_env.reset(seed=seed)
            total_reward = 0.0
            last_step_reward = 0.0
            steps = 0
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = video_env.step(action)
                last_step_reward = float(reward)
                total_reward += last_step_reward
                steps += 1
                done = terminated or truncated

            episode_frames = list(raw_video_env.video_frames)
            raw_video_env.video_frames.clear()

            _, ball_vel, ball_ang_vel = raw_video_env.sim.get_ball_state()
            impact_speed = float(np.linalg.norm(ball_vel))
            impact_spin = float(np.linalg.norm(ball_ang_vel))
            hit_opponent = last_step_reward >= 10.0

            # 2) Referenz-Prüfung gegen render_mode=None mit identischem Seed
            obs_ref, _ = verify_env.reset(seed=seed)
            ref_reward = 0.0
            done_ref = False
            while not done_ref:
                act_ref, _ = model.predict(obs_ref, deterministic=True)
                obs_ref, r_ref, term_ref, trunc_ref, _ = verify_env.step(act_ref)
                ref_reward += float(r_ref)
                done_ref = term_ref or trunc_ref

            assert abs(total_reward - ref_reward) < 1e-6, (
                f"Abweichung zwischen Video- und Headless-Lauf bei Seed {seed}: "
                f"{total_reward} != {ref_reward}"
            )
            print(
                f"Seed {seed} ({idx}/{len(SEEDS)}): {steps} Steps, {len(episode_frames)} Frames, "
                f"Reward={total_reward:.4f} (exakt identisch zu render_mode=None), "
                f"Speed={impact_speed:.2f} m/s, Spin={impact_spin:.1f} rad/s"
            )

            # Letzten echten Frame kurz einfrieren, damit der Aufprallpunkt gut erkennbar ist
            frames_with_freeze = episode_frames + [episode_frames[-1]] * FREEZE_FRAMES
            n_live = len(episode_frames)

            for f_idx, frame in enumerate(frames_with_freeze):
                img = Image.fromarray(frame).convert("RGBA")
                overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                w, _ = img.size

                t1 = f"Training 4 · SAC (1.065.000 Steps) · Episode {idx}/{len(SEEDS)}"
                t2 = f"env.reset(seed={seed}) · 0,5× Zeitlupe ({ steps } Steps)"
                b1 = draw.textbbox((0, 0), t1, font=font_title)
                b2 = draw.textbbox((0, 0), t2, font=font_sub)
                bw = max(b1[2], b2[2]) + 22
                draw.rounded_rectangle(
                    [(10, 10), (10 + bw, 54)],
                    radius=8,
                    fill=(15, 23, 42, 210),
                    outline=(51, 65, 85, 235),
                    width=1,
                )
                draw.text((21, 15), t1, font=font_title, fill=(248, 250, 252, 255))
                draw.text((21, 33), t2, font=font_sub, fill=(148, 163, 184, 255))

                # Ergebnis-Badge auf dem echten Endframe (+ Freeze) einblenden
                if hit_opponent and f_idx >= n_live - 1:
                    badge = f"✓ {impact_speed:.1f} m/s · {impact_spin:.0f} rad/s · R={total_reward:.2f}"
                    bb = draw.textbbox((0, 0), badge, font=font_badge)
                    rw = bb[2] + 22
                    draw.rounded_rectangle(
                        [(w - 10 - rw, 12), (w - 10, 50)],
                        radius=8,
                        fill=(6, 78, 59, 230),
                        outline=(16, 185, 129, 255),
                        width=2,
                    )
                    draw.text(
                        (w - 10 - rw + 11, 23),
                        badge,
                        font=font_badge,
                        fill=(236, 253, 245, 255),
                    )

                ai_note = "Echte Simulation · Videoskript KI-generiert (validiert)"
                nb = draw.textbbox((0, 0), ai_note, font=font_sub)
                draw.text(
                    (w - (nb[2] - nb[0]) - 10, img.size[1] - (nb[3] - nb[1]) - 8),
                    ai_note,
                    font=font_sub,
                    fill=(226, 232, 240, 210),
                )

                all_frames.append(
                    np.asarray(Image.alpha_composite(img, overlay).convert("RGB"))
                )
    finally:
        video_env.close()
        verify_env.close()

    encode_mp4_and_gif(
        all_frames,
        "assets/hero_training4_showcase.mp4",
        "assets/hero_training4_showcase.gif",
        fps_in=PLAYBACK_FPS,
        gif_fps=25,
        gif_width=640,
    )
    print(
        "Gespeichert: assets/hero_training4_showcase.mp4 und assets/hero_training4_showcase.gif"
    )


if __name__ == "__main__":
    main()
