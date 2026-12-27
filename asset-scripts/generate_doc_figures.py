"""Erzeugt die zwei ergänzenden Grafiken für die Word-Projektdokumentation (docs/figures/).

1. docs/figures/architecture_diagram.png
   Blockschaltbild des Regelkreises (RL-Agent <-> TableTennisEnv <-> PD-Regler <-> MuJoCo-Physik)
   im selben dunklen Farbschema wie assets/scene_overview.png und assets/training_comparison_chart.png.

2. docs/figures/training4_sequence.png
   4-Frame-Bildsequenz (Filmstreifen) einer regulären Episode (env.reset(seed=0)) des finalen
   SAC-Agenten (checkpoints/training-4/train_1065000_steps.zip).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import SAC
from table_tennis_rl.envs.table_tennis import TableTennisEnv


BG_COLOR = "#0f172a"
PANEL_COLOR = "#1e293b"
BORDER_COLOR = "#334155"
TEXT_COLOR = "#f8fafc"
MUTED_COLOR = "#94a3b8"
ACCENT_GREEN = "#34d399"
ACCENT_BLUE = "#38bdf8"
ACCENT_AMBER = "#fbbf24"
ACCENT_INDIGO = "#818cf8"


def generate_architecture_diagram(out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=200)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        6.5,
        4.68,
        "Systemarchitektur & Regelkreis: Table Tennis RL",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT_COLOR,
    )
    ax.text(
        6.5,
        4.28,
        "Entkopplung von RL-Entscheidungsfrequenz (30 Hz), hochfrequenter Physiksimulation (20 kHz) und Offscreen-/Live-Rendering (60 FPS)",
        ha="center",
        va="center",
        fontsize=9.5,
        color=MUTED_COLOR,
    )

    boxes = [
        (0.45, 1.85, 2.55, 1.55, ACCENT_GREEN, "RL-Agent", "PPO / SAC\n(Stable-Baselines3)\nMlpPolicy", "30 Hz Takt"),
        (3.65, 1.85, 2.65, 1.55, ACCENT_BLUE, "Gymnasium Env", "TableTennisEnv\nFlattenObservation\n19D Obs · 7D Action", "Normiert in [-1, 1]"),
        (6.95, 1.85, 2.55, 1.55, ACCENT_INDIGO, "PD-Regler", "mujocoSimulation\nKraft ≤ 20 N\nMoment ≤ 0,5 Nm", "Quaternion-Fehler"),
        (10.15, 1.85, 2.40, 1.55, ACCENT_AMBER, "MuJoCo-Physik", "20 kHz Substeps\nΔt = 0,05 ms\nNewton-Solver", "~667 Substeps/Step"),
    ]

    for x, y, w, h, accent, title, body, badge in boxes:
        card = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=2.0,
            edgecolor=accent,
            facecolor=PANEL_COLOR,
        )
        ax.add_patch(card)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center", fontsize=11.5, fontweight="bold", color=TEXT_COLOR)
        ax.plot([x + 0.2, x + w - 0.2], [y + h - 0.50, y + h - 0.50], color=BORDER_COLOR, linewidth=1.0)
        ax.text(x + w / 2, y + 0.58, body, ha="center", va="center", fontsize=8.8, color="#e2e8f0", linespacing=1.4)
        pill = FancyBboxPatch(
            (x + 0.32, y - 0.22),
            w - 0.64,
            0.30,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=1.0,
            edgecolor=accent,
            facecolor=BG_COLOR,
        )
        ax.add_patch(pill)
        ax.text(x + w / 2, y - 0.07, badge, ha="center", va="center", fontsize=7.6, color=accent, fontweight="bold")

    # Vorwärtspfeile
    fwd_arrows = [
        (3.06, 2.62, 3.59, 2.62, "Action\n(7D)"),
        (6.36, 2.62, 6.89, 2.62, "Ziel-Pose\n(Pos, Quat)"),
        (9.56, 2.62, 10.09, 2.62, "F & τ\n(xfrc)"),
    ]
    for x1, y1, x2, y2, label in fwd_arrows:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=4",
            linewidth=2.0,
            color="#e2e8f0",
        )
        ax.add_patch(arr)
        ax.text((x1 + x2) / 2, y1 + 0.42, label, ha="center", va="center", fontsize=7.6, color=TEXT_COLOR, fontweight="bold")

    # Rückführung unten: MuJoCo -> Gymnasium Env -> RL-Agent
    ax.plot([11.35, 11.35, 4.97, 4.97], [1.62, 0.90, 0.90, 1.62], color=ACCENT_AMBER, linewidth=1.8, linestyle="--")
    arr_back_env = FancyArrowPatch(
        (4.97, 1.00),
        (4.97, 1.63),
        arrowstyle="-|>,head_length=6,head_width=4",
        linewidth=1.8,
        color=ACCENT_AMBER,
    )
    ax.add_patch(arr_back_env)
    ax.text(
        7.55,
        0.58,
        "Ball- & Schläger-Zustände (Pos, Vel, Quat, Spin)\n& Kontakt-Flags (Platte, Netz, Griff, Boden)",
        ha="center",
        va="center",
        fontsize=8.0,
        color=ACCENT_AMBER,
        linespacing=1.35,
    )

    ax.plot([4.35, 4.35, 1.72, 1.72], [1.62, 1.18, 1.18, 1.62], color=ACCENT_GREEN, linewidth=1.8)
    arr_back_agent = FancyArrowPatch(
        (1.72, 1.28),
        (1.72, 1.63),
        arrowstyle="-|>,head_length=6,head_width=4",
        linewidth=1.8,
        color=ACCENT_GREEN,
    )
    ax.add_patch(arr_back_agent)
    ax.text(
        3.03,
        0.95,
        "Observation (19D) & Reward",
        ha="center",
        va="center",
        fontsize=8.0,
        color=ACCENT_GREEN,
        fontweight="bold",
    )

    # Rendering-Box rechts unten (optional / entkoppelt)
    render_box = FancyBboxPatch(
        (10.05, 0.28),
        2.55,
        0.56,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.2,
        edgecolor=BORDER_COLOR,
        facecolor="#162032",
    )
    ax.add_patch(render_box)
    ax.text(
        11.32,
        0.56,
        "Rendering (optional, 60 FPS)\nrender_mode = None | video | human",
        ha="center",
        va="center",
        fontsize=7.2,
        color=MUTED_COLOR,
        linespacing=1.3,
    )
    ax.plot([12.15, 12.15], [1.62, 0.88], color=BORDER_COLOR, linewidth=1.2, linestyle=":")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Gespeichert: {out_path}")


def generate_training4_sequence(out_path: str) -> None:
    checkpoint_path = "checkpoints/training-4/train_1065000_steps"
    env = FlattenObservation(TableTennisEnv(render_mode=None))
    raw_env = env.unwrapped
    raw_env.sim.model.vis.global_.offwidth = 960
    raw_env.sim.model.vis.global_.offheight = 640

    renderer = mujoco.Renderer(raw_env.sim.model, height=540, width=820)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(raw_env.sim.model, cam)
    cam.lookat[:] = [0.15, 0.0, 0.92]
    cam.distance = 3.20
    cam.azimuth = 122.0
    cam.elevation = -23.0

    def capture():
        renderer.update_scene(raw_env.sim.data, camera=cam)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return renderer.render().copy()

    frames = []
    times = []
    paddle_hit_idx = None
    own_bounce_idx = None

    try:
        model = SAC.load(checkpoint_path)
        obs, _ = env.reset(seed=0)
        prev_paddle_hits = 0
        prev_own_hits = 0

        frames.append(capture())
        times.append(float(raw_env.sim.data.time))

        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            frames.append(capture())
            times.append(float(raw_env.sim.data.time))

            if own_bounce_idx is None and raw_env.hits_own_table > prev_own_hits:
                own_bounce_idx = len(frames) - 1
                prev_own_hits = raw_env.hits_own_table
            if paddle_hit_idx is None and raw_env.hits_paddle > prev_paddle_hits:
                paddle_hit_idx = len(frames) - 1
                prev_paddle_hits = raw_env.hits_paddle

        _, ball_vel, ball_ang_vel = raw_env.sim.get_ball_state()
        hit_speed = float(np.linalg.norm(ball_vel))
        hit_spin = float(np.linalg.norm(ball_ang_vel))
    finally:
        renderer.close()
        env.close()

    n = len(frames)
    i1 = own_bounce_idx if own_bounce_idx is not None else max(1, n // 4)
    i2 = paddle_hit_idx if paddle_hit_idx is not None else max(i1 + 1, n // 2)
    i3 = n - 1
    chosen = [0, i1, i2, i3]
    phase2_title = (
        f"2. Aufsprung eigene Hälfte (t = {times[chosen[1]]:.2f} s)\nSchläger in Annäherung"
        if own_bounce_idx is not None
        else f"2. Annäherung (t = {times[chosen[1]]:.2f} s)\nSchläger richtet sich zum Ball aus"
    )
    labels = [
        f"1. Startphase (t = {times[chosen[0]]:.2f} s)\nZufällige Startpositionen",
        phase2_title,
        f"3. Schlägerkontakt (t = {times[chosen[2]]:.2f} s)\nEinmaliger, sauberer Schlag",
        f"4. Treffer gegnerische Hälfte (t = {times[chosen[3]]:.2f} s)\n{hit_speed:.1f} m/s · {hit_spin:.0f} rad/s",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), dpi=180)
    fig.patch.set_facecolor(BG_COLOR)
    fig.suptitle(
        "Bewegungssequenz des finalen SAC-Agenten (Training 4 · train_1065000_steps · Seed 0)",
        color=TEXT_COLOR,
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )

    for ax, idx, label in zip(axes.flat, chosen, labels):
        ax.imshow(frames[idx])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER_COLOR)
            spine.set_linewidth(1.5)
        ax.set_title(label, color=TEXT_COLOR, fontsize=9.8, fontweight="bold", pad=8)

    plt.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.03, wspace=0.05, hspace=0.19)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Gespeichert: {out_path} (n={n}, chosen={chosen}, speed={hit_speed:.2f} m/s, spin={hit_spin:.1f} rad/s)")


if __name__ == "__main__":
    generate_architecture_diagram("docs/figures/architecture_diagram.png")
    generate_training4_sequence("docs/figures/training4_sequence.png")
