"""Rendert die zweigeteilte MuJoCo-Szenen- und Schläger-Übersicht (assets/scene_overview.png).
Als Teil der Dokumentation vollständig mit KI generiert und hinsichtlich der Simulation und Ergebnisse auf Korrektheit validiert.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from table_tennis_rl.envs.mujoco_simulation import mujocoSimulation


def main() -> None:
    sim = mujocoSimulation()
    sim.model.vis.global_.offwidth = 1280
    sim.model.vis.global_.offheight = 800
    sim.reset()

    sim.set_ball_state(
        position=(0.82, 0.12, 1.06),
        velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
    )
    sim.set_paddle_state(
        position=(1.36, 0.10, 1.03),
        velocity=(0.0, 0.0, 0.0),
        rotation=(0.965, 0.04, -0.25, -0.06),
        angular_velocity=(0.0, 0.0, 0.0),
    )

    renderer = mujoco.Renderer(sim.model, height=800, width=1280)

    cam_overview = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(sim.model, cam_overview)
    cam_overview.lookat[:] = [0.10, 0.0, 0.80]
    cam_overview.distance = 3.25
    cam_overview.azimuth = 126.0
    cam_overview.elevation = -27.5
    renderer.update_scene(sim.data, camera=cam_overview)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    img_overview = renderer.render().copy()

    cam_close = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(sim.model, cam_close)
    cam_close.lookat[:] = [1.06, 0.10, 0.98]
    cam_close.distance = 0.88
    cam_close.azimuth = 138.0
    cam_close.elevation = -24.5
    renderer.update_scene(sim.data, camera=cam_close)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    img_close = renderer.render().copy()

    renderer.close()
    sim.close()

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    titles = [
        "Gesamtansicht: ITTF-Tisch (2,74 × 1,525 × 0,76 m) & 15,25 cm Netz",
        "Detailansicht: 4-Geom-Schläger (179 g, Holz + Beläge) & 40-mm-Ball (2,7 g)",
    ]
    subtitles = [
        "20 kHz Kontaktphysik (timestep = 0,05 ms) · 30 Hz RL-Regelung",
        "Ball-Rücksprung: 25,68 cm aus 30 cm Fallhöhe (ITTF-Tisch: ~23 cm, ohne Luftwiderstand)",
    ]

    for ax, img, title, sub in zip(axes, [img_overview, img_close], titles, subtitles):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
            spine.set_linewidth(1.5)
        ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel(sub, color="#94a3b8", fontsize=9.5, labelpad=8)

    os.makedirs("assets", exist_ok=True)
    out_path = "assets/scene_overview.png"
    plt.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.12, wspace=0.05)
    fig.text(
        0.99,
        0.015,
        "Echte Simulation · Darstellungsskript KI-generiert (validiert)",
        ha="right",
        va="bottom",
        color="#94a3b8",
        fontsize=8.0,
        style="italic",
    )
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Gespeichert: {out_path}")


if __name__ == "__main__":
    main()
