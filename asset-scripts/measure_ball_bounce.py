"""Misst die Ball-Rücksprunghöhen bei 30 cm, 50 cm und 100 cm Fallhöhe direkt in MuJoCo.
Als Teil der Dokumentation vollständig mit KI generiert und hinsichtlich der Simulation und Ergebnisse auf Korrektheit validiert.

Vergleicht den aktuellen Simulationsstandard (Vakuum, ohne Luftwiderstand) mit einer
zugeschalteten quadratischen Luftwiderstandskraft F_drag = -0.5 * rho * Cd * A * ||v|| * v.
"""

import math
import mujoco
import numpy as np
from table_tennis_rl.envs.mujoco_simulation import mujocoSimulation

TABLE_Z = 0.76
BALL_RADIUS = 0.02
AIR_DENSITY = 1.225  # kg/m^3 (ISA, 15 °C, Meereshöhe)
DRAG_COEFF_SPHERE = 0.47  # Standardwert für glatte Kugel
FRONTAL_AREA = math.pi * BALL_RADIUS**2
DRAG_FACTOR = 0.5 * AIR_DENSITY * DRAG_COEFF_SPHERE * FRONTAL_AREA


def measure_bounce(drop_height_m: float, with_air_drag: bool) -> float:
    sim = mujocoSimulation()
    sim.reset()
    # Fallhöhe gemessen von der Ball-Unterseite bis zur Tischplatte
    sim.set_ball_state(
        (0.5, 0.0, TABLE_Z + BALL_RADIUS + drop_height_m), (0, 0, 0), (0, 0, 0)
    )
    # Schläger aus dem Weg stellen
    sim.set_paddle_state((2.5, 0.0, 1.5), (0, 0, 0), (1, 0, 0, 0), (0, 0, 0))

    bounced = False
    max_rebound_m = 0.0

    for _ in range(40_000):  # max. 2,0 s bei dt = 0,05 ms
        _, vel, _ = sim.get_ball_state()
        if with_air_drag:
            speed = float(np.linalg.norm(vel))
            sim.data.xfrc_applied[sim.ball_body_id, :3] = -DRAG_FACTOR * speed * vel
        else:
            sim.data.xfrc_applied[sim.ball_body_id, :3] = 0.0

        mujoco.mj_step(sim.model, sim.data)
        sim._update_ball_contacts()

        if not bounced and sim.get_ball_contacts(reset=True)["own_table"]:
            bounced = True
        if bounced:
            pos_after, vel_after, _ = sim.get_ball_state()
            height_bottom = pos_after[2] - BALL_RADIUS - TABLE_Z
            if height_bottom > max_rebound_m:
                max_rebound_m = height_bottom
            elif vel_after[2] < 0.0 and max_rebound_m > 0.01:
                break

    sim.close()
    return max_rebound_m


def main() -> None:
    print(
        f"drag_factor = {DRAG_FACTOR:.6f} kg/m (rho={AIR_DENSITY}, Cd={DRAG_COEFF_SPHERE}, r={BALL_RADIUS} m)"
    )
    print("-" * 62)
    print(
        f"{'Fallhöhe':>8} | {'MuJoCo Vakuum':>14} | {'MuJoCo + Luft':>14} | {'Differenz':>11}"
    )
    print("-" * 62)
    for h_m in (0.30, 0.50, 1.00):
        h_vac = measure_bounce(h_m, with_air_drag=False)
        h_air = measure_bounce(h_m, with_air_drag=True)
        print(
            f"{h_m*100:6.0f} cm | {h_vac*100:12.2f} cm | {h_air*100:12.2f} cm | {(h_air - h_vac)*100:+8.2f} cm"
        )


if __name__ == "__main__":
    main()
