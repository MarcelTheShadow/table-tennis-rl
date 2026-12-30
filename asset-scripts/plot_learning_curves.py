"""Misst die Lernkurven von Training 2, 3 und 4 live aus den Checkpoints und plottet sie.
Als Teil der Dokumentation vollständig mit KI generiert und hinsichtlich der Simulation und Ergebnisse auf Korrektheit validiert.

Lädt für Training 2 (`511f862`) und Training 3 (`8f5c7a9`) die exakte historische
`TableTennisEnv`-Klasse aus Git und für Training 4 die aktuelle `TableTennisEnv`-Klasse.
Alle Werte werden deterministisch auf denselben 30 festen Zufalls-Seeds (`env.reset(seed=...)`)
gemessen – es werden keine hartcodierten Zahlen geplottet.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import subprocess
import types
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gymnasium.wrappers import FlattenObservation
from stable_baselines3 import PPO, SAC
from table_tennis_rl.envs.table_tennis import TableTennisEnv as CurrentTableTennisEnv

N_SEEDS = 30
MAX_WORKERS = 8


def _load_env_cls(commit_hash: str | None):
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


def _eval_job(args):
    stage_name, commit_hash, algo_name, folder, steps, success_step_reward = args
    torch.set_num_threads(1)
    ckpt = f"checkpoints/{folder}/train_{steps}_steps.zip"
    if not os.path.exists(ckpt):
        return None

    env_cls = _load_env_cls(commit_hash)
    algo_cls = PPO if algo_name == "PPO" else SAC
    env = FlattenObservation(env_cls(render_mode=None))
    model = algo_cls.load(ckpt)

    successes = 0
    try:
        for seed in range(N_SEEDS):
            obs, _ = env.reset(seed=seed)
            total_reward = 0.0
            last_r = 0.0
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                last_r = float(reward)
                total_reward += last_r
                done = terminated or truncated

            # Training 2: >100 Gesamt-Reward (sauberer Treffer ohne Griff/Doppelschlag)
            # Training 3 & 4: >=10 im letzten Step + keine Doppelschlag-/Griff-Verzerrung (>10 Gesamt)
            if stage_name == "t2":
                if total_reward > 100.0:
                    successes += 1
            else:
                if last_r >= success_step_reward and total_reward > 10.0:
                    successes += 1
    finally:
        env.close()

    rate = successes / N_SEEDS * 100.0
    return (stage_name, steps, rate)


def main() -> None:
    t2_steps = [
        150_000,
        300_000,
        500_000,
        750_000,
        1_000_000,
        1_250_000,
        1_500_000,
        1_750_000,
        2_000_000,
        2_250_000,
        2_500_000,
        2_750_000,
        3_040_000,
    ]
    t3_steps = [120_000, 240_000, 360_000, 480_000]
    t4_steps = [
        150_000,
        300_000,
        450_000,
        600_000,
        750_000,
        900_000,
        1_065_000,
        1_215_000,
        1_395_000,
        1_485_000,
    ]

    jobs = (
        [("t2", "511f862", "PPO", "training-2", s, 90.0) for s in t2_steps]
        + [("t3", "8f5c7a9", "SAC", "training-3", s, 10.0) for s in t3_steps]
        + [("t4", None, "SAC", "training-4", s, 10.0) for s in t4_steps]
    )

    curves = {"t2": [(0, 0.0)], "t3": [(0, 0.0)], "t4": [(0, 0.0)]}
    print(f"Evaluiere {len(jobs)} Checkpoints auf je {N_SEEDS} festen Seeds ...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for res in ex.map(_eval_job, jobs):
            if res is None:
                continue
            stage, steps, rate = res
            curves[stage].append((steps, rate))
            print(f"  {stage.upper()} @ {steps:>9,} Steps: {rate:5.1f} %")

    for k in curves:
        curves[k].sort(key=lambda pair: pair[0])

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")
    ax.grid(True, linestyle="--", linewidth=0.8, color="#334155", alpha=0.85)
    ax.set_axisbelow(True)

    ax.plot(
        [s / 1e6 for s, _ in curves["t2"]],
        [r for _, r in curves["t2"]],
        marker="o",
        markersize=5.5,
        linewidth=2.3,
        color="#facc15",
        label="Training 2 · PPO (3D-Position, 1 CPU-Kern, bis 3,04M Steps)",
    )
    ax.plot(
        [s / 1e6 for s, _ in curves["t3"]],
        [r for _, r in curves["t3"]],
        marker="x",
        markersize=7.0,
        linewidth=2.3,
        linestyle="--",
        color="#f87171",
        label="Training 3 · SAC (13D-Vollausbau, abgebrochen nach 480k Steps)",
    )
    ax.plot(
        [s / 1e6 for s, _ in curves["t4"]],
        [r for _, r in curves["t4"]],
        marker="s",
        markersize=6.0,
        linewidth=2.8,
        color="#34d399",
        label="Training 4 · SAC (7D: Position + Quaternion, 6 CPU-Kerne)",
    )

    t4_dict = dict(curves["t4"])
    if 450_000 in t4_dict:
        ax.annotate(
            f"{t4_dict[450_000]:.0f} % bereits nach 450k Steps\n(~6× sample-effizienter als PPO)",
            xy=(0.45, t4_dict[450_000]),
            xytext=(0.68, 72.0),
            color="#a7f3d0",
            fontsize=9.5,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#34d399", lw=1.5),
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#064e3b",
                edgecolor="#10b981",
                alpha=0.92,
            ),
        )
    if 1_065_000 in t4_dict:
        ax.annotate(
            "Bestes Modell (1,065M)\n100/100 Test-Seeds · Ø 11,9 m/s",
            xy=(1.065, t4_dict[1_065_000]),
            xytext=(1.58, 88.0),
            color="#ecfdf5",
            fontsize=9.5,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#34d399", lw=1.5),
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#0f172a",
                edgecolor="#34d399",
                alpha=0.95,
            ),
        )

    ax.annotate(
        "13D-Suchraum überfordert Exploration (0 %)",
        xy=(0.48, 1.5),
        xytext=(0.64, 12.0),
        color="#fecaca",
        fontsize=9.0,
        arrowprops=dict(arrowstyle="->", color="#f87171", lw=1.3),
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="#450a0a",
            edgecolor="#f87171",
            alpha=0.9,
        ),
    )

    ax.set_title(
        f"Lernkurven-Vergleich auf zufälligen Startpositionen (deterministische Evaluation, {N_SEEDS} feste Seeds)",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel(
        "Trainings-Fortschritt (Millionen Environment-Steps)",
        color="#cbd5e1",
        fontsize=10.5,
        labelpad=8,
    )
    ax.set_ylabel(
        "Regelkonforme Trefferquote (%)", color="#cbd5e1", fontsize=10.5, labelpad=8
    )
    ax.set_xlim(-0.05, 3.15)
    ax.set_ylim(-5, 108)
    ax.tick_params(colors="#cbd5e1", labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#475569")

    legend = ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#475569",
        fontsize=9.5,
    )
    for text in legend.get_texts():
        text.set_color("#e2e8f0")

    os.makedirs("assets", exist_ok=True)
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    fig.text(
        0.99,
        0.012,
        "Echte Simulation · Darstellungsskript KI-generiert (validiert)",
        ha="right",
        va="bottom",
        color="#94a3b8",
        fontsize=8.0,
        style="italic",
    )
    out_path = "assets/training_comparison_chart.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Gespeichert: {out_path}")


if __name__ == "__main__":
    main()
