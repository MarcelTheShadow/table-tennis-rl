# Table Tennis RL 🏓

Reinforcement-Learning-Umgebung und Agenten-Training für Tischtennis in einer physikalisch kalibrierten **3D-MuJoCo-Simulation** auf Basis von **Gymnasium** und **Stable-Baselines3** (`PPO` & `SAC`).

![SAC Training 4 Showcase](assets/hero_training4_showcase.gif)

*Finaler SAC-Agent (`training-4`, Checkpoint `1.065.000` Steps) bei vier regulären Episoden (`env.reset(seed=0..3)`) über `TableTennisEnv(render_mode="video")` in `0,5×`-Zeitlupe ([asset-scripts/record_showcase.py](asset-scripts/record_showcase.py)) — [60-FPS-MP4-Video öffnen](assets/hero_training4_showcase.mp4).*

---

## Projektziel

Ziel dieses Projekts ist es, einem autonomen Agenten in einer realistischen 3D-Physiksimulation beizubringen, einen Tischtennisball aus variablen Positionen **regelkonform, zuverlässig und druckvoll** über das Netz auf die gegnerische Tischhälfte zu schlagen:

* **Physikalisch plausible Kontakt- und Flugdynamik:** Ein nach ITTF-Maßen modellierter Tischtennistisch inklusive Netz, 40-mm-Ball (`2,7 g`) und mehrschichtigem Schläger (`179 g`, Holzblatt, rote/schwarze Beläge und Holzgriff).
* **Kontinuierliche 6-DoF-Schlägerführung:** Steuerung der Zielposition im 3D-Raum sowie der 3D-Orientierung über Einheits-Quaternionen.
* **Regelkonformes Verhalten ohne „Reward Hacking“:** Genau ein erlaubter Schlägerblatt-Kontakt bei maximal einem Aufsprung auf der eigenen Hälfte – ohne Griff-Treffer, ohne Mehrfachkontakte (Nachführen/Jonglieren) und ohne Übergreifen über die gegnerische Tischhälfte.

> **Branch `ball-fallen-lassen`:** Auf dem separaten Branch `ball-fallen-lassen` befindet sich ein früher, minimalistischer `matplotlib`-Vorversuch (`BallDrop`), bei dem ein scheibenförmiger Agent in der Ebene (`MultiDiscrete`-Aktionen, `PPO` + `VecNormalize`) lediglich unter einen herabfallenden Punkt fahren musste. Dieser Prototyp diente ausschließlich zum ersten Kennenlernen von Gymnasium und Stable-Baselines3 vor der Entwicklung der eigentlichen 3D-MuJoCo-Umgebung `table-tennis-rl`.

---

## Technologien & Architektur

| Komponente | Technologie | Rolle im Projekt |
| :--- | :--- | :--- |
| **Physik-Engine** | [MuJoCo](https://mujoco.org/) | 3D-Starrkörper- und Kontaktphysik mit `0,05 ms` Zeitschritt (`20 kHz`, Newton-Solver) für präzise Kollisionen des kleinen Balls |
| **RL-Schnittstelle** | [Gymnasium](https://gymnasium.farama.org/) | Custom Environment `table_tennis_rl/TableTennis-v0` mit normierten `float32`-Observations- und Aktionsräumen (`[-1, 1]`) sowie `FlattenObservation` |
| **RL-Algorithmen** | [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) | On-Policy-Baseline mit **PPO** sowie sample-effizientes Off-Policy-Training mit **SAC**, `SubprocVecEnv`-Mehrkern-Parallelisierung und Checkpoint-/Replay-Buffer-Persistenz |
| **Numerik & Video** | NumPy & mediapy | Quaternionen-Mathematik, Vektornormierung und entkoppeltes Offscreen-Video-Rendering (`60 FPS`) |

### Zusammenspiel von Agent, Gymnasium und MuJoCo

```mermaid
flowchart LR
    Agent["RL-Agent (PPO / SAC)"] -->|"Action 30 Hz (normiert in [-1, 1])"| Env["TableTennisEnv (Gymnasium)"]
    Env -->|"Ziel-Position (m) & Quaternion"| Sim["mujocoSimulation (PD-Regler)"]
    Sim -->|"Kräfte (≤ 20 N) & Drehmomente (≤ 0,5 Nm)"| MJ["MuJoCo Physik (20 kHz Substeps)"]
    MJ -->|"Ball-Kontakte & 3D-Zustände"| Env
    Env -->|"Normierte Observation & Reward"| Agent
```

Pro `env.step()` (`30 Hz` Aktionsfrequenz) berechnet ein interner **PD-Regler** in `mujocoSimulation` über rund `667` MuJoCo-Substeps (`timestep = 0.00005 s`) kontinuierlich die nötigen Kräfte (inkl. Gravitationskompensation, begrenzt auf `20 N` bzw. `8 m/s`) und Drehmomente (über den Quaternion-Orientierungsfehler, begrenzt auf `0,5 Nm` bzw. `20 rad/s`). Das Rendering (`60 FPS` Video oder Echtzeit-Viewer `human`) läuft zeitlich entkoppelt von der Aktionsfrequenz und verursacht im reinen Trainingsbetrieb (`render_mode=None`) keinen merkbaren Overhead.

![MuJoCo Szenen- und Schläger-Übersicht](assets/scene_overview.png)

* **Tisch & Netz:** Offizielle ITTF-Maße (`2,74 × 1,525 m` Spielfläche auf `0,76 m` Höhe, Netzhöhe `15,25 cm`).
* **Kalibrierte Ballphysik:** Die Kontaktparameter (`solref`, `solimp`, `friction`) zwischen Ball und Platte ergeben im MuJoCo-Vakuum **`25,68 cm`** Rücksprung aus `30 cm` Fallhöhe. Mit zugeschaltetem Luftwiderstand ([asset-scripts/measure_ball_bounce.py](asset-scripts/measure_ball_bounce.py)) sinkt der Wert um rund `1,9 cm` auf **`23,8 cm`** – nah am offiziellen ITTF-Richtwert für Tischplatten (ca. `23 cm`, Toleranz `23–26 cm`). Luftwiderstand wurde im Training bewusst nicht isoliert ergänzt, da er ohne den gekoppelten Magnus-Effekt ein unvollständiges Flugverhalten erzeugen würde.
* **Mehrschichtiger Schläger:** Besteht aus vier separaten Kollisionsgeometrien – Holzblatt (`6 mm`, Reibung `0.3`), beidseitigen Gummibelägen (je `2 mm`, hohe Reibung `0.9` für Spin-Übertragung) und Holzgriff (`100 mm`, eigene Kontaktklasse zur Bestrafung unsauberer Grifftreffer).

---

## Iterative Trainings-Schritte

Die Entwicklung des Agenten erfolgte in vier aufeinander aufbauenden Experimenten (`checkpoints/training-1` bis `checkpoints/training-4`), bei denen nach jedem Lauf Schwachstellen analysiert und gezielt adressiert wurden.

![2x2 Vergleich aller vier Trainingsstufen](assets/training_progression_2x2.gif)

*Synchronisierter `2×2`-Vergleich aller vier Trainingsstufen (`0,5×`-Zeitlupe, `env.reset(seed=0..1)` direkt auf den historischen `TableTennisEnv`-Klassen aus Git via [asset-scripts/record_progression_2x2.py](asset-scripts/record_progression_2x2.py)) — [60-FPS-MP4-Video öffnen](assets/training_progression_2x2.mp4).*

![Lernkurven-Vergleich Training 2 vs. Training 3 vs. Training 4](assets/training_comparison_chart.png)

### Übersicht der vier Trainingsstufen

| Stufe | Algorithmus & Setup | Startpositionen | Observation | Action | Trainingsumfang (Bester Checkpoint) | Ergebnis & Kernbeobachtung |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Training 1** (`2d28400`) | `PPO` (1 CPU-Kern) | Statisch | `12D` (Ball- & Schläger-Pos/Vel) | `3D` (Zielposition, fixe Rotation) | `300k` Steps *(best: `260k`)* | Zuverlässiger Rückschlag aus fester Startpose (Proof of Concept) |
| **Training 2** (`511f862`) | `PPO` (1 CPU-Kern) | Zufällig | `12D` (Ball- & Schläger-Pos/Vel) | `3D` (Zielposition, fixe Rotation) | `3,04M` Steps *(best: `2,75M`)* | **> 90 %** Trefferquote, aber lange Trainingsdauer & starrer Schläger folgt Ball teils übers Netz |
| **Training 3** (`8f5c7a9`) | `SAC` (`SubprocVecEnv`, 6 Kerne) | Zufällig | `22D` (voller Zustand inkl. Spin & Winkelgeschw.) | `13D` (Pos, Vel, Quat, Winkelgeschw.) | `480k` Steps *(abgebrochen)* | **0 %** Plattentreffer – gleichzeitiger Sprung auf 13 Aktionsdimensionen überfordert Exploration |
| **Training 4** (`main`) | `SAC` (`SubprocVecEnv`, 6 Kerne) | Zufällig | `19D` (ohne Schläger-Winkelgeschw.) | `7D` (Zielposition + Quaternion) | `1,50M` Steps *(best: `1,065M`)* | **90 %** schon bei `450k` Steps, **100 %** (`100/100` Seeds) bei `1,065M` Steps mit Ø `11,9 m/s` |

---

### Training 1 – Proof of Concept mit statischem Start (`PPO`, `300k` Steps)
* **Setup:** Feste Startposition für Ball `(0.5, 0.25, 1.5)` und Schläger `(1.5, 0.0, 0.9)` bei senkrecht fixiertem Schlägerblatt. Der Agent steuert ausschließlich die 3D-Zielposition (`3D`-Action).
* **Reward:** `+100` für die gegnerische Platte, `+10` für den ersten Schlägerkontakt, `-10` bei zweitem Schlägerkontakt oder Verlassen der Raumgrenzen (`out_of_bounds`), sowie eine kleine Distanz-Strafe vor dem ersten Ballkontakt als Annäherungs-Shaping.
* **Erkenntnisse:** Das Grundsystem aus PD-Regler, Kontaktphysik und Reward-Shaping funktioniert; der Agent lernt rasch, den Ball auf die andere Seite zu spielen. Für ein allgemeines Verhalten fehlten jedoch zufällige Startpositionen, eine Strafe für Treffer mit dem Holzgriff sowie ein Schutz gegen mehrfaches Nachschlagen (`> 2` Kontakte). Zudem erwies sich die `out_of_bounds`-Terminierung als potenzieller Fehlanreiz gegen schnelle Schläge.

### Training 2 – Generalisierung auf zufällige Startpositionen (`PPO`, `3,04M` Steps)
* **Anpassungen:** Zufällige Startbereiche für Ball (`x ∈ [0.3, 1.3]`, `y ∈ [-0.7, 0.7]`, `z ∈ [1.4, 2.5]`) und Schläger (`x ∈ [1.62, 1.85]`, `y ∈ [-0.6, 0.6]`, `z ∈ [1.15, 1.5]`), Aktivierung der Griff-Strafe (`-10`), Abschaffung von `out_of_bounds` und Verschärfung der Strafe für *jeden* weiteren Schlägerkontakt auf `-100`.
* **Erkenntnisse:** Der PPO-Agent generalisiert erfolgreich und erreicht am Ende **über 90 % Trefferquote** auf zufälligen Spawns. Allerdings zeigten sich drei Grenzen:
  1. **Geringe Sample-Effizienz & Laufzeit:** Auf einem einzelnen CPU-Kern benötigte PPO über `3 Millionen` Steps für eine hohe Trefferquote.
  2. **Fehlende Schlägerrotation:** Mit starr senkrechtem Blatt sind Schlaghärte (`~7,5 m/s`) und Spin stark limitiert.
  3. **Nachfolgen übers Netz:** Nach dem Schlag schwang der Schläger dem Ball häufig über die Netzlinie (`x < 0`) hinterher (im `2×2`-Vergleich oben rechts gut erkennbar).

### Training 3 – Vollausbau mit `SAC` & 6 CPU-Kernen (`480k` Steps, abgebrochen)
* **Anpassungen:** Umstieg auf das Off-Policy-Verfahren **SAC** (`buffer_size = 200.000`, Replay-Buffer-Checkpointing) kombiniert mit **`SubprocVecEnv` auf 6 CPU-Kernen** (`gradient_steps = 6`). Gleichzeitig wurden *alle* Freiheitsgrade freigeschaltet (`22D`-Observation, `13D`-Action aus Zielposition, Zielgeschwindigkeit, Rotations-Quaternion und Ziel-Winkelgeschwindigkeit), die Reward-Skala durch `10` geteilt, ein Aufprall-Bonus für Ballgeschwindigkeit (`v / 15`) und Spin (`ω / 250`) ergänzt sowie das Übergreifen über die gegnerische Tischhälfte (`x < 0`) bestraft.
* **Erkenntnisse:** Während die Parallelisierung den Durchsatz deutlich steigerte, fand der Agent bis `480k` Steps keinerlei konsistente Schlagstrategie (`0 %` Plattentreffer) und sprang hektisch im Raum umher. Die gleichzeitige Vervierfachung des Aktionsraums von `3D` auf `13D` vergrößerte das Explorationsvolumen zu stark – insbesondere die zusätzlichen Zielgeschwindigkeiten waren bei `30 Hz` Aktionsfrequenz redundant zum PD-Positions-/Orientierungsregler.

### Training 4 – Durchbruch durch gezielte Aktionsraum-Reduktion (`SAC`, `1,50M` Steps)
* **Anpassungen:** Beibehaltung von `SAC`, `SubprocVecEnv(6)` und der erweiterten Reward-Struktur (inkl. Speed-/Spin-Bonus und Netzübertritt-Strafe), aber **Fokussierung des Aktionsraums auf `7D`**: 3D-Zielposition + 4D-Rotations-Quaternion (ohne redundante Ziel- und Winkelgeschwindigkeiten). In der `19D`-Observation blieben Position und Geschwindigkeit von Ball und Schläger sowie Schläger-Rotation und Ball-Spin erhalten.
* **Ergebnisse:**
  * **Hohe Sample-Effizienz:** Bereits nach **`450.000` Steps** erreicht SAC **`90 %`** Trefferquote (~6× weniger Steps als PPO in Training 2).
  * **Perfekte Zuverlässigkeit & hohes Tempo:** Der beste Checkpoint **`train_1065000_steps.zip`** erzielt auf `100` festen Zufalls-Seeds **`100 / 100` gültige Treffer (`100 %`)** bei **`0` Doppeltreffern** und **`0` Grifftreffern**, einer mittleren Aufprallgeschwindigkeit von **`11,86 m/s`** und **`102,4 rad/s`** Ballrotation (ebenfalls `100 %` erreicht `train_1485000_steps.zip`).
  * Der Agent nutzt aktiv die Schlägerneigung und bleibt nach dem Schlag sauber auf seiner eigenen Tischseite.

---

## Projektstruktur

```text
table-tennis-rl/
├── assets/                                 # Gerenderte Videos, GIFs und Diagramme für die Dokumentation
├── checkpoints/
│   ├── training-1/                         # PPO (statischer Start, bis 300k Steps) + erkenntnisse.txt
│   ├── training-2/                         # PPO (zufälliger Start, bis 3,04M Steps) + erkenntnisse.txt
│   ├── training-3/                         # SAC (13D-Action-Versuch, bis 480k Steps) + erkenntnisse.txt
│   └── training-4/                         # SAC (7D-Action Final, bis 1,50M Steps) + erkenntnisse.txt
├── asset-scripts/                                # Reproduzierbare Skripte zur Erzeugung aller README-Videos & Plots
├── src/
│   ├── table_tennis_rl/
│   │   ├── __init__.py                     # Registrierung von "table_tennis_rl/TableTennis-v0"
│   │   └── envs/
│   │       ├── mujoco_simulation.py        # MuJoCo-XML-Szene, Kontaktlogik, PD-Regler & Viewer/Renderer
│   │       └── table_tennis.py             # Gymnasium-Environment (Spaces, Normierung, Reset, Step, Reward)
│   └── agents/
│       ├── sample.py                       # Zufällige Aktionen testen / Video-Export prüfen
│       ├── ppo/                            # PPO-Training, Checkpoint-Vergleich & Live-Evaluation
│       └── sac/                            # Mehrkern-SAC-Training (inkl. Replay-Buffer-Resume) & Evaluation
└── pyproject.toml                          # Paketdefinition & Abhängigkeiten (Hatchling)
```

---

## Installation & Ausführung

### 1. Umgebung einrichten

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Trainiertes Modell auswerten & ansehen (`SAC` & `PPO`)

> **Wichtig zum Laden der Trainingsstufen:** Da sich Observations-, Aktions- und Reward-Räume zwischen den Stufen geändert haben, muss zum Auswerten oder Ansehen von `training-1` bis `training-3` vorher auf den zugehörigen Git-Commit gewechselt werden (`git checkout 2d28400` für Training 1, `511f862` für Training 2, `8f5c7a9` für Training 3; Training 4 läuft direkt auf dem aktuellen Stand `main`). Für das Rendering muss im betreffenden Skript zusätzlich eventuell der Checkpoint-Pfad angepasst werden. Außerdem ist **nicht immer der letzte Checkpoint der beste**: Die besten Modelle sind `train_260000_steps` für Training 1, `train_2750000_steps` für Training 2 und `train_1065000_steps` für Training 4.

Quantitative Auswertung über `100` Episoden (der gewünschte Checkpoint-Pfad kann oben in der jeweiligen Datei angepasst werden; `evaluate-specific-checkpoint.py` für SAC gibt zusätzlich Griff-/Doppeltreffer, Ø Ballgeschwindigkeit und Ø Spin auf `100` festen Zufalls-Seeds aus):

```bash
# SAC (training-4 auf main, bester Checkpoint: train_1065000_steps)
python3 src/agents/sac/evaluate-specific-checkpoint.py

# PPO (training-2 auf Commit 511f862, bester Checkpoint: train_2750000_steps)
python3 src/agents/ppo/evaluate-specific-checkpoint.py
```

Interaktive 3D-Echtzeitansicht im MuJoCo-Viewer (`render_mode="human"`):

```bash
# SAC (training-4 auf main, bester Checkpoint: train_1065000_steps)
python3 src/agents/sac/render-specific-checkpoint.py

# PPO (training-2 auf Commit 511f862, bester Checkpoint: train_2750000_steps)
python3 src/agents/ppo/render-specific-checkpoint.py
```

### 3. Training starten oder fortsetzen

Beide Trainingsskripte setzen automatisch am jeweils neuesten gespeicherten Checkpoint fort (SAC lädt zusätzlich den Replay Buffer):

```bash
# SAC-Training (Mehrkern via SubprocVecEnv)
python3 src/agents/sac/train.py

# PPO-Training (Single-Core-Baseline)
python3 src/agents/ppo/train.py
```

Verhalten bei zufälligen Eingaben testen:

```bash
python3 src/agents/sample.py
```

### 4. Videos, Diagramme & Dokumentation reproduzieren

Zunächst die optionalen Dokumentations-Abhängigkeiten installieren (`pip install -e ".[docs]"`). Sämtliche Medien in `assets/` und `docs/figures/` werden 1:1 über `TableTennisEnv` (bzw. für frühere Trainingsstufen direkt aus den jeweiligen Git-Commits) erzeugt:

```bash
python3 asset-scripts/record_showcase.py          # Hero-Showcase (Training 4, inkl. Reward-Assert gegen render_mode=None)
python3 asset-scripts/record_progression_2x2.py   # 2x2-Vergleich über Training 1–4 aus den Original-Commits
python3 asset-scripts/plot_learning_curves.py     # Live-Evaluation & Lernkurven-Plot auf 30 festen Seeds
python3 asset-scripts/render_scene_overview.py    # Zweigeteilte MuJoCo-Szenen- und Schläger-Übersicht
python3 asset-scripts/generate_doc_figures.py     # Architektur-Diagramm & 4-Frame-Sequenz (docs/figures/)
python3 asset-scripts/build_documentation.py      # Word-Projektdokumentation (docs/Projektdokumentation_Table_Tennis_RL.docx)
python3 asset-scripts/measure_ball_bounce.py      # Vergleich Ball-Rücksprung in MuJoCo: Vakuum vs. Luftwiderstand (30/50/100 cm)
```

**Anmerkung**: Die in `asset-scripts/` hinterlegten Skripte zur Generierung der Bild- und Video-Dateien in `assets/` und `docs/figures/` wurden vollständig mit KI erzeugt und hinsichtlich korrekter Verwendung der Tischtennis-Umgebung und der Agenten sowie der Richtigkeit angegebener Fakten validiert. 

<br>

> Die aktuelle Konfiguration von `TableTennisEnv` (`19D`-Observation, `7D`-Action) entspricht **Training 4** (`main`, bester Checkpoint: `train_1065000_steps`); zusätzlich sind in `src/table_tennis_rl/envs/table_tennis.py` die maximal möglichen Observations- und Aktionsräume (`22D` / `13D` aus Training 3) als Kommentare dokumentiert. Zum Ausführen älterer Checkpoints muss auf den jeweiligen Git-Stand gewechselt werden: `2d28400` für Training 1 (bester Checkpoint: `train_260000_steps`), `511f862` für Training 2 (bester Checkpoint: `train_2750000_steps`) und `8f5c7a9` für Training 3 (abgebrochen).

## Verwendung von KI als Hilfsmittel

Im Rahmen dieses Projekts wurde Künstliche Intelligenz an geeigneten Stellen als Hilfsmittel eingesetzt. Zur Ideenfindung, Analyse, Konzeption, Problemdiagnose sowie zur Erstellung der Dokumentation kamen Large-Language-Model-Chatfenster (unter anderem Google Gemini, OpenAI ChatGPT und Anthropic Claude) sowie agentische Entwicklungswerkzeuge (unter anderem GitHub Copilot und Google Antigravity) zum Einsatz. Auf eine unkritische Übernahme von generiertem Code oder Dokumentationstexten wurde dabei konsequent verzichtet: Alle übernommenen Ergebnisse wurden zuvor vollständig nachvollzogen. Sowohl diese `README.md` als auch die Word-Projektdokumentation sowie sämtliche Skripte zum Erzeugen der Grafiken und Videos (mit Ausnahme der externen Abbildung 2-1 aus dem OpenAI-Tutorial „Spinning Up in Deep RL“) wurden vollständig mithilfe von KI erzeugt und anschließend inhaltlich geprüft und angepasst.

**Einzige Ausnahme:**
- Bei der Konfiguration der Rotationsphysik und des PD-Reglers wurde der entsprechende Code zwar ausführlich Zeile für Zeile dokumentiert und bestmöglich nachvollzogen; ein vertieftes fachliches Verständnis von Quaternionen sowie der Auslegung von Reglersystemen für eine abschließende kritische Einordnung fehlt jedoch und hätte den Rahmen dieses Projekts deutlich überschritten.

