# Table Tennis RL 🏓

Reinforcement-Learning-Umgebung und Agenten-Training für Tischtennis in einer physikalisch kalibrierten **3D-MuJoCo-Simulation** auf Basis von **Gymnasium** und **Stable-Baselines3** (`PPO` & `SAC`).

> **Hinweis:** Diese `README.md` bietet den kompakten Überblick inklusive Videos und Ausführungsbefehlen. Eine ausführlichere technische Ausarbeitung (mit Gleichungen, Tabellen und Hintergründen) befindet sich in der Word-Projektdokumentation `docs/Projektdokumentation_Table_Tennis_RL.docx` *(lokal erzeugbar über `asset-scripts/build_documentation.py`)*.

![SAC Training 4 Showcase](assets/hero_training4_showcase.gif)

*Finaler SAC-Agent (`training-4`, `1.065.000` Steps, `0,5×`-Zeitlupe, `seed=0..3` – auch als [MP4-Datei](assets/hero_training4_showcase.mp4) verfügbar).*

## Projektziel

Ziel dieses Projekts ist die Entwicklung einer physikalisch kalibrierten 3D-Tischtennissimulation auf Basis von MuJoCo und Gymnasium sowie das Training eines autonomen Agenten mit Stable-Baselines3. Der Agent soll einen aus variablen Startpositionen fallenden beziehungsweise aufspringenden Ball **regelkonform, zuverlässig und druckvoll** über das Netz auf die gegnerische Tischhälfte schlagen:

* **Physikalisch plausible Kontakt- und Flugdynamik:** Tisch nach ITTF-Maßen inklusive Netz, 40-mm-Ball (`2,7 g`) und mehrschichtigem Schläger (`179 g`) mit abgestimmtem Rücksprungverhalten.
* **Kontinuierliche Schlägerführung (6 DoF):** Steuerung von Zielposition im Raum und Schlägerorientierung über Einheits-Quaternionen.
* **Regelkonformes Verhalten ohne „Reward Hacking“:** Genau ein Kontakt mit dem Schlägerblatt bei höchstens einem Aufsprung auf der eigenen Hälfte – ohne Grifftreffer, Mehrfachkontakte oder Übergreifen über das Netz.
* **Reproduzierbarkeit & Beobachtbarkeit:** Deterministische Auswertung auf festen Test-Seeds, Checkpoints inklusive Replay Buffer sowie vom Training entkoppeltes Rendering.

> **Vorversuch (`ball-fallen-lassen`):** Auf dem separaten Branch `ball-fallen-lassen` liegt ein minimalistischer 2D-Prototyp (`BallDrop`, `matplotlib`, `PPO` + `VecNormalize`), bei dem ein scheibenförmiger Agent lediglich unter einen herabfallenden Punkt fahren musste. Er diente ausschließlich zum Kennenlernen von Gymnasium und Stable-Baselines3 (inkl. Grundstruktur einer eigenen Umgebung und Normierung der Eingaben auf `[-1, 1]`).

## Technologien & Architektur

| Komponente | Technologie | Rolle im Projekt |
| :--- | :--- | :--- |
| **Physik-Engine** | [MuJoCo](https://mujoco.org/) | Dreidimensionale Starrkörper- und Kontaktphysik sowie integrierter Echtzeit-Viewer |
| **RL-Schnittstelle** | [Gymnasium](https://gymnasium.farama.org/) | Standardisierte Schnittstelle (`table_tennis_rl/TableTennis-v0`) zwischen Agent und Simulationsumgebung |
| **RL-Algorithmen** | [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) | Training und Evaluation der Agenten mit Proximal Policy Optimization (`PPO`) und Soft Actor-Critic (`SAC`) |
| **Numerik** | NumPy | Vektor- und Quaternionen-Berechnungen sowie Normierung der Zustandsdaten |
| **Video-Export** | mediapy | Speichern der gerenderten Einzelbilder als Videodatei (`60 FPS`) |
| **Projektverwaltung** | Python 3.12 / Hatchling | Paketstruktur und Verwaltung der Projektabhängigkeiten (`pyproject.toml`) |

### Zusammenspiel von Agent, Gymnasium und MuJoCo

![Systemarchitektur und Regelkreis von Table Tennis RL](docs/figures/architecture_diagram.png)

In jedem Entscheidungsschritt (`30 Hz`) wählt der Agent auf Basis der aktuellen Observation eine normierte Aktion, die das Gymnasium Environment (`table_tennis.py`) als Zielposition und Zielrotation an `mujoco_simulation.py` übergibt. Ein dort implementierter **PD-Regler** (Proportional-Differential-Regler) berechnet daraus kontinuierlich Kräfte (begrenzt auf `20 N` / `8 m/s`) und Drehmomente (begrenzt auf `0,5 Nm` / `20 rad/s`): Der **Proportionalanteil** beschleunigt den Schläger abhängig vom Abstand zur Zielpose, während der **Differentialanteil** Überschwingen über die aktuelle Geschwindigkeit dämpft – statt ihn unphysikalisch zu teleportieren.

Während eines einzigen Gymnasium-Entscheidungsschritts durchläuft MuJoCo rund `667` Physik-Teilschritte (`timestep = 0.00005 s`, `20 kHz` gegen Durchtunneln). Unabhängig davon löst der Newton-Solver (bis zu `50` Iterationen) innerhalb jedes Teilschritts die Kontaktbedingungen. Das optionale Rendering (`60 FPS` Video oder Echtzeit-Viewer) ist vollständig vom `30-Hz`-Takt entkoppelt.

### Simulationsszene & Physikmodell

![MuJoCo Szenen- und Schläger-Übersicht](assets/scene_overview.png)

* **Tisch, Netz & Ball:** Offizielle ITTF-Maße (`2,74 × 1,525 m` Spielfläche auf `0,76 m` Höhe, Netzhöhe `15,25 cm`) sowie ein 40-mm-Ball (`2,7 g`).
* **Kalibrierte Ballphysik:** Das Kontaktpaar zwischen Ball und Platte ist sinnvoll abgestimmt: Im MuJoCo-Vakuum springt der Ball aus `30 cm` Fallhöhe auf **`25,68 cm`** zurück; mit zugeschaltetem Luftwiderstand ([asset-scripts/measure_ball_bounce.py](asset-scripts/measure_ball_bounce.py)) sinkt der Wert um rund `1,9 cm` auf **`23,8 cm`** und liegt damit nah am ITTF-Richtwert (`~23 cm`). Auf isolierten Luftwiderstand wurde im Training bewusst verzichtet, da er ohne den gekoppelten Magnus-Effekt ein unvollständiges Flugverhalten erzeugen würde.
* **Mehrschichtiger Schläger:** Vier Kollisionsgeometrien (`179 g` gesamt) – Holzblatt, beidseitige Gummibeläge (hohe Reibung für Spin-Übertragung) und Holzgriff als eigene Kontaktklasse zur Bestrafung unsauberer Grifftreffer.

## Iterative Trainings-Schritte

Die Entwicklung des Agenten erfolgte in vier aufeinander aufbauenden Experimenten (`checkpoints/training-1` bis `checkpoints/training-4`). Nach jedem Lauf wurden Schwachstellen in den jeweiligen `erkenntnisse.txt`-Dateien festgehalten und gezielt in der nächsten Iteration adressiert.

![2x2 Vergleich aller vier Trainingsstufen](assets/training_progression_2x2.gif)

*`2×2`-Vergleich über Training 1–4 (`0,5×`-Zeitlupe, `seed=0..1` – auch als [MP4-Datei](assets/training_progression_2x2.mp4) verfügbar).*

![Lernkurven-Vergleich Training 2 vs. Training 3 vs. Training 4](assets/training_comparison_chart.png)

### Übersicht der vier Trainingsstufen

| Stufe | Algorithmus | Startpose | Obs | Action | Umfang (bester Checkpoint) | Kernaussage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Training 1** | `PPO` (1 Kern) | Statisch | `12D` | `3D` | `300k` *(best: `260k`)* | Machbarkeitsnachweis aus fester Startpose |
| **Training 2** | `PPO` (1 Kern) | Zufällig | `12D` | `3D` | `3,04M` *(best: `2,75M`)* | **> 90 %** Treffer, aber lange Dauer & Nachfolgen übers Netz |
| **Training 3** | `SAC` (6 Kerne) | Zufällig | `22D` | `13D` | `480k` *(abgebrochen)* | **0 %** Treffer – `13D` überfordert Exploration |
| **Training 4** | `SAC` (6 Kerne) | Zufällig | `19D` | `7D` | `1,50M` *(best: `1,065M`)* | **90 %** bei `450k`; **100 %** (`100/100` Test-Seeds) bei `1,065M` |

### Training 1 – Statischer Start (`PPO`, `300k` Steps)
Ball und Schläger starteten an festen Positionen bei senkrecht ausgerichtetem Schlägerblatt (`3D`-Action). Das Grundsystem funktionierte rasch, doch fehlten noch zufällige Startpositionen, eine Griffstrafe sowie eine scharfe Strafe für *jeden* weiteren Schlägerkontakt. Zudem erwies sich die Spielfeldgrenzen-Terminierung (`out_of_bounds`) als potenzieller Fehlanreiz gegen schnelle Schläge.

### Training 2 – Zufällige Startpositionen (`PPO`, `3,04M` Steps)
Einführung zufälliger Startbereiche für Ball und Schläger, Aktivierung der Griffstrafe, Entfernung von `out_of_bounds` und Verschärfung der Strafe für jeden zusätzlichen Schlägerkontakt. Der Agent erreichte **über 90 % Trefferquote**, zeigte aber drei Grenzen: geringe Effizienz auf einem einzelnen Prozessorkern, begrenzte Schlaghärte/Rotation durch das starre Blatt sowie häufiges Nachfolgen über die Netzlinie.

### Training 3 – Gescheiterter Vollausbau mit `SAC` (`480k` Steps, abgebrochen)
Umstellung auf **SAC** (nutzt einen Replay Buffer für bis zu `200.000` vergangene Übergänge und lernt mehrfach aus älteren Erfahrungen) kombiniert mit **Parallelisierung auf 6 Prozessorkernen**. Gleichzeitig wurden sämtliche Freiheitsgrade auf einmal freigeschaltet (`22D`-Observation, `13D`-Action inkl. Ziel-Geschwindigkeit und Ziel-Winkelgeschwindigkeit), die Belohnungsskala durch `10` geteilt sowie Speed-/Spin-Bonus und Netzübertritt-Strafe ergänzt. Bis `480k` Steps fand der Agent jedoch keine konsistente Strategie (`0 %` Treffer), weshalb der Lauf abgebrochen wurde.

### Training 4 – Reduzierter Aktionsraum (`SAC`, `1,50M` Steps)
Da die zusätzlichen Vorgaben für die lineare Zielgeschwindigkeit und die Ziel-Winkelgeschwindigkeit bei `30 Hz` vermutlich redundant erschienen, wurde der Aktionsraum auf **`7D`** (Zielposition + Rotation) reduziert und die Schläger-Winkelgeschwindigkeit aus der Observation entfernt (`19D`).
* Bereits nach **`450.000` Steps** erreicht SAC **`90 %`** Trefferquote (~6× weniger Steps als PPO in Training 2).
* Der beste Checkpoint **`train_1065000_steps.zip`** erzielt auf `100` festen Test-Seeds **`100 / 100` gültige Treffer (`100 %`)** bei **`0` Doppeltreffern** und **`0` Grifftreffern**, mit Ø **`11,86 m/s`** Aufprallgeschwindigkeit und Ø **`102,4 rad/s`** Ballrotation (ebenfalls `100 %` erreicht `train_1485000_steps.zip`).

## Projektstruktur

```text
table-tennis-rl/
├── asset-scripts/                          # Skripte für Videos, Diagramme, Messungen & Word-Doku
├── assets/                                 # Gerenderte Videos, GIFs und Diagramme für die README
├── checkpoints/
│   ├── training-1/                         # PPO (statischer Start, bis 300k Steps) + erkenntnisse.txt
│   ├── training-2/                         # PPO (zufälliger Start, bis 3,04M Steps) + erkenntnisse.txt
│   ├── training-3/                         # SAC (13D-Versuch, bis 480k Steps) + erkenntnisse.txt
│   └── training-4/                         # SAC (7D-Final, bis 1,50M Steps) + erkenntnisse.txt
├── docs/                                   # Ablageort für Word-Dokumentation
│   └── figures/                            # Zusätzliche Abbildungen für die Word-Dokumentation
├── src/
│   ├── agents/
│   │   ├── ppo/                            # PPO-Training, Checkpoint-Vergleich & Evaluation
│   │   ├── sac/                            # Mehrkern-SAC-Training (inkl. Replay-Buffer-Resume) & Evaluation
│   │   └── sample.py                       # Zufällige Aktionen testen
│   └── table_tennis_rl/
│       ├── __init__.py                     # Registrierung von "table_tennis_rl/TableTennis-v0"
│       └── envs/
│           ├── mujoco_simulation.py        # MuJoCo-XML-Szene, Kontaktlogik, PD-Regler & Viewer/Renderer
│           └── table_tennis.py             # Gymnasium-Environment (Spaces, Normierung, Reset, Step, Reward)
└── pyproject.toml                          # Paketdefinition & Abhängigkeiten (Hatchling)
```

## Installation & Ausführung

### 1. Umgebung einrichten

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Trainiertes Modell auswerten & ansehen (`SAC` & `PPO`)

> **Wichtig zum Laden der Trainingsstufen:** Da sich Observations-, Aktions- und Reward-Räume zwischen den Stufen geändert haben, muss zum Auswerten oder Ansehen von `training-1` bis `training-3` vorher auf den zugehörigen Git-Commit gewechselt werden (`git checkout 2d28400` für Training 1, `511f862` für Training 2, `8f5c7a9` für Training 3; Training 4 läuft direkt auf dem aktuellen Stand `main`). Für das Rendering muss im betreffenden Skript zusätzlich eventuell der Checkpoint-Pfad angepasst werden. Außerdem ist **nicht immer der letzte Checkpoint der beste**: Die besten Modelle sind `train_260000_steps` für Training 1, `train_2750000_steps` für Training 2 und `train_1065000_steps` für Training 4.

Quantitative Auswertung über `100` Episoden (der gewünschte Checkpoint-Pfad kann oben in der jeweiligen Datei angepasst werden; `evaluate-specific-checkpoint.py` für SAC gibt zusätzlich Griff-/Doppeltreffer, Ø Ballgeschwindigkeit und Ø Spin auf `100` festen Test-Seeds aus):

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
python3 asset-scripts/build_documentation.py      # Word-Projektdokumentation (docs/Projektdokumentation_Table_Tennis_RL.docx)
python3 asset-scripts/generate_doc_figures.py     # Architektur-Diagramm & Bewegungssequenz (4 Einzelbilder, docs/figures/)
python3 asset-scripts/measure_ball_bounce.py      # Ball-Rücksprung in MuJoCo: Vakuum vs. Luftwiderstand (30/50/100 cm)
python3 asset-scripts/plot_learning_curves.py     # Lernkurven-Vergleich von Training 2, 3 und 4 (30 feste Test-Seeds)
python3 asset-scripts/record_progression_2x2.py   # Visueller Vergleich über Training 1–4 aus den Original-Commits
python3 asset-scripts/record_showcase.py          # Showcase-Video (Training 4)
python3 asset-scripts/render_scene_overview.py    # Zweigeteilte MuJoCo-Szenen- und Schläger-Übersicht
```

**Anmerkung**: Die in `asset-scripts/` hinterlegten Skripte zur Generierung der Bild- und Video-Dateien in `assets/` und `docs/figures/` wurden vollständig mit KI erzeugt und hinsichtlich korrekter Verwendung der Tischtennis-Umgebung und der Agenten sowie der Richtigkeit angegebener Fakten validiert. 

<br>

> Die aktuelle Konfiguration von `TableTennisEnv` (`19D`-Observation, `7D`-Action) entspricht **Training 4** (`main`, bester Checkpoint: `train_1065000_steps`); zusätzlich sind in `src/table_tennis_rl/envs/table_tennis.py` die maximal möglichen Observations- und Aktionsräume (`22D` / `13D` aus Training 3) als Kommentare dokumentiert. Zum Ausführen älterer Checkpoints muss auf den jeweiligen Git-Stand gewechselt werden: `2d28400` für Training 1 (bester Checkpoint: `train_260000_steps`), `511f862` für Training 2 (bester Checkpoint: `train_2750000_steps`) und `8f5c7a9` für Training 3 (abgebrochen).

## Verwendung von KI als Hilfsmittel

Im Rahmen dieses Projekts wurde Künstliche Intelligenz an geeigneten Stellen als Hilfsmittel eingesetzt. Zur Ideenfindung, Analyse, Konzeption, Problemdiagnose sowie zur Erstellung der Dokumentation kamen Large-Language-Model-Chatfenster (unter anderem Google Gemini, OpenAI ChatGPT und Anthropic Claude) sowie agentische Entwicklungswerkzeuge (unter anderem GitHub Copilot und Google Antigravity) zum Einsatz. Auf eine unkritische Übernahme von generiertem Code oder Dokumentationstexten wurde dabei konsequent verzichtet: Alle übernommenen Ergebnisse wurden zuvor vollständig nachvollzogen. Sowohl diese `README.md` als auch die Word-Projektdokumentation sowie sämtliche Skripte zum Erzeugen der Grafiken und Videos (mit Ausnahme der externen Abbildung 2-1 aus dem OpenAI-Tutorial „Spinning Up in Deep RL“) wurden vollständig mithilfe von KI erzeugt und anschließend inhaltlich geprüft und angepasst.

**Einzige Ausnahme:**
- Bei der Konfiguration der Rotationsphysik und des PD-Reglers wurde der entsprechende Code zwar ausführlich Zeile für Zeile dokumentiert und bestmöglich nachvollzogen; ein vertieftes fachliches Verständnis von Quaternionen sowie der Auslegung von Reglersystemen für eine abschließende kritische Einordnung fehlt jedoch und hätte den Rahmen dieses Projekts deutlich überschritten.

