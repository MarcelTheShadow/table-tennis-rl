from .mujoco_simulation import mujocoSimulation
import gymnasium as gym
import gymnasium.spaces as spaces
import numpy as np
import mediapy as media


class TableTennisEnv(gym.Env):
    metadata = {"render_modes": ["video", "human"], "render_fps": 60}

    def __init__(self, render_mode=None):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}. "
                f"Expected one of {self.metadata['render_modes']} or None."
            )
        self.render_mode = render_mode
        self.action_frequence = 30  # Unabhängig von medata render_fps = 60 oben; ggf. bei Training weiter zu konfigurieren

        # Paddle-Observation (pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, rot_w, rot_x, rot_y, rot_z, rot_vel_x, rot_vel_y, rot_vel_z)

        # (pos_x, pos_y, pos_z) = Position im 3D-Raum
        # (vel_x, vel_y, vel_z) = Geschwindigkeiten im 3D-Raum
        # (rot_w, rot_x, rot_y, rot_z) = Rotation im Format Quaternion
        # rot_vel_x, rot_vel_y, rot_vel_z = Winkelgeschwindigkeiten in die 3 Rotationsrichtungen

        # Maximale Geschwindigkeit 8m/s und Rotation 20 rad/s ist hardcoded

        # Eigentliche low- und high-Werte:
        # low=np.array([-4, -3, 0, -8, -8, -8, -1, -1, -1, -1, -20, -20, -20]),
        # high=np.array([4, 3, 4, 8, 8, 8, 1, 1, 1, 1, 20, 20, 20]),
        paddle_observation_space = spaces.Box(
            # Theoretisch möglich, aber wegen Komplexität aus training-3 rausgenommen:
            # Position (3) + Geschwindigkeit (3) + Rotation (4) + Rotationsgeschwindigkeit (3)
            # low=np.array([-1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
            # high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            # Position (3) + Geschwindigkeit (3) + Rotation (4)
            low=np.array([-1, -1, 0, -1, -1, -1, -1, -1, -1, -1]),
            high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            dtype=np.float32,
        )

        # Ball-Observation (pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, rot_vel_x, rot_vel_y, rot_vel_z)

        # Eigentliche low- und high-Werte:
        # low=np.array([-3, -2, 0, -30, -30, -30, -500, -500, -500]),
        # high=np.array([3, 2, 3, 30, 30, 30, 500, 500, 500]),

        # Maximale Geschwindigkeit 30m/s ==> Beim Experimentieren mit maximaler force in eine richtung kam ~15.36 m/s raus, dann noch Puffer für Kollision mit starkem Abprall und 30m/s scheint realistisch
        # Maximale Ballrotation 500 rad/s ==> Erscheint für Spin zunächst ausreichend, könnte noch erhöht werden, falls nötig
        ball_observation_space = spaces.Box(
            # Position (3) + Geschwindigkeit (3) + Rotationsgeschwindigkeit (3)
            low=np.array([-1, -1, 0, -1, -1, -1, -1, -1, -1]),
            high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1]),
            dtype=np.float32,
        )

        self.observation_space = spaces.Dict(
            {
                "ball": ball_observation_space,
                "paddle": paddle_observation_space,
            }
        )

        # Eigentliche low- und high-Werte:
        # low=np.array([-4, -3, 0, -8, -8, -8, -1, -1, -1, -1, -20, -20, -20]),
        # high=np.array([4, 3, 4, 8, 8, 8, 1, 1, 1, 1, 20, 20, 20]),
        # Ziel des Schlägers setzen (pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, rot_w, rot_x, rot_y, rot_z, rot_vel_x, rot_vel_y, rot_vel_z)
        self.action_space = spaces.Box(
            # Theoretisch möglich, aber wegen Komplexität aus training-3 rausgenommen:
            # Position (3) + Geschwindigkeit (3) + Rotation (4) + Rotationsgeschwindigkeit (3)
            # low=np.array([-1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
            # high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            # Position (3) + Rotation (4)
            low=np.array([-1, -1, 0, -1, -1, -1, -1]),
            high=np.array([1, 1, 1, 1, 1, 1, 1]),
            dtype=np.float32,
        )

        self.hits_own_table = 0
        self.hits_paddle = 0
        # Ballkontakt mit Platte/Schläger wird nur gezählt, wenn seit dem letzten Kontakt ca. 0.1 Sekunden (in der Simulation) vergangen ist, damit ein einzelner ballkontakt nicht zählt
        self.last_own_table_hit_time = -1.0
        self.last_paddle_hit_time = -1.0

        self.sim = mujocoSimulation()

        self.video_frames = []

    def _get_obs(self):

        # Aktuellen Schläger-Zustand auslesen
        paddle_pos, paddle_vel, paddle_rot, paddle_ang_vel = self.sim.get_paddle_state()

        # Zunächst Auf Werte [-1;1] normalisieren und - wenn doch wegen Physik-Simulation Ausreißer auf [-1;1] beschränken
        norm_paddle_vel = np.clip(paddle_vel / 8, -1.0, 1.0)
        norm_paddle_rot = np.clip(paddle_rot, -1.0, 1.0)
        norm_paddle_ang_vel = np.clip(paddle_ang_vel / 20, -1.0, 1.0)

        # Bei Position muss je nach Dimension des Raums dividiert werden, um [-1;1] zu erreichen
        norm_paddle_pos = np.clip(
            paddle_pos / np.array([4.0, 3.0, 4.0]), [-1.0, -1.0, 0.0], [1.0, 1.0, 1.0]
        )

        norm_paddle_observation = np.concatenate(
            # Theoretisch möglich, aber wegen Komplexität aus training-3 rausgenommen:
            # Position (3) + Geschwindigkeit (3) + Rotation (4) + Rotationsgeschwindigkeit (3)
            # (norm_paddle_pos, norm_paddle_vel, norm_paddle_rot, norm_paddle_ang_vel),
            # Position (3) + Geschwindigkeit (3) + Rotation (4)
            (norm_paddle_pos, norm_paddle_vel, norm_paddle_rot),
            dtype=np.float32,
        )

        # Aktuellen Ball-Zustand auslesen
        ball_pos, ball_vel, ball_ang_vel = self.sim.get_ball_state()

        # Zunächst Auf Werte [-1;1] normalisieren und - wenn doch wegen Physik-Simulation Ausreißer auf [-1;1] beschränken
        norm_ball_vel = np.clip(ball_vel / 30, -1.0, 1.0)
        norm_ball_ang_vel = np.clip(ball_ang_vel / 500, -1.0, 1.0)

        # Bei Position muss je nach Dimension des Raums dividiert werden, um [-1;1] zu erreichen
        norm_ball_pos = np.clip(
            ball_pos / np.array([3.0, 2.0, 3.0]), [-1.0, -1.0, 0.0], [1.0, 1.0, 1.0]
        )

        norm_ball_observation = np.concatenate(
            # Position (3) + Geschwindigkeit (3) + Rotationsgeschwindigkeit (3)
            (norm_ball_pos, norm_ball_vel, norm_ball_ang_vel),
            dtype=np.float32,
        )

        return {
            "ball": norm_ball_observation,
            "paddle": norm_paddle_observation,
        }

    def _get_info(self):
        return {}

    def reset(self, seed=None, options=None):
        # Setze den Zufallszahlengenerator zurück
        super().reset(seed=seed)

        # Setze das MuJoCo-Environment zurück (Positionen, Kräfte, Ball-Flags, Schläger-Ziel)
        self.sim.reset()

        # Initialisierung von Ball und Schläger (Position, Geschwindigkeit, Rotation, Rotationsgeschwindigkeit)
        self.sim.set_ball_state(
            position=(
                # Soll irgendwo auf dem Tisch liegen, Sicherheitsabstand zu Kanten und Netz
                self.np_random.uniform(0.3, 1.3),
                self.np_random.uniform(-0.7, 0.7),
                self.np_random.uniform(1.4, 2.5),
            ),
            velocity=(0, 0, 0),  # Für erweitertes Training auch zufallsbasiert
            angular_velocity=(0, 0, 0),
        )

        self.sim.set_paddle_state(
            position=(
                self.np_random.uniform(
                    1.62, 1.85
                ),  # Ab x=1.37 endet Platte, +0.25 damit Schläger nicht in Platte gesetzt wird = 1.62
                self.np_random.uniform(-0.6, 0.6),
                self.np_random.uniform(
                    1.15,
                    1.5,  # Ab z = 0.76 endet die Platte, +0.25 damit Schläger beim ersten Bewegen nicht an Platte festhängt = 1.15
                ),
            ),
            velocity=(0, 0, 0),
            rotation=(1, 0, 0, 0),
            angular_velocity=(0, 0, 0),
        )

        observation = self._get_obs()
        info = self._get_info()

        # Anzahl an Ballkontakten von Platte/Schläger
        self.hits_own_table = 0
        self.hits_paddle = 0

        # Ballkontakt mit Platte/Schläger/Schlägergriff wird nur gezählt, wenn seit dem letzten Kontakt ca. 0.1 Sekunden (in der Simulation) vergangen ist, damit ein einzelner ballkontakt nicht zählt
        self.last_own_table_hit_time = -1.0
        self.last_paddle_hit_time = -1.0
        self.last_paddle_handle_hit_time = -1.0

        # Bei Video-Rendering Video mittels der gesammelten Frames erzeugen
        if self.render_mode == "video" and self.video_frames:
            media.write_video(
                "render-agent.mp4", self.video_frames, fps=self.metadata["render_fps"]
            )
            self.video_frames.clear()

        self.render()

        return observation, info

    def step(self, action):

        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action {action!r}. Expected {self.action_space}."
            )

        ## Tatsächliche Action ausführen

        rotation = action[3:7]
        if np.linalg.norm(rotation) < 1e-6:
            rotation = (1.0, 0.0, 0.0, 0.0)

        self.sim.set_paddle_target(
            position=(action[0] * 4, action[1] * 3, action[2] * 4),
            rotation=rotation,
            # Theoretisch möglich, aber wegen Komplexität aus training-3 rausgenommen:
            # rotation=action[6:10],
            # angular_velocity=(action[10:13] * 20),
        )

        # Je nach Render-Mode Simulation und Rendering abstimmen
        # Action-Frequenz != Video-Frequenz
        # Eigentlich sollte diese Logik möglichst nur in render() sein, aufgrund der Unabhängigkeit von Action-Frequenz und Video-Frequenz ist dies aber nur für Live-Übertragung/"human" verwendet worden
        match self.render_mode:
            case None | "human":
                self.sim.simulate(1 / self.action_frequence)
            case "video":
                record_fps = self.metadata["render_fps"]
                frames = self.sim.simulate(
                    1 / self.action_frequence, record_fps=record_fps
                )
                if frames:
                    self.video_frames.extend(frames)

        ball_contacts = self.sim.get_ball_contacts(reset=True)
        # current_ball_position = self.sim.get_ball_state()[0]

        # Prüfe, ob die aktuelle Episode vorbei sein sollte

        # out_of_bounds = (
        #     bool(abs(current_ball_position[0]) > 3)
        #     or bool(abs(current_ball_position[1]) > 2)
        #     or bool(abs(current_ball_position[2]) > 3)
        # )

        # Durch 0.1-Sekunden Cooldown werden echte Ball-Kontakte von einander unterschieden
        if ball_contacts["own_table"] and (
            self.sim.data.time - self.last_own_table_hit_time > 0.1
        ):
            self.hits_own_table += 1
            self.last_own_table_hit_time = self.sim.data.time

        # Erste- und zusätzliche-Schlägertreffer-Variablen braucht es, weil dies den Übergang von hits 0 -> 1 und 1 -> 2 einmalig trackt, anstatt auf 1 oder 2 zu prüfen, was in versch. Steps der Fall ist
        first_paddle_hit = False
        unallowed_additional_paddle_hit = False
        if ball_contacts["paddle"] and (
            self.sim.data.time - self.last_paddle_hit_time > 0.1
        ):
            self.hits_paddle += 1
            self.last_paddle_hit_time = self.sim.data.time

            first_paddle_hit = self.hits_paddle == 1
            unallowed_additional_paddle_hit = self.hits_paddle > 1

        # Ähnlich wie Schläger hits braucht es eine Flag zur Anzeige eines Schlägergriffs
        paddle_handle_hit = False
        if ball_contacts["paddle_handle"] and (
            self.sim.data.time - self.last_paddle_handle_hit_time > 0.1
        ):
            self.last_paddle_handle_hit_time = self.sim.data.time
            paddle_handle_hit = True

        terminated = (
            ball_contacts["floor"]
            or ball_contacts["opponent_table"]
            # or out_of_bounds
            or bool(self.hits_own_table >= 2)
        )

        ball_position, ball_vel, ball_ang_vel = self.sim.get_ball_state()
        ball_velocity = np.linalg.norm(ball_vel)
        ball_angular_velocity = np.linalg.norm(ball_ang_vel)

        paddle_position = self.sim.get_paddle_state()[0]

        paddle_above_opponent_table = paddle_position[0] < 0

        distance = np.linalg.norm(ball_position - paddle_position)

        reward = 0.0
        # Absolutes Ziel: Gegnerische Platte treffen
        if ball_contacts["opponent_table"]:
            reward += 10
            # Anreiz: Ball sollte gegnerische Platte mit möglichst hoher Geschwindigkeit und Spin treffen
            reward += ball_velocity / 15
            reward += ball_angular_velocity / 250
        # Alles außer dem Ziel kann verzerrend wirken bzw. ungeahnte Aktionen vom Agenten bedeuten ==> Möglichst genau und konkret halten!
        # Regelbruch: Treffen mit dem Holzgriff
        if paddle_handle_hit:
            reward -= 1
        # Regelbruch: Ball sollte nicht Spielumgebung verlassen
        # if out_of_bounds:
        #     reward -= 1
        # Regelbruch: Ball sollte nicht mehrfach vom Schläger getroffen werden
        if unallowed_additional_paddle_hit:
            reward -= 10
        # Anreiz: Schläger trifft Ball (nur beim ersten Mal)
        if first_paddle_hit:
            reward += 1
        # Anreiz: Schläger sollte sich vor erstem Ballkontakt annähern
        if self.hits_paddle == 0:
            reward -= (distance / self.action_frequence) / 10
        # Anreiz: Schläger sollte nach erfolgreichem Schlag dem Ball nicht mit übers Netz auf die andere Platte folgen
        if paddle_above_opponent_table:
            reward -= 1 / self.action_frequence

        observation = self._get_obs()
        info = self._get_info()

        self.render()

        return observation, reward, terminated, False, info

    def render(self):
        if self.render_mode == "human":
            self.sim.render_human()

    def close(self):
        self.sim.close()
