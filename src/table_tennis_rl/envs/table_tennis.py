import gymnasium as gym
import gymnasium.spaces as spaces
import numpy as np
from .mujoco_simulation import mujocoSimulation


class TableTennisEnv(gym.Env):
    metadata = {"render_modes": ["video", "human"], "render_fps": 60}

    def __init__(self, render_mode=None):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}. "
                f"Expected one of {self.metadata['render_modes']} or None."
            )
        self.render_mode = render_mode
        self.action_frequence = 30
        self.render_frequence = 60  # Vergleiche mit medata render_fps = 60 oben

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
            # Vereinfachte Observation:
            low=np.array([-1, -1, 0, -1, -1, -1]),
            high=np.array([1, 1, 1, 1, 1, 1]),
            # Mit ganzer Observation:
            # low=np.array([-1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
            # high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            dtype=np.float32,
        )

        # Ball-Observation (pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, rot_vel_x, rot_vel_y, rot_vel_z)

        # Eigentliche low- und high-Werte:
        # low=np.array([-3, -2, 0, -30, -30, -30, -500, -500, -500]),
        # high=np.array([3, 2, 3, 30, 30, 30, 500, 500, 500]),

        # Maximale Geschwindigkeit 30m/s ==> Beim Experimentieren mit maximaler force in eine richtung kam ~15.36 m/s raus, dann noch Puffer für Kollision mit starkem Abprall und 30m/s scheint realistisch
        # Maximale Ballrotation 500 rad/s ==> Erscheint für Spin zunächst ausreichend, könnte noch erhöht werden, falls nötig
        ball_observation_space = spaces.Box(
            # Vereinfachte Observation:
            low=np.array([-1, -1, 0, -1, -1, -1]),
            high=np.array([1, 1, 1, 1, 1, 1]),
            # Mit ganzer Observation:
            # low=np.array([-1, -1, 0, -1, -1, -1, -1, -1, -1]),
            # high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1]),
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
            # Vereinfachte Action
            low=np.array([-1, -1, 0]),
            high=np.array([1, 1, 1]),
            # Mit allen Action-Möglichkeiten:
            # low=np.array([-1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
            # high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            dtype=np.float32,
        )

        self.sim = mujocoSimulation()

    def _get_obs(self):

        # Aktuellen Schläger-Zustand auslesen
        paddle_pos, paddle_vel, paddle_rot, paddle_ang_vel = self.sim.get_paddle_state()

        # Auf Werte [-1;1] normalisieren
        norm_paddle_vel = paddle_vel / 8
        norm_paddle_rot = paddle_rot
        norm_paddle_ang_vel = paddle_ang_vel / 20

        # Bei Position muss je nach Dimension des Raums dividiert werden, um [-1;1] zu erreichen
        norm_paddle_pos = paddle_pos / np.array([4.0, 3.0, 4.0])

        norm_paddle_observation = np.concatenate(
            # Vereinfachte Observation:
            (norm_paddle_pos, norm_paddle_vel),
            # Ganze Observation:
            # (norm_paddle_pos, norm_paddle_vel, norm_paddle_rot, norm_paddle_ang_vel),
            dtype=np.float32,
        )

        # Aktuellen Ball-Zustand auslesen
        ball_pos, ball_vel, ball_ang_vel = self.sim.get_ball_state()

        # Auf Werte [-1;1] normalisieren
        norm_ball_vel = ball_vel / 30
        norm_ball_ang_vel = ball_ang_vel / 500

        # Bei Position muss je nach Dimension des Raums dividiert werden, um [-1;1] zu erreichen
        norm_ball_pos = ball_pos / np.array([3.0, 2.0, 3.0])

        norm_ball_observation = np.concatenate(
            # Vereinfachte Observation:
            (norm_ball_pos, norm_ball_vel),
            # Ganze Observation:
            # (norm_ball_pos, norm_ball_vel, norm_ball_ang_vel),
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
                0.5,
                0.25,
                1.5,
                # self.np_random.uniform(-1.37, 1.37),
                # self.np_random.uniform(-0.7625, 0.7625),
                # self.np_random.uniform(1, 3),
            ),
            velocity=(0, 0, 0),  # Für erweitertes Training auch zufallsbasiert
            angular_velocity=(0, 0, 0),
        )

        self.sim.set_paddle_state(  # Für erweitertes Training auch zufallsbasiert
            position=(1.5, 0, 0.9),
            velocity=(0, 0, 0),
            rotation=(1, 0, 0, 0),
            angular_velocity=(0, 0, 0),
        )

        # Vereinfacht:
        observation = self._get_obs()
        # Eigentliche Observation:
        # observation = self._get_obs()
        info = self._get_info()

        self.render()

        return observation, info

# Ab hier für table-tennis-rl wieder konfigurieren
    def step(self, action):

        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action {action!r}. Expected {self.action_space}."
            )

        # Eigentliche low- und high-Werte:
        # low=np.array([-4, -3, 0, -8, -8, -8, -1, -1, -1, -1, -20, -20, -20]),
        # high=np.array([4, 3, 4, 8, 8, 8, 1, 1, 1, 1, 20, 20, 20]),
        # Ziel des Schlägers setzen (pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, rot_w, rot_x, rot_y, rot_z, rot_vel_x, rot_vel_y, rot_vel_z)
        #       self.action_space = spaces.Box(
        #          low=np.array([-1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]),
        #         high=np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        #        dtype=np.float32,
        #   )

        self.sim.set_paddle_target(
            position=(action[0] * 4, action[1] * 3, action[2] * 4),
            # Als Vereinfachung zunächst ausgelassen:
            # velocity=(action[3:6] * 8)
            # rotation=action[6:10],
            # angular_velocity=(action[10:13] * 20)
        )

        # Action-Frequenz != Video-Frequenz
        match self.render_mode:
            case None:
                self.sim.simulate(1 / self.action_frequence)
            case "video":
                
                
                    
        

        # Prüfe, ob das Spiel vorbei ist (Ball hat den Boden erreicht)
        terminated = bool(self.ball_position[2] <= 0)

        # Berechne die Belohnung basierend auf der Distanz zwischen Paddle und Ball
        distance = np.linalg.norm(self.paddle_position - self.ball_position[:2])
        if not terminated:
            distance_delta = self.prev_distance - distance
            reward = (
                distance_delta * 0.01
            )  # Theoretisch zwischen +3 und -3, aber eigentlich oszilliert es nicht so
            self.prev_distance = distance
        else:
            self.ball_position[2] = (
                0  # Setze die Höhe auf 0, um observation_space von 0 bis 1 zu halten
            )

            if distance <= self.PADDLE_RADIUS:
                hit_quality = 1.0 - (distance / self.PADDLE_RADIUS)  # +5 bis +10
                reward = 5.0 + 5.0 * hit_quality
            else:
                reward = -np.clip(distance / self.PADDLE_RADIUS, 1.0, 5.0)  # -1 bis -5

        observation = self._get_obs()
        info = self._get_info()

        self.render()

        return observation, reward, terminated, False, info

    def render(self):
        if self.render_mode != "human":
            return

        # 1. Einmalige Initialisierung des Fensters beim ersten Aufruf
        if self.fig is None:
            plt.ion()  # Interaktiver Non-Blocking-Modus
            self.fig, (self.ax_field, self.ax_scale) = plt.subplots(
                nrows=1, ncols=2, figsize=(9, 6), gridspec_kw={"width_ratios": [3.5, 1]}
            )

            # --- 2D-Feld initialisieren ---
            self.ax_field.set_xlim(-self.FIELD_LIMIT, self.FIELD_LIMIT)
            self.ax_field.set_ylim(-self.FIELD_LIMIT, self.FIELD_LIMIT)
            self.ax_field.set_aspect("equal")
            self.ax_field.grid(True, linestyle="--", alpha=0.5)

            self.scatter_pt = self.ax_field.scatter(
                [self.ball_position[0]],
                [self.ball_position[1]],
                color="blue",
                s=80,
                zorder=3,
                label="Target / Ziel",
            )
            self.circle_patch = Circle(
                self.paddle_position,
                self.PADDLE_RADIUS,
                edgecolor="forestgreen",
                facecolor="lightgreen",
                alpha=0.6,
                lw=1.5,
                zorder=2,
                label="Zielkreis (r=3)",
            )
            self.ax_field.add_patch(self.circle_patch)
            self.ax_field.legend(
                loc="lower left",
                bbox_to_anchor=(0.0, 1.02, 1.0, 0.05),
                mode="expand",
                ncol=2,
                borderaxespad=0,
            )

            # --- Skala initialisieren ---
            x_pos, cap_w, zero_w = 0.0, 0.2, 0.3
            self.ax_scale.plot(
                [x_pos, x_pos],
                [self.MIN_TERMINAL_HEIGHT, self.MAX_INITIAL_HEIGHT],
                color="black",
                lw=2,
            )
            self.ax_scale.plot(
                [x_pos - cap_w, x_pos + cap_w],
                [self.MIN_TERMINAL_HEIGHT, self.MIN_TERMINAL_HEIGHT],
                color="black",
                lw=2,
            )
            self.ax_scale.plot(
                [x_pos - cap_w, x_pos + cap_w],
                [self.MAX_INITIAL_HEIGHT, self.MAX_INITIAL_HEIGHT],
                color="black",
                lw=2,
            )
            self.ax_scale.plot(
                [x_pos - zero_w, x_pos + zero_w], [0, 0], color="black", lw=2
            )

            self.scatter_z = self.ax_scale.scatter(
                [x_pos],
                [self.ball_position[2]],
                color="red",
                s=90,
                zorder=3,
                label="Z-Wert",
            )
            self.ax_scale.set_xlim(-1, 1)
            self.ax_scale.set_ylim(
                self.MIN_TERMINAL_HEIGHT - 10, self.MAX_INITIAL_HEIGHT + 10
            )
            self.ax_scale.set_xticks([])
            self.ax_scale.set_yticks(
                [self.MIN_TERMINAL_HEIGHT, 0, 50, 100, 150, self.MAX_INITIAL_HEIGHT]
            )
            self.ax_scale.grid(axis="y", linestyle=":", alpha=0.5)
            self.ax_scale.legend(
                loc="upper center",
                bbox_to_anchor=(0.0, -0.06, 1.0, 0.05),
                mode="expand",
                borderaxespad=0,
            )

            self.fig.tight_layout()
            plt.show(block=False)

        # 2. In jedem Step nur Daten der bestehenden Artists aktualisieren
        self.scatter_pt.set_offsets([self.ball_position[:2]])
        self.circle_patch.set_center(self.paddle_position)
        self.scatter_z.set_offsets([[0.0, self.ball_position[2]]])

        # Event-Queue leeren und Frame rendern
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

        # Frame-Rate begrenzen, ohne die Zeit für das Zeichnen doppelt zu zählen.
        current_time = time.perf_counter()
        if self._last_render_time is not None:
            frame_duration = 1 / self.metadata["render_fps"]
            elapsed = current_time - self._last_render_time
            time.sleep(max(0, frame_duration - elapsed))
            current_time = time.perf_counter()
        self._last_render_time = current_time

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
        self._last_render_time = None
