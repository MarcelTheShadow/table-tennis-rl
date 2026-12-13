import gymnasium as gym
import gymnasium.spaces as spaces
import numpy as np


class TableTennisEnv(gym.Env):
    metadata = {"render_modes": ["video, human"], "render_fps": 60}

    def __init__(self, render_mode=None):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}. "
                f"Expected one of {self.metadata['render_modes']} or None."
            )
        self.render_mode = render_mode

        # Paddle-Observation (pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, rot_w, rot_x, rot_y, rot_z, rot_vel_x, rot_vel_y, rot_vel_z)
        # Maximale Geschwindigkeit 8m/s und Rotation 20 rad/s ist hardcoded
        paddle_observation_space = spaces.Box(
            low=np.array([-4, -3, 0, -8, -8, -8, -1, -1, -1, -1, -20, -20, -20]),
            high=np.array([4, 3, 4, 8, 8, 8, 1, 1, 1, 1, 20, 20, 20]),
            dtype=np.float64,
        )

        # Ball-Observation (pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, rot_vel_x, rot_vel_y, rot_vel_z)
        # Maximale Geschwindigkeit 16m/s ist empirisch überlegt (bei maximaler force in eine richtung kam ~15.36 m/s raus, dann noch Puffer für Kollision mit starkem Abprall)
        ball_observation_space = spaces.Box(
            low=np.array([-3, -2, 0, -30, -30, -30, -500, -500, -500]),
            high=np.array([3, 2, 3, 30, 30, 30, 500, 500, 500]),
            dtype=np.float64,
        )

        self.observation_space = spaces.Dict(
            {
                "agent": paddle_observation_space,
                "target": ball_observation_space,
            }
        )

        # Ab hier für table-tennis-rl wieder konfigurieren
        # Agent kann sich von -8 bis 8 in x und y Richtung bewegen, daher 17 mögliche Aktionen in jeder Richtung
        self.action_space = spaces.MultiDiscrete([self.ACTION_SIZE, self.ACTION_SIZE])

        # Plot-Referenzen werden erst beim ersten Rendern angelegt.
        self.fig = None
        self.ax_field = None
        self.ax_scale = None
        self.scatter_pt = None
        self.circle_patch = None
        self.scatter_z = None
        self._last_render_time = None

    # Castet implizit von int64 zu float64, was für VecNormalize notwendig ist!!
    def _get_obs(self):
        agent_position = self.paddle_position / self.FIELD_LIMIT
        ball_position = self.ball_position[:2] / self.FIELD_LIMIT
        ball_height = self.ball_position[2] / self.MAX_INITIAL_HEIGHT
        ball_velocity = self.ball_velocity[:2] / self.MAX_HORIZONTAL_VELOCITY
        vertical_velocity = -self.ball_velocity[2] / (
            self.GRAVITY * self.MAX_FALL_STEPS
        )

        target_observation = np.concatenate(
            (
                ball_position,
                [ball_height],
                ball_velocity,
                [vertical_velocity],
            )
        )

        return {
            "agent": agent_position,
            "target": target_observation,
        }

    def _get_info(self):
        return {}

    def reset(self, seed=None, options=None):
        # Setze den Zufallszahlengenerator zurück
        super().reset(seed=seed)

        # Initialisierung der Ball- und Paddle-Positionen, Geschwindigkeiten und Beschleunigungen
        self.ball_position = np.array(
            [
                0,
                0,
                self.np_random.integers(
                    self.MIN_INITIAL_HEIGHT, self.MAX_INITIAL_HEIGHT + 1
                ),
            ],
            dtype=np.int64,
        )
        self.ball_velocity = np.array(
            [
                self.np_random.integers(
                    self.MIN_HORIZONTAL_VELOCITY,
                    self.MAX_HORIZONTAL_VELOCITY + 1,
                ),
                self.np_random.integers(
                    self.MIN_HORIZONTAL_VELOCITY,
                    self.MAX_HORIZONTAL_VELOCITY + 1,
                ),
                0,
            ],
            dtype=np.int64,
        )
        self.ball_acceleration = np.array([0, 0, self.GRAVITY], dtype=np.int64)

        self.paddle_position = np.array([0, 0], dtype=np.int64)

        self.prev_distance = np.linalg.norm(
            self.paddle_position - self.ball_position[:2]
        )

        observation = self._get_obs()
        info = self._get_info()

        self.render()

        return observation, info

    def step(self, action):
        # Cast before subtraction: unsigned MultiDiscrete arrays would otherwise
        # underflow for action values below ACTION_OFFSET.
        action = np.asarray(action, dtype=np.int64)
        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action {action!r}. Expected {self.action_space}."
            )

        # Update der Paddle-Position basierend auf der Aktion
        self.paddle_position = np.clip(
            self.paddle_position + action - self.ACTION_OFFSET,
            -self.FIELD_LIMIT,
            self.FIELD_LIMIT,
        )

        # Update der Ball-Position und Geschwindigkeit basierend auf der Physik
        self.ball_velocity += self.ball_acceleration
        self.ball_position += self.ball_velocity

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
