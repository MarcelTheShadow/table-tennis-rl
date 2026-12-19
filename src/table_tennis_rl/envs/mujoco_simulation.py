import mujoco
import numpy as np
import time

## Hilfsfunktionen


# Vektor wird auf die maximale Länge skaliert, falls er diese überschreitet. Ansonsten wird er unverändert zurückgegeben.
def _limit_vector_norm(vector, maximum):
    norm = np.linalg.norm(vector)
    if norm > maximum:
        return vector * (maximum / norm)
    return vector


def _validate_3d_vectors(**targets):
    vectors = {}
    for name, value in targets.items():
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain three finite numbers.")
        vectors[name] = vector
    return vectors


# Prüft die Eingaben für Schläger-Zustand/-Ziel sowie Ball-Zustand und normiert das Rotations-Quaternion [w, x, y, z].
def _validate_paddle_inputs(position, velocity, rotation, angular_velocity):
    vectors = _validate_3d_vectors(
        position=position, velocity=velocity, angular_velocity=angular_velocity
    )

    quaternion = np.asarray(rotation, dtype=float)
    if quaternion.shape != (4,) or not np.all(
        np.isfinite(quaternion)
    ):  # Validierung für Quaternion ausgelagert, weil es hier 4 statt 3 Werte im Array sind
        raise ValueError("rotation must contain four finite numbers [w, x, y, z].")
    quat_norm = np.linalg.norm(quaternion)
    if quat_norm < 1e-12:
        raise ValueError("rotation quaternion must have a non-zero norm.")
    vectors["rotation"] = quaternion / quat_norm

    return vectors


# Kombiniert zwei 3D-Drehungen zu einer Gesamtdrehung (erst right, dann left).
def _quaternion_multiply(left, right):
    left_scalar, left_vector = (
        left[0],
        left[1:],
    )  # Quaternionen werden als [w, x, y, z] dargestellt, wobei w der Skalarteil ist und (x, y, z) der Vektoranteil.
    right_scalar, right_vector = (
        right[0],
        right[1:],
    )
    return np.concatenate(
        (
            [left_scalar * right_scalar - np.dot(left_vector, right_vector)],
            left_scalar * right_vector
            + right_scalar * left_vector
            + np.cross(left_vector, right_vector),
        )
    )


# Berechnet 3D-Rotationsfehler zwischen zwei Quaternionen (current und target) und gibt ihn als Rotationsvektor zurück.
# Quaternionen sind eine 4D-Darstellung von Rotationen, bestehend aus einem Skalarteil und einem Vektoranteil. Das Standard-Quaternion [1, 0, 0, 0] repräsentiert keine Rotation (Identität).
def _orientation_error(target_quaternion, current_quaternion):
    inverse_current = current_quaternion.copy()
    inverse_current[1:] *= -1.0
    error_quaternion = _quaternion_multiply(
        target_quaternion, inverse_current
    )  # Kombination der Ziel- und Inversen-Quaternionen (durch Inverse wieder vom Ursprung aus, dreht Orientierung um) zu Gesamtdrehung, um die Fehlorientierung-Drehung zu bestimmen
    if (
        error_quaternion[0] < 0.0
    ):  # Quaternion negieren, falls der Skalarteil negativ ist, um die kürzeste Rotationsrichtung zu wählen
        error_quaternion *= -1.0

    vector_norm = np.linalg.norm(
        error_quaternion[1:]
    )  # Länge des Vektoranteils des Fehlorientierung-Quaternion
    if (
        vector_norm < 1e-12
    ):  # Vermeidung von Division durch Null, falls der Fehlervektor sehr klein ist
        return np.zeros(3)
    angle = 2.0 * np.arctan2(vector_norm, error_quaternion[0])
    return (
        angle * error_quaternion[1:] / vector_norm
    )  # angle = Winkel in Radiant, der Rotation um Rotationsachse angibt ; error_quaternion[1:] / vector_norm = Auf 1 normierter Vektor der Rotationsachse


class mujocoSimulation:
    def __init__(self):

        ## XML-String, der die gesamte Mujoco-Szene beschreibt.
        # Er enthält die Definitionen für den Tischtennistisch, das Netz, den Ball und den Schläger sowie die Kontaktparameter für die Kollisionen.

        xml = """
        <mujoco model="szene_mit_boden">
        <!-- Besonders kleine Zeitschritte, damit Kontaktphysik mit winzigem Ball korrekt korrigiert werden kann -->
        <option timestep="0.00005" iterations="50" solver="Newton" />
        
        <!-- Assets definieren Materialien und Texturen, die in der Szene verwendet werden -->
        <asset>
            <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512" 
                    rgb1="0.2 0.3 0.4" rgb2="0.1 0.15 0.2" />
            <material name="grid_mat" texture="grid_tex" texrepeat="1 1" texuniform="true" reflectance="0" />
            <material name="net_cord_mat" rgba="0.92 0.92 0.9 1" shininess="0.15" />
            <material name="net_post_mat" rgba="0.18 0.19 0.2 1" specular="0.1" shininess="0.1" />
        </asset>

        <worldbody>
            <!-- Lichtquelle, Kamera und Boden-->
            <light directional="true" diffuse="0.8 0.8 0.8" pos="0 -3 3" dir="0 0 -1" />
            <camera name="alternative" pos="-3 -1.5 2.2" xyaxes="0.4472 -0.8944 0 0.3368 0.1684 0.9262"/>
            <camera name="closeup" pos="1 -2 2.5" xyaxes="1 0.2 0 0 1 2"/>
            <geom name="floor" type="plane" size="0 0 0.25" material="grid_mat" condim="3" />

            <!-- Der Body definiert die globale Position (Ankerpunkt) für den Tisch -->
            <body name="table_tennis_table" pos="0 0 0">
            <!-- Die Tischplatte liegt relativ zum Body oben auf 0.76 m Höhe -->
            <geom name="table_top" type="box" pos="0 0 0.7475" size="1.37 0.7625 0.0125" rgba="0.1 0.3 0.1 1" />

            <!-- Die Beine lassen sich relativ zum Tischursprung platzieren -->
            <geom name="leg1" type="box" pos=" 1  0.4 0.3675" size="0.03 0.03 0.3675" rgba="0.2 0.2 0.2 1" />
            <geom name="leg2" type="box" pos="-1  0.4 0.3675" size="0.03 0.03 0.3675" rgba="0.2 0.2 0.2 1" />
            <geom name="leg3" type="box" pos=" 1 -0.4 0.3675" size="0.03 0.03 0.3675" rgba="0.2 0.2 0.2 1" />
            <geom name="leg4" type="box" pos="-1 -0.4 0.3675" size="0.03 0.03 0.3675" rgba="0.2 0.2 0.2 1" />

            <!-- Das Netz wird aus vielen dünnen Kordeln zusammengesetzt, die in einem unsichtbaren Kollisionskörper liegen -->
            <geom name="net_collision" type="box" pos="0 0 0.83625" size="0.01 0.891 0.07625" rgba="0 0 0 0" />
            <replicate count="8" offset="0 0 0.01964285714">
                <geom name="net_horizontal" type="capsule" fromto="0 -0.891 0.76 0 0.891 0.76"
                    size="0.0012" material="net_cord_mat" contype="0" conaffinity="0" />
            </replicate>
            <replicate count="92" offset="0 0.01958241758 0">
                <geom name="net_vertical" type="capsule" fromto="0 -0.891 0.76 0 -0.891 0.8975"
                    size="0.0012" material="net_cord_mat" contype="0" conaffinity="0" />
            </replicate>
            
            <!-- Die obere Kante des Netzes wird als dünne Platte dargestellt -->
            <geom name="net_top_tape" type="box" pos="0 0 0.905" size="0.0015 0.891 0.0075"
                rgba="0.88 0.87 0.82 1" contype="0" conaffinity="0" />
            
            <!-- Die Pfosten des Netzes werden als dünne Boxen dargestellt -->
            <geom name="net_post_left" type="cylinder" pos="0 0.903 0.83625" size="0.012 0.07625"
                material="net_post_mat"/>
            <geom name="net_post_right" type="cylinder" pos="0 -0.903 0.83625" size="0.012 0.07625"
                material="net_post_mat" />

            </body>

            <!-- Der Ball wird als Body mit einem Freejoint definiert, damit er sich frei bewegen kann -->
            <body name="table_tennis_ball_body" pos="0.5 0.1 1.5" >
            <freejoint name="table_tennis_ball_joint" />
            <geom name="table_tennis_ball_geom" type="sphere" size="0.02" rgba="1 0.6471 0 1" mass="0.0027" />
            </body>

            <!-- Typisches Blattmaß 150 x 157 mm; ITTF-seitig ist kein festes Maximalmaß vorgeschrieben. -->
            <body name="table_tennis_paddle" pos="0.82 0 1.48">
            <freejoint name="table_tennis_paddle_joint" />
            <!-- Typisches ovales Blatt; Holzblatt 6 mm, je Seite 2 mm Belag. -->
            <geom name="paddle_blade_wood" type="ellipsoid" pos="0 0 0"
                size="0.003 0.075 0.0785" rgba="0.58 0.36 0.18 1" mass="0.065" />
            <geom name="paddle_rubber_red" type="ellipsoid" pos="0.004 0 0"
                size="0.001 0.0735 0.077" rgba="1 0 0 1" mass="0.046" />
            <geom name="paddle_rubber_black" type="ellipsoid" pos="-0.004 0 0"
                size="0.001 0.0735 0.077" rgba="0.03 0.03 0.03 1" mass="0.046" />
            <geom name="paddle_handle_wood" type="box" pos="0 0 -0.12"
                size="0.01 0.015 0.05" rgba="0.48 0.29 0.14 1" mass="0.022" />
            </body>

        </worldbody>

        <!-- Kontaktparameter für die Kollisionen zwischen Ball und Tisch, Netz, Pfosten und Tischtennisschläger -->
        <contact>
            <!-- solref: 1. Dauer des Kontakts, 2. Rückschwung-/Abprall-Dämpfung -->
            <!-- solimp: 1. Anfangswiderstand, 2. maximaler Widerstand, 3. Eindringtiefe für Maximum,
                4. Eindringtiefe für mittleren Widerstand, 5. Kurvenkrümmung der Widerstandsfunktion (Impedanz) -->
            <!-- friction: 1. Gleitreibung in die erste Tangentialrichtung, 2. Gleitreibung in die zweite Tangentialrichtung,
            3. Torsion, 4. Wälzreibung x, 5. Wälzreibung y.
                Bei condim="3" sind nur die ersten beiden Werte wirksam; die übrigen sind 0. -->
            <pair geom1="table_top" geom2="table_tennis_ball_geom"
                solref="0.004 0.024"
                solimp="0.95 0.999 0.0005 0.5 2"
                friction="0.15 0.15 0 0 0" />
            <pair geom1="net_collision" geom2="table_tennis_ball_geom"
            solref="0.01 1"
            solimp="0.9 0.95 0.001 0.5 2"
            friction="0.2 0.2 0 0 0" />
            <pair geom1="net_post_left" geom2="table_tennis_ball_geom"
            solref="0.001 0.05"
            solimp="0.99 0.999 0.0001 0.5 2"
            friction="0.1 0.1 0 0 0" />
            <pair geom1="net_post_right" geom2="table_tennis_ball_geom"
            solref="0.001 0.05"
            solimp="0.99 0.999 0.0001 0.5 2"
            friction="0.1 0.1 0 0 0" />
            <pair geom1="paddle_rubber_red" geom2="table_tennis_ball_geom"
            solref="0.001 0.05"
            solimp="0.99 0.999 0.0001 0.5 2"
            friction="0.9 0.9 0 0 0" />
            <pair geom1="paddle_rubber_black" geom2="table_tennis_ball_geom"
            solref="0.001 0.05"
            solimp="0.99 0.999 0.0001 0.5 2"
            friction="0.9 0.9 0 0 0" />
            <pair geom1="paddle_blade_wood" geom2="table_tennis_ball_geom"
            solref="0.001 0.05"
            solimp="0.99 0.999 0.0001 0.5 2"
            friction="0.3 0.3 0 0 0" />
            <pair geom1="paddle_handle_wood" geom2="table_tennis_ball_geom"
            solref="0.001 0.05"
            solimp="0.99 0.999 0.0001 0.5 2"
            friction="0.3 0.3 0 0 0" />
        </contact>
        </mujoco>
        """

        ## Mujoco Model und Data initialisieren
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        ## Referenzen auf Ball und Tischtennisschläger
        self.ball_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "table_tennis_ball_body"
        )

        self.ball_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_tennis_ball_geom"
        )

        self.ball_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "table_tennis_ball_joint"
        )

        self.paddle_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "table_tennis_paddle"
        )

        self.paddle_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "table_tennis_paddle_joint"
        )

        self.table_top_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top"
        )

        self.floor_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )

        self.paddle_rubber_red_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "paddle_rubber_red"
        )

        self.paddle_rubber_black_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "paddle_rubber_black"
        )

        self.paddle_blade_wood_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "paddle_blade_wood"
        )

        self.paddle_handle_wood_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "paddle_handle_wood"
        )

        # IDs fürs Überwachen des Ballkontakts mit dem Schläger (Griff wird explizit rausgelassen!)
        self.paddle_geom_ids = [
            self.paddle_rubber_red_geom_id,
            self.paddle_rubber_black_geom_id,
            self.paddle_blade_wood_geom_id,
        ]

        self._reset_ball_contacts()

        self.paddle_mass = self.model.body_mass[self.paddle_body_id]

        # Obere Grenzen für die Kräfte und Drehmomente, die auf den Schläger wirken dürfen.
        self.MAX_PADDLE_FORCE = 20.0
        self.MAX_PADDLE_TORQUE = 0.5
        self.MAX_PADDLE_SPEED = 8.0
        self.MAX_PADDLE_ANGULAR_SPEED = 20.0

        # Die folgenden Verstärkungsfaktoren bestimmen, wie stark der Schläger auf Abweichungen von der Zielpose reagiert.
        self.POSITION_TO_VELOCITY_GAIN = 4.0
        self.VELOCITY_TO_ACCELERATION_GAIN = 45.0
        self.ANGLE_TO_ANGULAR_SPEED_GAIN = 4.0
        self.ANGULAR_SPEED_TO_TORQUE_GAIN = 0.05

        self._reset_paddle_target()

        # Fürs Rendering
        self.renderer = None
        self.viewer = None
        self.next_frame_time = 0.0
        self.viewer_start_wall = None

    def _reset_paddle_target(self):
        position, velocity, rotation, angular_velocity = self.get_paddle_state()
        ## Initiale Werte für Zielposition, Zielgeschwindigkeit, Zielrotation, Zielrotationsgeschwindigkeit
        self.paddle_target_position = position
        self.paddle_target_velocity = _limit_vector_norm(
            velocity, self.MAX_PADDLE_SPEED
        )
        self.paddle_target_quaternion = rotation
        self.paddle_target_angular_velocity = _limit_vector_norm(
            angular_velocity, self.MAX_PADDLE_ANGULAR_SPEED
        )

    def _reset_ball_contacts(self):
        self.ball_hit_floor = False
        self.ball_hit_own_table = False
        self.ball_hit_opponent_table = False
        self.ball_hit_paddle = False
        self.ball_hit_paddle_handle = False

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._reset_paddle_target()
        self._reset_ball_contacts()
        self.next_frame_time = 0.0
        self.viewer_start_wall = None

    def get_ball_state(self):
        position = self.data.xpos[self.ball_body_id].copy()

        ball_velocity = np.zeros(6)

        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.ball_body_id,
            ball_velocity,
            0,
        )
        velocity = ball_velocity[3:].copy()
        angular_velocity = ball_velocity[:3].copy()

        return position, velocity, angular_velocity

    ## Zustand des Balls setzen (nur für reset gedacht!!)
    def set_ball_state(self, position, velocity, angular_velocity):

        # Über alle Eingabewerte iterieren und Eingabeformat prüfen
        vectors = _validate_3d_vectors(
            position=position, velocity=velocity, angular_velocity=angular_velocity
        )

        # Adressen zur Manipulation von Position und Geschwindigkeiten
        qpos_adr = self.model.jnt_qposadr[self.ball_joint_id]
        qvel_adr = self.model.jnt_dofadr[self.ball_joint_id]

        # Setzt die Ball-Position
        self.data.qpos[qpos_adr : qpos_adr + 3] = vectors["position"]

        # Setzt exakt die 3 linearen und 3 Winkelgeschwindigkeiten des Balls:
        self.data.qvel[qvel_adr : qvel_adr + 3] = vectors["velocity"]  # vx, vy, vz
        self.data.qvel[qvel_adr + 3 : qvel_adr + 6] = vectors[
            "angular_velocity"
        ]  # wx, wy, wz

        self._reset_paddle_target()
        # Data aktualisieren
        mujoco.mj_forward(self.model, self.data)

    # Zustand des Tischtennisschlägers erhalten
    def get_paddle_state(self):
        position = self.data.xpos[self.paddle_body_id].copy()
        rotation = self.data.xquat[self.paddle_body_id].copy()

        paddle_velocity = np.zeros(6)

        mujoco.mj_objectVelocity(
            self.model,
            self.data,
            mujoco.mjtObj.mjOBJ_BODY,
            self.paddle_body_id,
            paddle_velocity,
            0,
        )
        velocity = paddle_velocity[3:].copy()
        angular_velocity = paddle_velocity[:3].copy()

        return position, velocity, rotation, angular_velocity

    def set_paddle_state(self, position, velocity, rotation, angular_velocity):
        vectors = _validate_paddle_inputs(
            position, velocity, rotation, angular_velocity
        )

        # Adressen zur Manipulation von Position und Geschwindigkeiten
        qpos_adr = self.model.jnt_qposadr[self.paddle_joint_id]
        qvel_adr = self.model.jnt_dofadr[self.paddle_joint_id]

        # Setzt die Schläger-Position und -Rotation (Quaternion [w, x, y, z])
        self.data.qpos[qpos_adr : qpos_adr + 3] = vectors["position"]
        self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = vectors["rotation"]

        # Setzt exakt die 3 linearen und 3 Winkelgeschwindigkeiten des Schlägers:
        self.data.qvel[qvel_adr : qvel_adr + 3] = vectors["velocity"]  # vx, vy, vz
        self.data.qvel[qvel_adr + 3 : qvel_adr + 6] = vectors[
            "angular_velocity"
        ]  # wx, wy, wz

        # Data aktualisieren
        mujoco.mj_forward(self.model, self.data)

        # Schläger-Ziel neutralisieren
        self._reset_paddle_target()

    # Zustand des Tischtennisschlägers setzen
    def set_paddle_target(
        self,
        position,  # MUSS angegeben werden, sonst Fehler
        velocity=(0.0, 0.0, 0.0),  # Fallback-Werte
        rotation=(1.0, 0.0, 0.0, 0.0),  # Identitäts-Quaternion [w, x, y, z]
        angular_velocity=(0.0, 0.0, 0.0),
    ):
        vectors = _validate_paddle_inputs(
            position, velocity, rotation, angular_velocity
        )

        # Gültige Werte setzen für Schläger-Ziel
        self.paddle_target_position = vectors["position"].copy()
        self.paddle_target_velocity = _limit_vector_norm(
            vectors["velocity"], self.MAX_PADDLE_SPEED
        )  # Begrenzung der Geschwindigkeit
        self.paddle_target_angular_velocity = _limit_vector_norm(
            vectors["angular_velocity"],
            self.MAX_PADDLE_ANGULAR_SPEED,
        )  # Begrenzung der Winkelgeschwindigkeit
        self.paddle_target_quaternion = vectors["rotation"].copy()

    # Lasse Simulation für eine bestimmte Zeit laufen
    def simulate(self, time_until_next_action, record_fps=None):
        current_time = self.data.time
        frames = []
        while self.data.time < current_time + time_until_next_action:
            position, velocity, rotation, angular_velocity = (
                self.get_paddle_state()
            )  # Aktuelle Geschwindigkeit des Schlägers abfragen

            desired_velocity = _limit_vector_norm(
                self.paddle_target_velocity  # Zielgeschwindigkeit
                + self.POSITION_TO_VELOCITY_GAIN
                * (
                    self.paddle_target_position - position
                ),  # Abhängig von Distanz zum Ziel weitere Geschwindigkeit
                self.MAX_PADDLE_SPEED,  # Begrenzung der Geschwindigkeit
            )
            desired_acceleration = self.VELOCITY_TO_ACCELERATION_GAIN * (
                desired_velocity - velocity
            )  # Abhängig von Differenz zwischen gewünschter und aktueller Geschwindigkeit
            force = _limit_vector_norm(
                self.paddle_mass
                * (
                    desired_acceleration
                    - self.model.opt.gravity  # Abhängig von Differenz zwischen gewünschter und aktueller Beschleunigung
                ),  # Kraft = Masse * (Wunschbeschleunigung - Schwerkraft)
                self.MAX_PADDLE_FORCE,  # Begrenzung der Kraft
            )

            angular_error = _orientation_error(  # Rotationsfehler zwischen Ziel- und aktueller Orientierung
                self.paddle_target_quaternion, rotation
            )
            desired_angular_velocity = _limit_vector_norm(
                self.paddle_target_angular_velocity  # Zielrotationsgeschwindigkeit
                + self.ANGLE_TO_ANGULAR_SPEED_GAIN
                * angular_error,  # Abhängig von Rotationsfehler weitere Rotationsgeschwindigkeit
                self.MAX_PADDLE_ANGULAR_SPEED,  # Begrenzung der Rotationsgeschwindigkeit
            )
            torque = _limit_vector_norm(  # Beachtet nicht die Trägheit des Schlägers in verschiedenen Richtungen
                self.ANGULAR_SPEED_TO_TORQUE_GAIN
                * (
                    desired_angular_velocity - angular_velocity
                ),  # Abhängig von Differenz zwischen gewünschter und aktueller Rotationsgeschwindigkeit
                self.MAX_PADDLE_TORQUE,  # Begrenzung der Kraft
            )

            # Anwenden der berechneten Kräfte und Drehmomente auf den Schläger
            self.data.xfrc_applied[self.paddle_body_id, :3] = force
            self.data.xfrc_applied[self.paddle_body_id, 3:] = torque

            mujoco.mj_step(self.model, self.data)  # Simulationsschritt durchführen
            self._update_ball_contacts()

            # Unabhängig von Action-Frequenz soll abhängig von Render-Frequenz ein Video erzeugt werden
            if (
                record_fps is not None and self.data.time >= self.next_frame_time
            ):  # Prüfen, ob es wieder Zeit ist ein Frame fürs Video zu erzeugen
                frames.append(self.render_frame())
                self.next_frame_time += (
                    1.0 / record_fps
                )  # Erst nach x Zeit wieder neuen Frame erzeugen

        return frames

    def _update_ball_contacts(self):
        for i in range(
            self.data.ncon
        ):  # Prüfen ob von den bisherigen Berührungen eine mit dem Ball war
            contact = self.data.contact[i]
            if contact.geom1 == self.ball_geom_id:
                other_geom = contact.geom2
            elif contact.geom2 == self.ball_geom_id:
                other_geom = contact.geom1
            else:
                continue

            # Prüfen, welcher der andere Kontakt war (Welche Tischhälfte? Mit dem Schläger?)
            if other_geom == self.floor_geom_id:
                self.ball_hit_floor = True
            elif other_geom == self.table_top_geom_id:
                if contact.pos[0] < 0.0:
                    self.ball_hit_opponent_table = True
                else:
                    self.ball_hit_own_table = True
            elif other_geom in self.paddle_geom_ids:
                self.ball_hit_paddle = True
            elif other_geom == self.paddle_handle_wood_geom_id:
                self.ball_hit_paddle_handle = True

    def get_ball_contacts(self, reset=True):  # Zugriffsfunktion für Ballkontakte
        contacts = {
            "floor": self.ball_hit_floor,
            "own_table": self.ball_hit_own_table,
            "opponent_table": self.ball_hit_opponent_table,
            "paddle": self.ball_hit_paddle,
            "paddle_handle": self.ball_hit_paddle_handle,
        }
        if reset:
            self._reset_ball_contacts()
        return contacts

    # Einzelne Frames für ein Video speichern
    def render_frame(self, camera="alternative", width=640, height=480):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=height, width=width)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    # Live-Ansicht der Simulation
    def render_human(self):
        # Viewer initialisieren
        if self.viewer is None:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer_start_wall = None

        # Echtzeitpunkt setzen zu dem die Simulation begonnen hat
        if self.viewer_start_wall is None:
            self.viewer_start_wall = time.perf_counter() - self.data.time

        # Im laufenden Betrieb wird nur ab hier ausgeführt
        # Falls die Simulation schneller berechnet wird als sie in der realen Zeit verläuft; sonst einfach so häufig es geht synchronisieren
        remaining = (self.viewer_start_wall + self.data.time) - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

        self.viewer.sync()  # Mujoco-Simulation mit Werten aus self.data aktualisieren (Referenz aus Initialisierung)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        self.viewer_start_wall = None
