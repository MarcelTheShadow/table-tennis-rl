import mujoco
import mediapy as media
import numpy as np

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
    <camera name="abc" pos="-3 -1.5 2.2" xyaxes="0.4472 -0.8944 0 0.3368 0.1684 0.9262"/>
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
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
mujoco.mj_resetData(model, data)


## Ball initialisieren
# Freejoint des Balls isoliert ansprechen (egal wo der Ball im Modell steht):
joint_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "table_tennis_ball_joint"
)
qvel_adr = model.jnt_dofadr[joint_id]

# Setzt exakt die 3 linearen und 3 Winkelgeschwindigkeiten des Balls:
data.qvel[qvel_adr : qvel_adr + 3] = [0, 0, 0]  # vx, vy, vz
data.qvel[qvel_adr + 3 : qvel_adr + 6] = [0.0, -70.0, 100.0]  # wx, wy, wz


## Tischtennisschläger initialisieren (inklusive Hilfsfunktion für die Steuerung zum Ziel)
paddle_body_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "table_tennis_paddle"
)


# Fallbacks für Position, Geschwindigkeit, Rotation, Rotationsgeschwindigkeit, wenn nicht durch set_paddle_target gesetzt
paddle_target_position = np.array([0.0, 0.0, 0.0])
paddle_target_velocity = np.zeros(3)
paddle_target_quaternion = np.array(
    [1.0, 0.0, 0.0, 0.0]
)  # Quaternionen sind eine 4D-Darstellung von Rotationen, bestehend aus einem Skalarteil und einem Vektoranteil. Die Standard-Quaternion [1, 0, 0, 0] repräsentiert keine Rotation (Identität).
paddle_target_angular_velocity = np.zeros(3)

# Obere Grenzen für die Kräfte und Drehmomente, die auf den Schläger wirken dürfen.
MAX_PADDLE_FORCE = 20.0
MAX_PADDLE_TORQUE = 0.5
MAX_PADDLE_SPEED = 8.0
MAX_PADDLE_ANGULAR_SPEED = 20.0

# Die folgenden Verstärkungsfaktoren bestimmen, wie stark der Schläger auf Abweichungen von der Zielpose reagiert.
POSITION_TO_VELOCITY_GAIN = 4.0
VELOCITY_TO_ACCELERATION_GAIN = 45.0
ANGLE_TO_ANGULAR_SPEED_GAIN = 4.0
ANGULAR_SPEED_TO_TORQUE_GAIN = 0.05


# Vektor wird auf die maximale Länge skaliert, falls er diese überschreitet. Ansonsten wird er unverändert zurückgegeben.
def limit_vector_norm(vector, maximum):
    norm = np.linalg.norm(vector)
    if norm > maximum:
        return vector * (maximum / norm)
    return vector


# Kombiniert zwei 3D-Drehungen zu einer Gesamtdrehung (erst right, dann left).
def quaternion_multiply(left, right):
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
def orientation_error(target_quaternion, current_quaternion):
    inverse_current = current_quaternion.copy()
    inverse_current[1:] *= -1.0
    error_quaternion = quaternion_multiply(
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


def set_paddle_target(
    position,  # MUSS angegeben werden, sonst Fehler
    velocity=(0.0, 0.0, 0.0),  # Fallback-Werte
    angles_deg=(0.0, 0.0, 0.0),
    angular_velocity=(0.0, 0.0, 0.0),
):
    # Nutze bereits definierte globale Variablen, keine neuen lokalen Variablen
    global paddle_target_position
    global paddle_target_velocity
    global paddle_target_quaternion
    global paddle_target_angular_velocity

    # Über alle Eingabewerte iterieren
    targets = {
        "position": position,
        "velocity": velocity,
        "angles_deg": angles_deg,
        "angular_velocity": angular_velocity,
    }
    vectors = {}
    for name, value in targets.items():
        vector = np.asarray(value, dtype=float)  # Umwandlung in float-Array
        if vector.shape != (3,) or not np.all(
            np.isfinite(vector)
        ):  # Prüfung auf 3-Tupel mit endlichen Werten
            raise ValueError(f"{name} must contain three finite numbers.")
        vectors[name] = vector

    paddle_target_position = vectors["position"].copy()
    paddle_target_velocity = limit_vector_norm(
        vectors["velocity"], MAX_PADDLE_SPEED
    )  # Begrenzung der Geschwindigkeit
    paddle_target_angular_velocity = limit_vector_norm(
        vectors["angular_velocity"],
        MAX_PADDLE_ANGULAR_SPEED,
    )  # Begrenzung der Winkelgeschwindigkeit
    paddle_target_quaternion = np.empty(4)
    mujoco.mju_euler2Quat(
        paddle_target_quaternion, np.deg2rad(vectors["angles_deg"]), "xyz"
    )  # Umwandlung der Eulerwinkel in Quaternionen


# Beispiel: Zielpose in Metern und Winkel in Grad; Geschwindigkeiten in m/s und rad/s.
set_paddle_target(
    position=[0.5, 0.2, 1.28],
    velocity=[-2.0, 0.0, 0.0],
    angles_deg=[-90.0, 0.0, 0.0],
)

# Masse und Geschwindigkeit für weitere Operationen speichern
paddle_mass = model.body_mass[paddle_body_id]
paddle_velocity = np.zeros(6)

# Data aktualisieren (Tischtennisball & -schläger)
mujoco.mj_forward(model, data)

duration = 4.0  # Simulationsdauer (Sekunden)
framerate = 60  # (Hz)

# Simulate and display video.
frames = []
with mujoco.Renderer(model, height=480, width=640) as renderer:
    while data.time < duration:
        mujoco.mj_objectVelocity(  # Lässt Mujoco die aktuelle Posititions- und Rotationsgeschwindigkeiten berechnen
            model,
            data,
            mujoco.mjtObj.mjOBJ_BODY,
            paddle_body_id,
            paddle_velocity,
            0,
        )
        linear_velocity = paddle_velocity[3:]
        angular_velocity = paddle_velocity[:3]

        desired_velocity = limit_vector_norm(
            paddle_target_velocity  # Zielgeschwindigkeit
            + POSITION_TO_VELOCITY_GAIN
            * (
                paddle_target_position - data.xpos[paddle_body_id]
            ),  # Abhängig von Distanz zum Ziel weitere Geschwindigkeit
            MAX_PADDLE_SPEED,  # Begrenzung der Geschwindigkeit
        )
        desired_acceleration = VELOCITY_TO_ACCELERATION_GAIN * (
            desired_velocity - linear_velocity
        )  # Abhängig von Differenz zwischen gewünschter und aktueller Geschwindigkeit
        force = limit_vector_norm(
            paddle_mass
            * (
                desired_acceleration
                - model.opt.gravity  # Abhängig von Differenz zwischen gewünschter und aktueller Beschleunigung
            ),  # Kraft = Masse * (Wunschbeschleunigung - Schwerkraft)
            MAX_PADDLE_FORCE,  # Begrenzung der Kraft
        )

        angular_error = orientation_error(  # Rotationsfehler zwischen Ziel- und aktueller Orientierung
            paddle_target_quaternion, data.xquat[paddle_body_id]
        )
        desired_angular_velocity = limit_vector_norm(
            paddle_target_angular_velocity  # Zielrotationsgeschwindigkeit
            + ANGLE_TO_ANGULAR_SPEED_GAIN
            * angular_error,  # Abhängig von Rotationsfehler weitere Rotationsgeschwindigkeit
            MAX_PADDLE_ANGULAR_SPEED,  # Begrenzung der Rotationsgeschwindigkeit
        )
        torque = limit_vector_norm(  # Beachtet nicht die Trägheit des Schlägers in verschiedenen Richtungen
            ANGULAR_SPEED_TO_TORQUE_GAIN
            * (
                desired_angular_velocity - angular_velocity
            ),  # Abhängig von Differenz zwischen gewünschter und aktueller Rotationsgeschwindigkeit
            MAX_PADDLE_TORQUE,  # Begrenzung der Kraft
        )

        # Anwenden der berechneten Kräfte und Drehmomente auf den Schläger
        data.xfrc_applied[paddle_body_id, :3] = force
        data.xfrc_applied[paddle_body_id, 3:] = torque

        mujoco.mj_step(model, data)  # Simulationsschritt durchführen
        if len(frames) < data.time * framerate:  # Ggf. Frame speichern
            renderer.update_scene(data, camera="closeup")
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            pixels = renderer.render()
            frames.append(pixels)

media.write_video("render.mp4", frames, fps=framerate)  # Video in Datei speichern
