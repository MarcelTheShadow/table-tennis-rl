import mujoco
import mediapy as media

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
    <light directional="true" diffuse="0.8 0.8 0.8" pos="0 0 3" dir="0 0 -1" />
    <camera name="closeup" pos="-3 1.5 2.2" xyaxes="0.4472 -0.8944 0 0.3368 0.1684 0.9262"/>
    <!-- <camera name="beginning_shot" pos="1 1 2.5" xyaxes="1 0.2 0 0 1 2"/> -->
    <geom name="floor" type="plane" size="0 0 0.25" material="grid_mat" condim="3" />

    <!-- Der Body definiert die globale Position (Ankerpunkt) für den Tisch -->
    <body name="table_tennis_table" pos="0 3 0">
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
    <body name="table_tennis_ball_body" pos="1 3 1.5" >
      <freejoint name="table_tennis_ball_joint" />
      <geom name="table_tennis_ball_geom" type="sphere" size="0.02" rgba="1 0.6471 0 1" mass="0.0027" />
    </body>

    <!-- Typisches Blattmaß 150 x 157 mm; ITTF-seitig ist kein festes Maximalmaß vorgeschrieben. -->
    <body name="table_tennis_paddle" pos="0.82 3 1.48">
      <freejoint name="table_tennis_paddle_joint" />
      <!-- Typisches ovales Blatt; Holzblatt 6 mm, je Seite 2 mm Belag. -->
      <geom name="paddle_blade_wood" type="ellipsoid" pos="0 0 0"
        size="0.003 0.075 0.0785" rgba="0.58 0.36 0.18 1" />
      <geom name="paddle_rubber_red" type="ellipsoid" pos="0.004 0 0"
        size="0.001 0.0735 0.077" rgba="1 0 0 1" />
      <geom name="paddle_rubber_black" type="ellipsoid" pos="-0.004 0 0"
        size="0.001 0.0735 0.077" rgba="0.03 0.03 0.03 1" />
      <geom name="paddle_handle_wood" type="box" pos="0 0 -0.12"
        size="0.01 0.015 0.05" rgba="0.48 0.29 0.14 1" />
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
        solref="0.001 0.05"
        solimp="0.99 0.999 0.0001 0.5 2"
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
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)

# Freejoint des Balls isoliert ansprechen (egal wo der Ball im Modell steht):
joint_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "table_tennis_ball_joint"
)
qvel_adr = model.jnt_dofadr[joint_id]

# Setzt exakt die 3 linearen und 3 Winkelgeschwindigkeiten des Balls:
data.qvel[qvel_adr : qvel_adr + 3] = [-2.5, 0, 0]  # vx, vy, vz
data.qvel[qvel_adr + 3 : qvel_adr + 6] = [0.0, -70.0, 100.0]  # wx, wy, wz

duration = 3.8  # (seconds)
framerate = 60  # (Hz)

# Simulate and display video.
frames = []
with mujoco.Renderer(model, height=480, width=640) as renderer:
    while data.time < duration:
        mujoco.mj_step(model, data)
        if len(frames) < data.time * framerate:
            renderer.update_scene(data, camera="closeup")
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            pixels = renderer.render()
            frames.append(pixels)

media.write_video("render.mp4", frames, fps=framerate)
