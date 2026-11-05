import mujoco
import mediapy as media

xml = """
<mujoco model="szene_mit_boden">
  <option timestep="0.00005" iterations="50" solver="Newton" />
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512" 
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.15 0.2" />
    <material name="grid_mat" texture="grid_tex" texrepeat="1 1" texuniform="true" reflectance="0" />
  </asset>

  <worldbody>
    <light directional="true" diffuse="0.8 0.8 0.8" pos="0 0 3" dir="0 0 -1" />
    <camera name="closeup" pos="0 0 2.5" xyaxes="1 0 0 0 1 2"/>
    <geom name="floor" type="plane" size="0 0 0.25" material="grid_mat" condim="3" />

    <!-- Der Body definiert die globale Position (Ankerpunkt) -->
    <body name="table_tennis_table" pos="0 3 0">
      <!-- Die Tischplatte liegt relativ zum Body oben auf 0.76 m Höhe -->
      <geom name="table_top" type="box" pos="0 0 0.7475" size="1.37 0.7625 0.0125" rgba="0.1 0.3 0.1 1" />

      <!-- Die Beine lassen sich relativ zum Tischursprung platzieren -->
      <geom name="leg1" type="box" pos=" 1  0.4 0.3675" size="0.03 0.03 0.3675" rgba="0.2 0.2 0.2 1" />
      <geom name="leg2" type="box" pos="-1  0.4 0.3675" size="0.03 0.03 0.3675" rgba="0.2 0.2 0.2 1" />
      <geom name="leg3" type="box" pos=" 1 -0.4 0.3675" size="0.03 0.03 0.3675" rgba="0.2 0.2 0.2 1" />
      <geom name="leg4" type="box" pos="-1 -0.4 0.3675" size="0.03 0.03 0.3675" rgba="0.2 0.2 0.2 1" />

    </body>
    <body name="table_tennis_ball_body" pos="1 3 1.5" >
      <freejoint/>
      <geom name="table_tennis_ball_geom" type="sphere" size="0.02" rgba="1 0.6471 0 1" mass="0.0027" />
    </body>
  </worldbody>

  <contact>
  <pair geom1="table_top" geom2="table_tennis_ball_geom"
        solref="0.001 0.05"
        solimp="0.99 0.999 0.0001 0.5 2"
        friction="0.15 0.005 0.0001" />
  </contact>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)

# Freejoint des Balls isoliert ansprechen (egal wo der Ball im Modell steht):
joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "table_tennis_ball_body")
qvel_adr = model.jnt_dofadr[joint_id]

# Setzt exakt die 3 linearen und 3 Winkelgeschwindigkeiten des Balls:
data.qvel[qvel_adr : qvel_adr + 3] = [0, 0, 0]  # vx, vy, vz
data.qvel[qvel_adr + 3 : qvel_adr + 6] = [0.0, -70.0, 100.0]  # wx, wy, wz

duration = 3.8  # (seconds)
framerate = 60  # (Hz)

# Simulate and display video.
frames = []
with mujoco.Renderer(model) as renderer:
    while data.time < duration:
        mujoco.mj_step(model, data)
        if len(frames) < data.time * framerate:
            renderer.update_scene(data, camera="closeup")
            pixels = renderer.render()
            frames.append(pixels)

media.write_video("render.mp4", frames, fps=framerate)
