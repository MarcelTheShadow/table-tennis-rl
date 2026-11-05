import mujoco
import mediapy as media

xml = """
<mujoco model="szene_mit_boden">
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512" 
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.15 0.2" />
    <material name="grid_mat" texture="grid_tex" texrepeat="1 1" texuniform="true" reflectance="0" />
  </asset>

  <worldbody>
    <light directional="true" diffuse="0.8 0.8 0.8" pos="0 0 3" dir="0 0 -1" />
    <camera name="closeup" pos="0 0 2.5" xyaxes="1 0 0 0 1 2"/>
    <geom name="floor" type="plane" size="0 0 0.25" material="grid_mat" condim="3" />

    <geom name="table_tennis_ball" type="sphere" pos="1 4.5 2" size="0.04" rgba="1 0 0 1" />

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
  </worldbody>
</mujoco>
"""
# Make model and data
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

# Make renderer, render and show the pixels
with mujoco.Renderer(model) as renderer:
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="closeup")

    media.write_image("render.png", renderer.render())
