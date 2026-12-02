"""Procedural MjSpec scene builder for SO-101 RGB block stacking/unstacking."""

from pathlib import Path
import mujoco

PACKAGE_DIR = Path(__file__).resolve().parent
SO101_XML_PATH = PACKAGE_DIR / "assets" / "robotstudio_so101" / "so101.xml"

# Slot (x, y) coordinates on the tabletop in meters.
# Spaced 7.0 cm apart in Y so a 3 cm block has 4 cm clearance on all sides.
BLOCK_SLOTS: dict[str, tuple[float, float]] = {
    "red": (0.22, -0.105),
    "green": (0.22, -0.035),
    "blue": (0.22, 0.035),
}
STACK_PAD_XY: tuple[float, float] = (0.22, 0.105)

BLOCK_COLORS: dict[str, list[float]] = {
    "red": [0.88, 0.18, 0.16, 1.0],
    "green": [0.18, 0.72, 0.28, 1.0],
    "blue": [0.18, 0.42, 0.88, 1.0],
}


def build_scene_spec(block_half_size: float = 0.015) -> mujoco.MjSpec:
  """Builds the SO-101 + RGB blocks tabletop MjSpec scene."""
  spec = mujoco.MjSpec()
  spec.modelname = "so101_block_stacking"
  spec.compiler.degree = False
  spec.compiler.autolimits = True

  # Physics options
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.timestep = 0.005
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0
  spec.option.iterations = 30
  spec.option.ls_iterations = 20

  # Visual / headlight / shadow settings
  spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
  spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
  spec.visual.headlight.specular = [0.2, 0.2, 0.2]

  # Assets: checker floor texture & matte tabletop material
  spec.add_texture(
      name="floor_checker",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=[0.22, 0.24, 0.28],
      rgb2=[0.18, 0.20, 0.24],
      width=512,
      height=512,
  )
  spec.add_material(
      name="floor_mat",
      textures=["", "floor_checker"],
      texrepeat=[8, 8],
      reflectance=0.08,
      roughness=0.85,
  )
  spec.add_material(
      name="table_mat",
      rgba=[0.84, 0.82, 0.78, 1.0],
      roughness=0.75,
      metallic=0.0,
  )

  # Studio lighting
  spec.worldbody.add_light(
      name="key_light",
      pos=[0.5, -0.4, 1.4],
      dir=[-0.3, 0.25, -1.0],
      diffuse=[0.85, 0.85, 0.82],
      specular=[0.25, 0.25, 0.25],
      castshadow=True,
  )
  spec.worldbody.add_light(
      name="fill_light",
      pos=[-0.4, 0.5, 1.1],
      dir=[0.3, -0.3, -1.0],
      diffuse=[0.35, 0.38, 0.42],
      castshadow=False,
  )

  # Floor plane at z=0
  spec.worldbody.add_geom(
      name="floor",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[2.0, 2.0, 0.05],
      material="floor_mat",
      condim=4,
      friction=[1.0, 0.02, 0.002],
      solref=[0.005, 1.0],
  )

  # Visual workspace mat under the blocks (non-colliding, flush at z=0.0005)
  spec.worldbody.add_geom(
      name="workspace_mat",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0.22, 0.0, 0.0002],
      size=[0.10, 0.16, 0.0002],
      material="table_mat",
      group=2,
      contype=0,
      conaffinity=0,
      mass=0.0,
  )

  # Visual target pads for initial slots and stack pad
  pad_r = block_half_size * 1.15
  for color_name, (px, py) in BLOCK_SLOTS.items():
    rgba = list(BLOCK_COLORS[color_name])
    rgba[3] = 0.35
    spec.worldbody.add_geom(
        name=f"{color_name}_slot_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[px, py, 0.0004],
        size=[pad_r, pad_r, 0.0002],
        rgba=rgba,
        group=2,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

  spec.worldbody.add_geom(
      name="stack_target_pad",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[STACK_PAD_XY[0], STACK_PAD_XY[1], 0.0004],
      size=[pad_r * 1.15, pad_r * 1.15, 0.0002],
      rgba=[0.95, 0.78, 0.20, 0.45],
      group=2,
      contype=0,
      conaffinity=0,
      mass=0.0,
  )

  # Cameras for Studio and verification renders
  spec.worldbody.add_camera(
      name="overview_cam",
      pos=[0.56, -0.34, 0.36],
      xyaxes=[0.60, 0.80, 0.0, -0.45, 0.34, 0.82],
      fovy=45.0,
  )
  spec.worldbody.add_camera(
      name="side_cam",
      pos=[0.22, -0.50, 0.18],
      xyaxes=[1.0, 0.0, 0.0, 0.0, 0.30, 0.95],
      fovy=42.0,
  )

  # Attach SO-101 robot arm at world origin
  so101_spec = mujoco.MjSpec.from_file(str(SO101_XML_PATH))
  robot_frame = spec.worldbody.add_frame(name="so101_mount", pos=[0.0, 0.0, 0.0])
  spec.attach(so101_spec, frame=robot_frame, prefix="so101/")

  # Collision default for blocks
  block_col_default = spec.add_default("block_collision", spec.default)
  block_col_default.geom.group = 3
  block_col_default.geom.contype = 1
  block_col_default.geom.conaffinity = 1
  block_col_default.geom.condim = 4
  block_col_default.geom.friction = [1.2, 0.02, 0.002]
  block_col_default.geom.solref = [0.005, 1.0]
  block_col_default.geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

  # Spawn Red, Green, Blue blocks with freejoints
  for color_name, (bx, by) in BLOCK_SLOTS.items():
    rgba = BLOCK_COLORS[color_name]
    col_rgba = [rgba[0], rgba[1], rgba[2], 0.45]
    body = spec.worldbody.add_body(
        name=f"{color_name}_block",
        pos=[bx, by, block_half_size],
    )
    body.add_freejoint(name=f"{color_name}_block_freejoint")
    body.add_geom(
        name=f"{color_name}_block_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[block_half_size, block_half_size, block_half_size],
        rgba=rgba,
        group=2,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    body.add_geom(
        block_col_default,
        name=f"{color_name}_block_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[block_half_size, block_half_size, block_half_size],
        rgba=col_rgba,
        mass=0.025,
    )

  return spec
