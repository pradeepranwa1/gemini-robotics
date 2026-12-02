"""IK and quintic-interpolated pick/place controller for SO-101 block stacking."""

from dataclasses import dataclass
from typing import Sequence
import mujoco
import numpy as np

from scene_builder import BLOCK_SLOTS, STACK_PAD_XY

ARM_JOINT_NAMES = (
    "so101/shoulder_pan",
    "so101/shoulder_lift",
    "so101/elbow_flex",
    "so101/wrist_flex",
    "so101/wrist_roll",
)
GRIPPER_JOINT_NAME = "so101/gripper"
GRIPPER_SITE_NAME = "so101/gripperframe"

# Home joint configuration (5 arm joints) and gripper open/closed angles (rad)
HOME_ARM_Q = np.array([0.0, -0.45, 0.45, 0.90, np.pi / 2], dtype=np.float64)
GRIPPER_OPEN = 0.60
GRIPPER_CLOSED = 0.04
JAW_YAW_RAD = np.pi / 2


def solve_site_ik(
    model: mujoco.MjModel,
    site_id: int,
    qpos_indices: Sequence[int],
    dof_indices: Sequence[int],
    q_min: np.ndarray,
    q_max: np.ndarray,
    pos_world: Sequence[float] | np.ndarray,
    *,
    q_seed: Sequence[float] | np.ndarray,
    q_posture: Sequence[float] | np.ndarray | None = None,
    approach_axis_ee: Sequence[float] = (1.0, 0.0, 0.0),
    approach_dir_world: Sequence[float] = (0.0, 0.0, -1.0),
    jaw_yaw_rad: float | None = JAW_YAW_RAD,
    pos_tol_m: float = 2.0e-3,
    ori_tol_rad: float = 3.0e-2,
    max_iters: int = 200,
    damping: float = 2.0e-2,
) -> np.ndarray:
  """Damped least-squares site IK for 5-DOF SO-101 with limit clamping."""
  data = mujoco.MjData(model)
  pos_des = np.asarray(pos_world, dtype=np.float64)[:3]
  ax_ee = np.asarray(approach_axis_ee, dtype=np.float64)[:3]
  ax_ee /= float(np.linalg.norm(ax_ee))
  seed0 = np.asarray(q_seed, dtype=np.float64).copy()
  q_nom = seed0 if q_posture is None else np.asarray(q_posture, dtype=np.float64)
  a_des = np.asarray(approach_dir_world, dtype=np.float64)[:3]
  a_des /= float(np.linalg.norm(a_des))

  n_dof = len(dof_indices)
  seeds = [seed0, q_nom, 0.5 * (q_min + q_max)]
  for pan in (-0.5, 0.0, 0.5):
    s = q_nom.copy()
    s[0] = pan
    seeds.append(s)

  jacp = np.zeros((3, model.nv))
  jacr = np.zeros((3, model.nv))
  q_idx = list(qpos_indices)
  d_idx = list(dof_indices)
  eye_d = np.eye(n_dof)

  best_q = seed0.copy()
  best_err = float("inf")

  for s in seeds:
    q = np.clip(s.copy(), q_min, q_max)
    for _ in range(max_iters):
      data.qpos[:] = model.qpos0
      data.qpos[q_idx] = q
      mujoco.mj_kinematics(model, data)
      mujoco.mj_comPos(model, data)

      r_cur = data.site_xmat[site_id].reshape(3, 3)
      e_pos = pos_des - data.site_xpos[site_id]
      e_rot = np.cross(r_cur @ ax_ee, a_des)

      if jaw_yaw_rad is not None:
        perp = np.array([0.0, 0.0, 1.0])  # Jaw opening axis in gripperframe
        yd = np.array([np.cos(jaw_yaw_rad), np.sin(jaw_yaw_rad), 0.0])
        yd -= float(np.dot(yd, a_des)) * a_des
        if np.linalg.norm(yd) > 1e-6:
          yd /= float(np.linalg.norm(yd))
          e_rot = e_rot + 0.35 * np.cross(r_cur @ perp, yd)

      pos_err = float(np.linalg.norm(e_pos))
      rot_err = float(np.linalg.norm(e_rot))
      score = pos_err + 0.05 * rot_err
      if score < best_err:
        best_err = score
        best_q = q.copy()

      if pos_err < pos_tol_m and rot_err < ori_tol_rad:
        return q

      mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
      j = np.vstack([jacp[:, d_idx], 0.35 * jacr[:, d_idx]])
      err = np.concatenate([e_pos, 0.35 * e_rot])
      jt = j.T
      dq = jt @ np.linalg.solve(j @ jt + (damping**2) * np.eye(6), err)
      # Nullspace posture regularization
      n_proj = eye_d - jt @ np.linalg.solve(
          j @ jt + (damping**2) * np.eye(6), j
      )
      dq += 0.05 * (n_proj @ (q_nom - q))
      q = np.clip(q + np.clip(dq, -0.25, 0.25), q_min, q_max)

  return best_q


@dataclass
class MotionSegment:
  """One timed joint-space segment with quintic interpolation."""

  label: str
  q_start: np.ndarray  # (6,) [5 arm + 1 gripper]
  q_end: np.ndarray  # (6,)
  duration_s: float


class StackUnstackController:
  """State-machine controller for stacking and unstacking RGB blocks."""

  def __init__(self, model: mujoco.MjModel, block_half_size: float = 0.015):
    self.model = model
    self.block_half_size = block_half_size
    self.site_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, GRIPPER_SITE_NAME
    )
    self.qpos_idx = [model.joint(n).qposadr[0] for n in ARM_JOINT_NAMES]
    self.dof_idx = [model.joint(n).dofadr[0] for n in ARM_JOINT_NAMES]
    self.q_min = np.array(
        [model.jnt_range[model.joint(n).id, 0] for n in ARM_JOINT_NAMES]
    )
    self.q_max = np.array(
        [model.jnt_range[model.joint(n).id, 1] for n in ARM_JOINT_NAMES]
    )
    self.gripper_qpos_idx = model.joint(GRIPPER_JOINT_NAME).qposadr[0]
    self.act_idx = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in (*ARM_JOINT_NAMES, GRIPPER_JOINT_NAME)
    ]
    self.block_body_ids = {
        c: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{c}_block")
        for c in ("red", "green", "blue")
    }

    self.actions: list[tuple[str, dict]] = []
    self.action_idx: int = 0
    self.segments: list[MotionSegment] = []
    self.seg_idx: int = 0
    self.seg_elapsed: float = 0.0
    self.phase: str = "Idle"
    self.cycle_count: int = 0
    self.auto_loop: bool = True
    self.speed_scale: float = 1.0
    self._last_cmd = np.append(HOME_ARM_Q, GRIPPER_OPEN)

  def get_current_q(self, data: mujoco.MjData) -> np.ndarray:
    q_arm = data.qpos[self.qpos_idx].copy()
    q_grip = float(data.qpos[self.gripper_qpos_idx])
    return np.append(q_arm, q_grip)

  def _ik(
      self,
      pos: Sequence[float],
      q_seed: np.ndarray,
      approach_dir: Sequence[float] = (0.0, 0.0, -1.0),
  ) -> np.ndarray:
    return solve_site_ik(
        self.model,
        self.site_id,
        self.qpos_idx,
        self.dof_idx,
        self.q_min,
        self.q_max,
        pos,
        q_seed=q_seed[:5],
        q_posture=HOME_ARM_Q,
        approach_dir_world=approach_dir,
        jaw_yaw_rad=JAW_YAW_RAD,
    )

  def start_full_cycle(self, data: mujoco.MjData) -> None:
    """Queues a complete Stack (R -> G -> B) then Unstack (B -> G -> R) cycle."""
    self.actions = [
        ("stack_red", {"block": "red", "layer": 0}),
        ("stack_green", {"block": "green", "layer": 1}),
        ("stack_blue", {"block": "blue", "layer": 2}),
        ("pause", {"label": "Stacked! Settling...", "duration": 1.0}),
        ("unstack_blue", {"block": "blue", "layer": 2}),
        ("unstack_green", {"block": "green", "layer": 1}),
        ("unstack_red", {"block": "red", "layer": 0}),
        ("home", {"label": "Unstacked! Returning Home"}),
    ]
    self.action_idx = 0
    self.segments = []
    self.seg_idx = 0
    self.seg_elapsed = 0.0
    self._prepare_current_action(data)

  def start_stack_only(self, data: mujoco.MjData) -> None:
    self.actions = [
        ("stack_red", {"block": "red", "layer": 0}),
        ("stack_green", {"block": "green", "layer": 1}),
        ("stack_blue", {"block": "blue", "layer": 2}),
        ("home", {"label": "Stacked! Returning Home"}),
    ]
    self.action_idx = 0
    self.segments = []
    self.seg_idx = 0
    self.seg_elapsed = 0.0
    self._prepare_current_action(data)

  def start_unstack_only(self, data: mujoco.MjData) -> None:
    self.actions = [
        ("unstack_blue", {"block": "blue", "layer": 2}),
        ("unstack_green", {"block": "green", "layer": 1}),
        ("unstack_red", {"block": "red", "layer": 0}),
        ("home", {"label": "Unstacked! Returning Home"}),
    ]
    self.action_idx = 0
    self.segments = []
    self.seg_idx = 0
    self.seg_elapsed = 0.0
    self._prepare_current_action(data)

  def start_home(self, data: mujoco.MjData) -> None:
    self.actions = [("home", {"label": "Moving Home"})]
    self.action_idx = 0
    self.segments = []
    self.seg_idx = 0
    self.seg_elapsed = 0.0
    self._prepare_current_action(data)

  def _build_pick_place_segments(
      self,
      q_cur: np.ndarray,
      pick_pos: np.ndarray,
      place_pos: np.ndarray,
      label_prefix: str,
  ) -> list[MotionSegment]:
    """Builds smooth hover -> descend -> grasp -> lift -> transit -> place -> release."""
    # Use a slightly tilted approach for high transit (> 0.10 m) so wrist_flex stays clear of limits
    hover_z = max(float(pick_pos[2]), float(place_pos[2])) + 0.055
    hover_z = max(hover_z, 0.115)
    transit_dir = (0.30, 0.0, -0.95)
    vert_dir = (0.0, 0.0, -1.0)

    q_pick_hover = np.append(
        self._ik([pick_pos[0], pick_pos[1], hover_z], q_cur, transit_dir),
        GRIPPER_OPEN,
    )
    q_pick_pre = np.append(
        self._ik(
            [pick_pos[0], pick_pos[1], pick_pos[2] + 0.032],
            q_pick_hover,
            vert_dir,
        ),
        GRIPPER_OPEN,
    )
    q_pick = np.append(
        self._ik([pick_pos[0], pick_pos[1], pick_pos[2]], q_pick_pre, vert_dir),
        GRIPPER_OPEN,
    )
    q_pick_close = q_pick.copy()
    q_pick_close[5] = GRIPPER_CLOSED

    q_lift = q_pick_hover.copy()
    q_lift[5] = GRIPPER_CLOSED

    q_place_hover = np.append(
        self._ik([place_pos[0], place_pos[1], hover_z], q_lift, transit_dir),
        GRIPPER_CLOSED,
    )
    q_place_pre = np.append(
        self._ik(
            [place_pos[0], place_pos[1], place_pos[2] + 0.032],
            q_place_hover,
            vert_dir,
        ),
        GRIPPER_CLOSED,
    )
    q_place = np.append(
        self._ik(
            [place_pos[0], place_pos[1], place_pos[2]], q_place_pre, vert_dir
        ),
        GRIPPER_CLOSED,
    )
    q_place_open = q_place.copy()
    q_place_open[5] = GRIPPER_OPEN

    q_retreat = q_place_hover.copy()
    q_retreat[5] = GRIPPER_OPEN

    waypoints = [
        (f"{label_prefix}: Hover Pick", q_pick_hover, 0.70),
        (f"{label_prefix}: Pre-Grasp", q_pick_pre, 0.40),
        (f"{label_prefix}: Descend", q_pick, 0.45),
        (f"{label_prefix}: Grasp", q_pick_close, 0.45),
        (f"{label_prefix}: Lift", q_lift, 0.55),
        (f"{label_prefix}: Transit", q_place_hover, 0.75),
        (f"{label_prefix}: Pre-Place", q_place_pre, 0.45),
        (f"{label_prefix}: Lower", q_place, 0.45),
        (f"{label_prefix}: Release", q_place_open, 0.40),
        (f"{label_prefix}: Retreat", q_retreat, 0.55),
    ]

    segs: list[MotionSegment] = []
    prev_q = q_cur.copy()
    for lbl, target_q, dur in waypoints:
      segs.append(MotionSegment(lbl, prev_q, target_q, dur))
      prev_q = target_q
    return segs

  def _prepare_current_action(self, data: mujoco.MjData) -> None:
    if self.action_idx >= len(self.actions):
      self.segments = []
      self.phase = "Idle"
      return

    name, params = self.actions[self.action_idx]
    q_cur = self._last_cmd.copy()
    h = self.block_half_size

    if name == "pause":
      self.segments = [
          MotionSegment(params["label"], q_cur, q_cur, params["duration"])
      ]
    elif name == "home":
      q_home = np.append(HOME_ARM_Q, GRIPPER_OPEN)
      self.segments = [MotionSegment(params["label"], q_cur, q_home, 0.75)]
    elif name.startswith("stack_"):
      c = params["block"]
      layer = params["layer"]
      live_pos = data.xpos[self.block_body_ids[c]].copy()
      pick_pos = np.array([live_pos[0], live_pos[1], max(live_pos[2], h)])
      place_z = h + layer * (2.0 * h) + 0.002  # 2mm drop clearance
      place_pos = np.array([STACK_PAD_XY[0], STACK_PAD_XY[1], place_z])
      self.segments = self._build_pick_place_segments(
          q_cur, pick_pos, place_pos, f"Stack {c.title()}"
      )
    elif name.startswith("unstack_"):
      c = params["block"]
      live_pos = data.xpos[self.block_body_ids[c]].copy()
      pick_pos = np.array([live_pos[0], live_pos[1], max(live_pos[2], h)])
      slot_xy = BLOCK_SLOTS[c]
      place_pos = np.array([slot_xy[0], slot_xy[1], h + 0.002])
      self.segments = self._build_pick_place_segments(
          q_cur, pick_pos, place_pos, f"Unstack {c.title()}"
      )

    self.seg_idx = 0
    self.seg_elapsed = 0.0
    if self.segments:
      self.phase = self.segments[0].label

  def step(self, data: mujoco.MjData, dt: float) -> None:
    """Advances the active motion segment and writes actuator controls."""
    if not self.segments:
      if self.auto_loop:
        self.start_full_cycle(data)
      else:
        data.ctrl[self.act_idx] = self._last_cmd
        return

    seg = self.segments[self.seg_idx]
    self.phase = seg.label
    self.seg_elapsed += dt * self.speed_scale
    u = min(1.0, self.seg_elapsed / max(seg.duration_s, 1e-4))
    # Quintic minimum-jerk blend
    s = 10.0 * (u**3) - 15.0 * (u**4) + 6.0 * (u**5)
    cmd = (1.0 - s) * seg.q_start + s * seg.q_end
    self._last_cmd = cmd
    data.ctrl[self.act_idx] = cmd

    if u >= 1.0:
      self.seg_idx += 1
      self.seg_elapsed = 0.0
      if self.seg_idx >= len(self.segments):
        self.action_idx += 1
        if self.action_idx >= len(self.actions):
          self.cycle_count += 1
          if self.auto_loop:
            self.start_full_cycle(data)
          else:
            self.segments = []
            self.phase = "Done"
        else:
          self._prepare_current_action(data)

  def check_stacked(self, data: mujoco.MjData) -> bool:
    """True when red < green < blue vertically over the stack pad."""
    h = self.block_half_size
    r = data.xpos[self.block_body_ids["red"]]
    g = data.xpos[self.block_body_ids["green"]]
    b = data.xpos[self.block_body_ids["blue"]]
    pad = np.array(STACK_PAD_XY)
    xy_ok = all(
        np.linalg.norm(p[:2] - pad) < 0.025 for p in (r, g, b)
    )
    z_ok = (
        abs(r[2] - h) < 0.008
        and abs(g[2] - 3 * h) < 0.008
        and abs(b[2] - 5 * h) < 0.008
    )
    return bool(xy_ok and z_ok)

  def check_unstacked(self, data: mujoco.MjData) -> bool:
    """True when all 3 blocks rest on the table at their original slots."""
    h = self.block_half_size
    for c, slot in BLOCK_SLOTS.items():
      p = data.xpos[self.block_body_ids[c]]
      if np.linalg.norm(p[:2] - np.array(slot)) > 0.025:
        return False
      if abs(p[2] - h) > 0.008:
        return False
    return True
