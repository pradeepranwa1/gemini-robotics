"""Simulation-thread Studio plugin for SO-101 RGB block stacking/unstacking."""

from pathlib import Path
import sys
import mujoco
from mujoco.studio import messages, plugin

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
  sys.path.insert(0, str(_HERE))

from controller import GRIPPER_OPEN, HOME_ARM_Q, StackUnstackController
from messages import SceneParamsSnapshot, TaskCommandEvent, TaskStatusSnapshot
from scene_builder import SO101_XML_PATH, build_scene_spec


class So101StackingSim(plugin.SimPlugin):
  """Builds the SO-101 stacking scene and runs the pick-and-place controller."""

  block_half_size: float = 0.015
  speed_scale: float = 1.0
  auto_loop: bool = True

  def __init__(self):
    super().__init__()
    self._ctrl: StackUnstackController | None = None
    self._step_counter: int = 0
    self._pending_action: str | None = None

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    spec = build_scene_spec(block_half_size=self.block_half_size)
    watch = [
        str(SO101_XML_PATH),
        str(_HERE / "scene_builder.py"),
        str(_HERE / "controller.py"),
    ]
    self.handle.set_model(spec, watch=watch)
    return True

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    model = event.model
    data = event.data
    ctrl = StackUnstackController(model, block_half_size=self.block_half_size)
    ctrl.auto_loop = self.auto_loop
    ctrl.speed_scale = self.speed_scale

    if data.time < 1e-6:
      data.qpos[ctrl.qpos_idx] = HOME_ARM_Q
      data.qpos[ctrl.gripper_qpos_idx] = GRIPPER_OPEN
      data.ctrl[ctrl.act_idx] = [*HOME_ARM_Q, GRIPPER_OPEN]
      mujoco.mj_forward(model, data)

    self._ctrl = ctrl
    self._step_counter = 0
    if self._pending_action == "stack":
      ctrl.start_stack_only(data)
    elif self._pending_action == "unstack":
      ctrl.start_unstack_only(data)
    elif self._pending_action == "home":
      ctrl.start_home(data)
    elif self.auto_loop or self._pending_action == "run_cycle":
      ctrl.start_full_cycle(data)
    self._pending_action = None
    self._publish_status(data)

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    if self._ctrl is None:
      return
    self._ctrl.step(event.data, event.model.opt.timestep)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    if self._ctrl is None:
      return
    self._step_counter += 1
    if self._step_counter % 4 == 0:
      self._publish_status(event.data)

  @messages.handler
  def on_scene_params(self, snapshot: SceneParamsSnapshot) -> None:
    rebuild = abs(snapshot.block_half_size - self.block_half_size) > 1e-5
    self.block_half_size = snapshot.block_half_size
    self.speed_scale = snapshot.speed_scale
    self.auto_loop = snapshot.auto_loop
    if self._ctrl is not None:
      self._ctrl.speed_scale = self.speed_scale
      self._ctrl.auto_loop = self.auto_loop
    if rebuild:
      self.handle.reload()

  @messages.handler
  def on_task_command(self, event: TaskCommandEvent) -> None:
    if self._ctrl is None:
      return
    if event.action == "reset":
      self._pending_action = "run_cycle" if self.auto_loop else "home"
      self.handle.reload()
      return
    data = self.handle.data
    if event.action == "run_cycle":
      self._ctrl.start_full_cycle(data)
    elif event.action == "stack":
      self._ctrl.auto_loop = False
      self.auto_loop = False
      self._ctrl.start_stack_only(data)
    elif event.action == "unstack":
      self._ctrl.auto_loop = False
      self.auto_loop = False
      self._ctrl.start_unstack_only(data)
    elif event.action == "home":
      self._ctrl.auto_loop = False
      self.auto_loop = False
      self._ctrl.start_home(data)
    self._publish_status(data)

  def _publish_status(self, data: mujoco.MjData) -> None:
    if self._ctrl is None:
      return
    r = tuple(float(v) for v in data.xpos[self._ctrl.block_body_ids["red"]])
    g = tuple(float(v) for v in data.xpos[self._ctrl.block_body_ids["green"]])
    b = tuple(float(v) for v in data.xpos[self._ctrl.block_body_ids["blue"]])
    self.handle.send_to_viewer(
        TaskStatusSnapshot(
            phase=self._ctrl.phase,
            waypoint_idx=self._ctrl.seg_idx,
            total_waypoints=len(self._ctrl.segments),
            cycle_count=self._ctrl.cycle_count,
            red_pos=r,
            green_pos=g,
            blue_pos=b,
            stacked_ok=self._ctrl.check_stacked(data),
            unstacked_ok=self._ctrl.check_unstacked(data),
            auto_loop=self._ctrl.auto_loop,
        )
    )
