"""Shared Studio messages for the SO-101 block stacking/unstacking scene."""

from dataclasses import dataclass
from mujoco.studio import messages


@dataclass(frozen=True)
class SceneParamsSnapshot(messages.Snapshot):
  """Live-tunable scene and controller parameters."""

  block_half_size: float = 0.015
  speed_scale: float = 1.0
  auto_loop: bool = True


@dataclass(frozen=True)
class TaskCommandEvent(messages.Event):
  """Discrete user commands from the ViewerPlugin."""

  action: str  # "run_cycle", "stack", "unstack", "home", "reset"


@dataclass(frozen=True)
class TaskStatusSnapshot(messages.Snapshot):
  """Telemetry snapshot sent from SimPlugin to ViewerPlugin."""

  phase: str = "Idle"
  waypoint_idx: int = 0
  total_waypoints: int = 0
  cycle_count: int = 0
  red_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
  green_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
  blue_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
  stacked_ok: bool = False
  unstacked_ok: bool = False
  auto_loop: bool = True
