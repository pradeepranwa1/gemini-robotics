"""Viewer-thread Dear ImGui plugin for the SO-101 RGB block stacking scene."""

from pathlib import Path
import sys
from mujoco.studio import messages, plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
  sys.path.insert(0, str(_HERE))

from messages import SceneParamsSnapshot, TaskCommandEvent, TaskStatusSnapshot


class So101StackingViewer(plugin.ViewerPlugin):
  """Dear ImGui control & telemetry panel for SO-101 stacking/unstacking."""

  block_size_mm: float = 30.0
  speed_scale: float = 1.0
  auto_loop: bool = True
  _status: TaskStatusSnapshot = TaskStatusSnapshot()

  @messages.handler
  def on_task_status(self, snapshot: TaskStatusSnapshot) -> None:
    self._status = snapshot
    self.auto_loop = snapshot.auto_loop

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> bool:
    if imgui.Begin("SO-101 Block Stacking###So101StackingPanel"):
      self._build_status_gui()
      imgui.Separator()
      self._build_controls_gui()
      imgui.Separator()
      self._build_params_gui()
    imgui.End()
    return False

  def _build_status_gui(self) -> None:
    st = self._status
    flags = int(imgui.TableFlags.SizingStretchProp) | int(
        imgui.TableFlags.NoPadOuterX
    )
    if imgui.BeginTable("##status_table", 2, flags):
      imgui.TableSetupColumn("Key", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn("Val", int(imgui.TableColumnFlags.WidthStretch))

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.TextUnformatted("Phase:")
      imgui.TableNextColumn()
      imgui.TextUnformatted(st.phase)

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.TextUnformatted("Cycles:")
      imgui.TableNextColumn()
      imgui.TextUnformatted(str(st.cycle_count))

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.TextUnformatted("State:")
      imgui.TableNextColumn()
      if st.stacked_ok:
        imgui.TextUnformatted("STACKED (R < G < B)")
      elif st.unstacked_ok:
        imgui.TextUnformatted("UNSTACKED (On Slots)")
      else:
        imgui.TextUnformatted("In Transit")

      for name, pos in (
          ("Red", st.red_pos),
          ("Green", st.green_pos),
          ("Blue", st.blue_pos),
      ):
        imgui.TableNextRow()
        imgui.TableNextColumn()
        imgui.TextUnformatted(f"{name} (mm):")
        imgui.TableNextColumn()
        imgui.TextUnformatted(
            f"({pos[0]*1000:.1f}, {pos[1]*1000:.1f}, {pos[2]*1000:.1f})"
        )

      imgui.EndTable()

  def _build_controls_gui(self) -> None:
    if imgui.Button("Stack + Unstack###RunCycleBtn"):
      self.viewer.send_to_sim(TaskCommandEvent(action="run_cycle"))
    imgui.SameLine()
    if imgui.Button("Stack Only###StackOnlyBtn"):
      self.viewer.send_to_sim(TaskCommandEvent(action="stack"))
    imgui.SameLine()
    if imgui.Button("Unstack Only###UnstackOnlyBtn"):
      self.viewer.send_to_sim(TaskCommandEvent(action="unstack"))

    if imgui.Button("Home###HomeBtn"):
      self.viewer.send_to_sim(TaskCommandEvent(action="home"))
    imgui.SameLine()
    if imgui.Button("Reset Scene###ResetBtn"):
      self.viewer.send_to_sim(TaskCommandEvent(action="reset"))

  def _build_params_gui(self) -> None:
    changed = False
    flags = int(imgui.TableFlags.SizingStretchProp) | int(
        imgui.TableFlags.NoPadOuterX
    )
    if imgui.BeginTable("##params_table", 2, flags):
      imgui.TableSetupColumn("Label", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn("Control", int(imgui.TableColumnFlags.WidthStretch))

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Auto-Loop:")
      imgui.TableNextColumn()
      c_loop, self.auto_loop = imgui.Checkbox("##auto_loop", self.auto_loop)
      changed = changed or c_loop

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Speed:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c_spd, self.speed_scale = imgui.SliderFloat(
          "##speed_scale", self.speed_scale, 0.4, 2.5, "%.2fx"
      )
      changed = changed or c_spd

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Block Size:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      c_sz, self.block_size_mm = imgui.SliderFloat(
          "##block_size_mm", self.block_size_mm, 24.0, 34.0, "%.1f mm"
      )
      changed = changed or c_sz

      imgui.EndTable()

    if changed:
      self.viewer.send_to_sim(
          SceneParamsSnapshot(
              block_half_size=0.5 * (self.block_size_mm / 1000.0),
              speed_scale=self.speed_scale,
              auto_loop=self.auto_loop,
          )
      )
