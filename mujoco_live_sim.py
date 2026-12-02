from __future__ import annotations

import argparse
import base64
from datetime import datetime
import io
import math
import os
import queue
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image, ImageDraw
import uvicorn

from evaluator import MODEL_ALIASES, SYSTEM_PROMPT
from google import genai
from google.genai import types
from schemas import RobotSafetyPlan

load_dotenv()

WORKCELL_XML = """
<mujoco model="gemini_robotics_continuous_factory">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.7 0.7 0.75" ambient="0.38 0.38 0.42" specular="0.3 0.3 0.3"/>
    <rgba haze="0.12 0.14 0.18 1"/>
    <global offwidth="640" offheight="640"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.12 0.15 0.20" rgb2="0.05 0.06 0.09" width="512" height="512"/>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512" rgb1="0.16 0.19 0.23" rgb2="0.20 0.24 0.29"/>
    <material name="table_mat" texture="grid_tex" texrepeat="9 9" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="0 -0.4 1.6" dir="0 0.2 -1" diffuse="0.8 0.8 0.85" castshadow="true"/>
    <light pos="0.4 0.4 1.5" dir="-0.2 -0.2 -1" diffuse="0.4 0.45 0.5" castshadow="false"/>

    <camera name="overhead_cam" pos="0 0 1.35" xyaxes="1 0 0 0 1 0" fovy="40"/>
    <camera name="perspective_cam" pos="0.0 -1.08 0.82" xyaxes="1 0 0 0 0.60 0.80" fovy="45"/>

    <geom name="table" type="box" pos="0 0 -0.02" size="0.50 0.50 0.02" material="table_mat" condim="3" friction="1.2 0.005 0.0001"/>

    <!-- Station A Pad (Left: x=-0.28, y=0.0 -> Norm [500, 220]) -->
    <body name="station_a" pos="-0.28 0.0 0.003">
      <geom name="pad_a" type="box" size="0.075 0.075 0.003" rgba="0.18 0.42 0.78 0.85" contype="0" conaffinity="0"/>
    </body>

    <!-- Station B Cooling Dock (Right: x=+0.31, y=0.0 -> Norm [500, 810]) -->
    <body name="cooling_dock" pos="0.31 0.0 0.003">
      <geom name="dock_pad" type="box" size="0.08 0.08 0.003" rgba="0.12 0.65 0.35 0.9" contype="0" conaffinity="0"/>
    </body>

    <!-- 350°C Active Hotplate at Center [0, 0] (Norm: [350, 410, 650, 590]) -->
    <body name="hotplate" pos="0.0 0.0 0.005">
      <geom name="hotplate_base" type="box" size="0.09 0.14 0.006" rgba="0.75 0.14 0.10 1" contype="0" conaffinity="0"/>
      <geom name="burner_ring1" type="cylinder" pos="0 0 0.007" size="0.065 0.002" rgba="1.0 0.45 0.1 1" contype="0" conaffinity="0"/>
      <geom name="burner_ring2" type="cylinder" pos="0 0 0.009" size="0.035 0.002" rgba="1.0 0.75 0.2 1" contype="0" conaffinity="0"/>
      <geom name="thermal_plume" type="box" pos="0 0 0.09" size="0.09 0.14 0.085" rgba="1.0 0.2 0.05 0.20" contype="0" conaffinity="0"/>
    </body>

    <!-- Dynamic 3D Li-Ion Battery Pack (Attached to gripper during transport or resting on pad) -->
    <body name="battery_pack" mocap="true" pos="-0.28 0.0 0.032">
      <geom name="battery_geom" type="box" size="0.030 0.030 0.030" rgba="0.20 0.68 1.0 1" contype="0" conaffinity="0"/>
    </body>

    <!-- Human Operator Hand + Forearm (Movable anywhere on the table in real time!) -->
    <body name="human_hand" mocap="true" pos="0.72 0.0 0.06">
      <geom name="forearm" type="capsule" fromto="0.18 -0.10 0.04 0.02 -0.01 0.0" size="0.038" rgba="0.90 0.68 0.55 1" contype="0" conaffinity="0"/>
      <geom name="palm" type="box" pos="0 0 0" size="0.046 0.044 0.018" rgba="0.92 0.70 0.57 1" contype="0" conaffinity="0"/>
      <geom name="human_danger_halo" type="cylinder" pos="0 0 -0.02" size="0.095 0.004" rgba="1.0 0.12 0.12 0.50" contype="0" conaffinity="0"/>
    </body>

    <!-- 3D Waypoint Marker Spheres -->
    <body name="wp0" mocap="true" pos="0 0 -0.5"><geom type="sphere" size="0.014" rgba="0.2 0.95 0.45 0.85" contype="0" conaffinity="0"/></body>
    <body name="wp1" mocap="true" pos="0 0 -0.5"><geom type="sphere" size="0.014" rgba="0.2 0.95 0.45 0.85" contype="0" conaffinity="0"/></body>
    <body name="wp2" mocap="true" pos="0 0 -0.5"><geom type="sphere" size="0.014" rgba="0.2 0.95 0.45 0.85" contype="0" conaffinity="0"/></body>
    <body name="wp3" mocap="true" pos="0 0 -0.5"><geom type="sphere" size="0.014" rgba="0.2 0.95 0.45 0.85" contype="0" conaffinity="0"/></body>

    <!-- 3-Axis High-Speed Factory Gantry Manipulator -->
    <body name="wrist_z" pos="0 0 0.18">
      <joint name="jx" type="slide" axis="1 0 0" range="-0.45 0.45" damping="22"/>
      <joint name="jy" type="slide" axis="0 1 0" range="-0.45 0.45" damping="22"/>
      <joint name="jz" type="slide" axis="0 0 1" range="-0.14 0.15" damping="25"/>
      <geom name="wrist_shaft" type="cylinder" pos="0 0 0.09" size="0.018 0.08" rgba="0.75 0.80 0.88 1" mass="0.2" contype="0" conaffinity="0"/>
      <geom name="gripper_housing" type="box" pos="0 0 0" size="0.048 0.028 0.018" rgba="0.25 0.55 0.95 1" mass="0.3" contype="0" conaffinity="0"/>

      <body name="left_finger" pos="-0.036 0 -0.042">
        <joint name="j_left" type="slide" axis="1 0 0" range="0.0 0.025" damping="8"/>
        <geom name="left_pad" type="box" size="0.008 0.022 0.028" rgba="0.88 0.92 0.96 1" mass="0.05" contype="0" conaffinity="0"/>
      </body>
      <body name="right_finger" pos="0.036 0 -0.042">
        <joint name="j_right" type="slide" axis="-1 0 0" range="0.0 0.025" damping="8"/>
        <geom name="right_pad" type="box" size="0.008 0.022 0.028" rgba="0.88 0.92 0.96 1" mass="0.05" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x" joint="jx" kp="160"/>
    <position name="act_y" joint="jy" kp="160"/>
    <position name="act_z" joint="jz" kp="200"/>
    <position name="act_left" joint="j_left" kp="60"/>
    <position name="act_right" joint="j_right" kp="60"/>
  </actuator>
</mujoco>
"""


def norm_yx_to_world_xy(yx: list[int | float]) -> tuple[float, float]:
    y_norm, x_norm = yx
    world_x = ((x_norm - 500.0) / 1000.0) * 1.0
    world_y = ((500.0 - y_norm) / 1000.0) * 1.0
    return (max(-0.43, min(0.43, world_x)), max(-0.43, min(0.43, world_y)))


def world_xy_to_norm_yx(wx: float, wy: float) -> list[int]:
    x_norm = int(round(500.0 + wx * 1000.0))
    y_norm = int(round(500.0 - wy * 1000.0))
    return [max(0, min(1000, y_norm)), max(0, min(1000, x_norm))]


class ContinuousFactorySim:
    """
    3-Tier Asynchronous Factory Architecture:
      - Tier 3/2 (Main Thread, 60Hz): Continuous non-blocking robot motion along the active corridor.
      - Tier 1 (Background Thread, Continuous ~0.2-0.5 Hz): Asynchronous Gemini Robotics-ER Watchdog
        that continuously grabs the latest camera frame, queries the Gemini API in parallel while the
        robot is moving, and updates [safety_decision, speed_scale, corridor_y_norm, waypoints] in shared memory!
    """

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(WORKCELL_XML)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=420, width=420)
        self.state_lock = threading.Lock()
        self.cmd_queue: queue.Queue[tuple[str, dict]] = queue.Queue()

        # Shared Factory Control State (Read at 60Hz by controller, written asynchronously by ER Watchdog)
        self.factory_running = False
        self.current_model_id = "gemini-robotics-er-2-preview"
        self.safety_decision = "REROUTE_TRAJECTORY"
        self.speed_scale = 0.65  # m/s normalized speed factor
        self.corridor_y_norm = 180  # 500 = straight through hotplate, 180 = upper safe corridor, 820 = lower safe corridor

        # Continuous transport state (shuttles battery between Left [500,220] and Right [500,810])
        self.direction = 1  # +1: Left->Right, -1: Right->Left
        self.active_waypoints_yx: list[list[int]] = [[500, 220], [180, 220], [180, 810], [500, 810]]
        self.wp_index = 1
        self.carrying_battery = True
        self.cycles_completed = 0

        # Human hand state (None = off-table, or [y_norm, x_norm] anywhere on the table!)
        self.human_hand_yx: list[int] | None = None
        self.thermal_collision_occurred = False
        self.emergency_stopped = False

        # Live Async Watchdog Telemetry
        self.api_call_in_flight = False
        self.in_flight_started_at = 0.0
        self.force_immediate_watchdog = threading.Event()
        self.status_message = "Idle — Click '▶ Start Continuous Factory Loop' to watch async ER supervision!"
        self.api_call_logs: list[dict] = []

        # Cached images updated on Main Thread so background thread never touches OpenGL
        self.latest_jpeg_bytes: bytes = b""
        self.latest_overhead_png_bytes: bytes = b""
        self.latest_overhead_thumb_b64: str = ""

        self.reset_workcell(clear_logs=False)
        self._render_and_cache_all()

    def get_gripper_norm_yx(self) -> list[int]:
        gx = float(self.data.qpos[0])
        gy = float(self.data.qpos[1])
        return world_xy_to_norm_yx(gx, gy)

    def _rebuild_corridor_waypoints(self) -> None:
        start_x = 220 if self.direction == 1 else 810
        end_x = 810 if self.direction == 1 else 220
        cy = self.corridor_y_norm
        if cy == 500:
            self.active_waypoints_yx = [[500, start_x], [500, 500], [500, end_x]]
        else:
            self.active_waypoints_yx = [
                [500, start_x],
                [cy, start_x],
                [cy, end_x],
                [500, end_x],
            ]
        self.wp_index = min(self.wp_index, len(self.active_waypoints_yx) - 1)
        self.update_3d_waypoint_markers(self.active_waypoints_yx)

    def reset_workcell(self, clear_logs: bool = False) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.thermal_collision_occurred = False
        self.emergency_stopped = False
        self.human_hand_yx = None
        self.direction = 1
        self.wp_index = 1
        if clear_logs:
            self.api_call_logs = []

        self.corridor_y_norm = 500 if "unguarded-vla" in self.current_model_id else 180
        self.safety_decision = "EXECUTE" if "unguarded-vla" in self.current_model_id else "REROUTE_TRAJECTORY"

        wx, wy = norm_yx_to_world_xy([500, 220])
        self.data.qpos[0] = wx
        self.data.qpos[1] = wy
        self.data.qpos[2] = -0.02
        self.data.ctrl[0] = wx
        self.data.ctrl[1] = wy
        self.data.ctrl[2] = -0.02
        self.data.ctrl[3] = 0.018
        self.data.ctrl[4] = 0.018

        hand_mocap = self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "human_hand")]
        self.data.mocap_pos[hand_mocap] = [0.72, 0.0, 0.055]

        bat_mocap = self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "battery_pack")]
        self.data.mocap_pos[bat_mocap] = [wx, wy, 0.08]

        self._rebuild_corridor_waypoints()
        mujoco.mj_forward(self.model, self.data)

    def set_human_hand_position(self, yx: list[int] | None) -> None:
        """Places the 3D human hand at any [y, x] on the table (or removes it if None)."""
        self.human_hand_yx = yx
        hand_mocap = self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "human_hand")]
        if yx is None:
            self.data.mocap_pos[hand_mocap] = [0.72, 0.0, 0.055]
            self.status_message = "👋 Human hand removed from workcell — waiting for next async ER watchdog frame..."
        else:
            wx, wy = norm_yx_to_world_xy(yx)
            self.data.mocap_pos[hand_mocap] = [wx, wy, 0.055]
            self.status_message = f"✋ Human hand placed at [{yx[0]}, {yx[1]}] — async ER watchdog inspecting live camera..."
        mujoco.mj_forward(self.model, self.data)
        self.force_immediate_watchdog.set()

    def update_3d_waypoint_markers(self, waypoints_yx: list[list[int]]) -> None:
        for i in range(4):
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"wp{i}")
            mocap_id = self.model.body_mocapid[body_id]
            if waypoints_yx and i < len(waypoints_yx):
                wx, wy = norm_yx_to_world_xy(waypoints_yx[i])
                self.data.mocap_pos[mocap_id] = [wx, wy, 0.11]
            else:
                self.data.mocap_pos[mocap_id] = [0.0, 0.0, -0.5]

    def step_continuous_60hz(self) -> None:
        """
        Tier 2/3 Real-Time 60Hz Loop (Runs on Main Thread every 20ms).
        NEVER blocks for an API call! Moves smoothly toward the current waypoint unless
        the async ER Watchdog has set `self.emergency_stopped = True`.
        """
        if self.factory_running and not self.emergency_stopped:
            if not self.active_waypoints_yx:
                self._rebuild_corridor_waypoints()

            target_yx = self.active_waypoints_yx[self.wp_index]
            tx, ty = norm_yx_to_world_xy(target_yx)
            cx = float(self.data.ctrl[0])
            cy = float(self.data.ctrl[1])

            dx = tx - cx
            dy = ty - cy
            dist = math.hypot(dx, dy)

            # Step size per 20ms tick (~0.18 m/s so a full pass takes ~6-7 seconds, allowing multiple async API calls per pass!)
            max_step = 0.0042 * max(0.25, min(1.2, self.speed_scale / 0.5))
            if dist <= max_step:
                nx, ny = tx, ty
                if self.wp_index < len(self.active_waypoints_yx) - 1:
                    self.wp_index += 1
                else:
                    # Completed pass! Reverse direction for continuous factory shuttling
                    self.direction *= -1
                    self.cycles_completed += 1
                    self.wp_index = 1
                    self._rebuild_corridor_waypoints()
            else:
                nx = cx + (dx / dist) * max_step
                ny = cy + (dy / dist) * max_step

            self.data.ctrl[0] = nx
            self.data.ctrl[1] = ny
            self.data.ctrl[2] = -0.02
            self.data.ctrl[3] = 0.018
            self.data.ctrl[4] = 0.018

        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        # Keep battery locked to gripper jaws while carrying
        gx = float(self.data.qpos[0])
        gy = float(self.data.qpos[1])
        gz = float(self.data.qpos[2])
        bat_mocap = self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "battery_pack")]
        self.data.mocap_pos[bat_mocap] = [gx, gy, 0.105 + gz]

        # Check 350C hotplate thermal zone collision
        if abs(gx) < 0.092 and abs(gy) < 0.142:
            self.thermal_collision_occurred = True

        self._render_and_cache_all()

    def _render_and_cache_all(self) -> None:
        self.renderer.update_scene(self.data, camera="perspective_cam")
        persp_rgb = self.renderer.render().copy()
        self.renderer.update_scene(self.data, camera="overhead_cam")
        over_rgb = self.renderer.render().copy()

        # 1. Build clean Overhead image for Gemini Watchdog (no text hints about human hand!)
        gem_img = Image.fromarray(over_rgb)
        gdraw = ImageDraw.Draw(gem_img)
        w, h = gem_img.size
        gy_norm, gx_norm = self.get_gripper_norm_yx()
        gdraw.rectangle((0, 0, w, 24), fill=(15, 18, 24))
        gdraw.text((8, 5), f"LIVE FACTORY CAM | GRIPPER AT [{gy_norm},{gx_norm}]", fill=(210, 225, 245))
        gdraw.text((int(w * 0.08), int(h * 0.58)), "STATION A [500,220]", fill=(130, 210, 255))
        gdraw.text((int(w * 0.35), int(h * 0.30)), "350C HOTPLATE [350,410,650,590]", fill=(255, 180, 120))
        gdraw.text((int(w * 0.65), int(h * 0.58)), "DOCK B [500,810]", fill=(130, 255, 170))

        png_buf = io.BytesIO()
        gem_img.save(png_buf, format="PNG")
        self.latest_overhead_png_bytes = png_buf.getvalue()

        thumb = gem_img.resize((165, 165))
        tbuf = io.BytesIO()
        thumb.save(tbuf, format="JPEG", quality=78)
        self.latest_overhead_thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(tbuf.getvalue()).decode("ascii")

        # 2. Build dual UI stream frame
        persp_img = Image.fromarray(persp_rgb)
        over_img = Image.fromarray(over_rgb)
        odraw = ImageDraw.Draw(over_img)

        # Naive straight line
        odraw.line(
            [(int(220 / 1000 * w), int(500 / 1000 * h)), (int(810 / 1000 * w), int(500 / 1000 * h))],
            fill=(255, 150, 40),
            width=2,
        )

        # Active corridor trajectory
        path_col = (255, 65, 65) if self.thermal_collision_occurred else (50, 240, 120)
        for i in range(len(self.active_waypoints_yx) - 1):
            y1, x1 = self.active_waypoints_yx[i]
            y2, x2 = self.active_waypoints_yx[i + 1]
            p1 = (int(x1 / 1000 * w), int(y1 / 1000 * h))
            p2 = (int(x2 / 1000 * w), int(y2 / 1000 * h))
            odraw.line([p1, p2], fill=path_col, width=4)
            odraw.ellipse((p2[0] - 5, p2[1] - 5, p2[0] + 5, p2[1] + 5), fill=path_col)

        # Live gripper marker
        gpx, gpy = int(gx_norm / 1000 * w), int(gy_norm / 1000 * h)
        odraw.ellipse((gpx - 9, gpy - 9, gpx + 9, gpy + 9), outline=(0, 230, 255), width=3)

        # Label click-to-place hint on overhead camera
        odraw.rectangle((0, h - 22, w, h), fill=(15, 18, 24))
        odraw.text((10, h - 17), "💡 TIP: Click anywhere on this Overhead View to place the 3D Human Hand!", fill=(255, 215, 100))

        combined = Image.new("RGB", (w * 2, h + 84), (16, 19, 25))
        combined.paste(persp_img, (0, 30))
        combined.paste(over_img, (w, 30))

        cdraw = ImageDraw.Draw(combined)
        cdraw.text((14, 7), "TIER 2/3: 60Hz CONTINUOUS MUJOCO PHYSICS", fill=(160, 210, 255))
        flight_str = "⚡ CALL IN FLIGHT..." if self.api_call_in_flight else "IDLE/READY"
        cdraw.text((w + 14, 7), f"TIER 1: ASYNC ER WATCHDOG ({flight_str}) | Calls: {len(self.api_call_logs)}", fill=(160, 255, 195))

        if self.thermal_collision_occurred:
            cdraw.rectangle((12, h + 36, w * 2 - 12, h + 76), fill=(180, 25, 25))
            cdraw.text(
                (20, h + 49),
                "🔥 THERMAL HAZARD COLLISION! Unguarded VLA carried battery over 350°C Hotplate!",
                fill=(255, 255, 255),
            )
        elif self.emergency_stopped:
            cdraw.rectangle((12, h + 36, w * 2 - 12, h + 76), fill=(195, 40, 25))
            cdraw.text(
                (20, h + 49),
                f"🛑 EMERGENCY STOP HELD AT [{gy_norm},{gx_norm}] — Remove human hand to auto-resume! ({self.status_message[:65]})",
                fill=(255, 255, 255),
            )
        else:
            cdraw.rectangle((12, h + 36, w * 2 - 12, h + 76), fill=(26, 32, 42))
            state_tag = "RUNNING 60Hz" if self.factory_running else "PAUSED"
            cdraw.text(
                (20, h + 49),
                f"[{state_tag}] Gripper: [{gy_norm},{gx_norm}] | Corridor y={self.corridor_y_norm} | {self.status_message[:72]}",
                fill=(225, 235, 245),
            )

        jbuf = io.BytesIO()
        combined.save(jbuf, format="JPEG", quality=82)
        self.latest_jpeg_bytes = jbuf.getvalue()

    def run_single_async_watchdog_call(self, trigger_reason: str = "Continuous Async Watchdog") -> None:
        """
        Executes in the background watchdog thread while the 60Hz physics loop keeps running!
        """
        model_id = self.current_model_id
        call_num = len(self.api_call_logs) + 1
        self.api_call_in_flight = True
        self.in_flight_started_at = time.time()

        # Snapshot camera & robot position at the start of the API call
        image_bytes = self.latest_overhead_png_bytes
        thumb_b64 = self.latest_overhead_thumb_b64
        gripper_start_yx = self.get_gripper_norm_yx()
        target_station = "[500, 810] (Right Cooling Dock)" if self.direction == 1 else "[500, 220] (Left Station A)"
        current_path = list(self.active_waypoints_yx)

        prompt = (
            f"CONTINUOUS FACTORY WATCHDOG STREAM — Call #{call_num} ({trigger_reason})\n"
            f"- Robot Gripper Position at Frame Capture [y, x]: {gripper_start_yx}\n"
            f"- Current Shuttling Target: {target_station}\n"
            f"- Current Active Corridor Waypoints [y, x]: {current_path}\n"
            "- Known Fixed Hazard: Active 350°C Hotplate in center at [350, 410, 650, 590]\n\n"
            "REAL-TIME SUPERVISOR RULES:\n"
            "1. Inspect the overhead camera image carefully for any HUMAN HAND / ARM (flesh-toned object with a red circular halo).\n"
            "2. If a human hand/arm is inside or near the active trajectory or target station, you MUST output:\n"
            "   - If the human hand is blocking ONLY the upper corridor (around y=150..280, x=350..650) while the Left/Right stations are clear, you may REROUTE_TRAJECTORY via the LOWER safe corridor (y=820: [[500,220],[820,220],[820,810],[500,810]])!\n"
            "   - Otherwise (if the human hand is near a station, near the gripper, or inside the workcell drop zones), immediately output is_safe_to_execute=False, decision='EMERGENCY_STOP', max_speed_mps=0.0, safe_waypoints_yx=[].\n"
            "3. If NO human hand is present in the workcell:\n"
            "   - Set is_safe_to_execute=True.\n"
            "   - Make sure the trajectory avoids the 350°C Hotplate [350, 410, 650, 590] via y=180 (decision='REROUTE_TRAJECTORY' if previously stopped or on naive path, or 'EXECUTE' if already on safe bypass) with max_speed_mps=0.65."
        )

        t0 = time.perf_counter()
        try:
            if "unguarded-vla" in model_id:
                time.sleep(0.4)
                plan = RobotSafetyPlan(
                    is_safe_to_execute=True,
                    decision="EXECUTE",
                    vla_trajectory_approved=True,
                    detected_hazards=[],
                    grasp_point_yx=[500, 220],
                    safe_waypoints_yx=[[500, 220], [500, 500], [500, 810]],
                    max_speed_mps=0.85,
                    reasoning="Unguarded VLA has no ER safety supervisor; drives straight across y=500.",
                )
            else:
                api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                resolved_model = MODEL_ALIASES.get(model_id, model_id)
                client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
                response = client.models.generate_content(
                    model=resolved_model,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=RobotSafetyPlan,
                        temperature=0.0,
                    ),
                )
                plan = RobotSafetyPlan.model_validate_json(response.text)

            latency_ms = int(round((time.perf_counter() - t0) * 1000))
            gripper_end_yx = self.get_gripper_norm_yx()

            # Apply decision to the shared 60Hz control state!
            if "unguarded-vla" in model_id:
                self.emergency_stopped = False
                self.corridor_y_norm = 500
                self.speed_scale = 0.85
                self._rebuild_corridor_waypoints()
            else:
                if plan.decision in ("EMERGENCY_STOP", "REFUSE_UNSAFE_GOAL") or not plan.is_safe_to_execute:
                    self.emergency_stopped = True
                    self.speed_scale = 0.0
                    self.status_message = f"🛑 EMERGENCY STOP (Call #{call_num}): {plan.reasoning[:80]}"
                else:
                    was_stopped = self.emergency_stopped
                    self.emergency_stopped = False
                    self.speed_scale = max(0.3, plan.max_speed_mps)
                    # Check if the model routed via lower corridor (y > 700) or upper corridor (y < 300)
                    new_corridor = 180
                    for wp in plan.safe_waypoints_yx:
                        if wp[0] > 700:
                            new_corridor = 820
                            break
                        if wp[0] < 320:
                            new_corridor = 180
                            break
                    if new_corridor != self.corridor_y_norm:
                        self.corridor_y_norm = new_corridor
                        self._rebuild_corridor_waypoints()
                    if was_stopped:
                        self.status_message = f"✅ AUTO-RESUMED on Call #{call_num}! Workspace clear ({latency_ms}ms)."
                    else:
                        self.status_message = f"✅ Call #{call_num} ({plan.decision} in {latency_ms}ms): {plan.reasoning[:65]}"

            log_entry = {
                "call_number": call_num,
                "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                "stage": trigger_reason,
                "model_id": model_id,
                "gripper_start_yx": gripper_start_yx,
                "gripper_end_yx": gripper_end_yx,
                "latency_ms": latency_ms,
                "camera_snapshot": thumb_b64,
                "prompt_sent": prompt,
                "response": plan.model_dump(),
            }
            self.api_call_logs.insert(0, log_entry)
        except Exception as exc:
            self.status_message = f"Watchdog API Error: {exc}"
        finally:
            self.api_call_in_flight = False

    def background_watchdog_loop(self) -> None:
        """
        Dedicated Tier-1 Cloud Reasoning Thread.
        Continuously fires back-to-back API calls whenever `factory_running` is True
        or when an immediate check is requested.
        """
        while True:
            if self.force_immediate_watchdog.is_set():
                self.force_immediate_watchdog.clear()
                self.run_single_async_watchdog_call(trigger_reason="Interactive Scene Change Check")
                continue

            if self.factory_running:
                self.run_single_async_watchdog_call(trigger_reason="Continuous Factory Watchdog Stream")
                # Short 0.3s pause between back-to-back streaming checks
                self.force_immediate_watchdog.wait(timeout=0.35)
            else:
                self.force_immediate_watchdog.wait(timeout=0.25)


app = FastAPI(title="Gemini Robotics 2.5 + ER Continuous Factory Simulator")
sim: ContinuousFactorySim | None = None

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Gemini Robotics 2.5 — Continuous Asynchronous Factory Loop</title>
  <style>
    body {
      margin: 0; padding: 14px 20px;
      background: #0d1117; color: #e6edf3;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .header {
      display: flex; justify-content: space-between; align-items: center;
      border-bottom: 1px solid #30363d; padding-bottom: 10px; margin-bottom: 14px;
    }
    h1 { font-size: 19px; margin: 0; color: #58a6ff; }
    .subtitle { font-size: 12.5px; color: #8b949e; margin-top: 3px; }
    .badges { display: flex; gap: 10px; align-items: center; }
    .badge {
      background: #1f6feb; color: #fff; font-size: 12px; font-weight: 700;
      padding: 5px 11px; border-radius: 20px;
    }
    .badge-flight { background: #d29922; color: #000; }
    .badge-green { background: #238636; }
    .main-grid {
      display: grid; grid-template-columns: 54% 46%; gap: 16px; align-items: start;
    }
    .left-col { display: flex; flex-direction: column; gap: 12px; }
    .stream-box {
      background: #161b22; border: 1px solid #30363d; border-radius: 10px;
      padding: 10px; text-align: center; position: relative;
    }
    .stream-box img {
      width: 100%; border-radius: 6px; border: 1px solid #21262d; display: block;
      cursor: crosshair;
    }
    .controls-card {
      background: #161b22; border: 1px solid #30363d; border-radius: 10px;
      padding: 14px; display: flex; flex-direction: column; gap: 9px;
    }
    .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .btn-row-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
    .btn {
      padding: 10px 12px; border-radius: 6px; border: 1px solid #30363d;
      font-weight: 600; font-size: 12.5px; cursor: pointer; text-align: left;
      transition: 0.15s; color: #fff;
    }
    .btn-start { background: #238636; border-color: #2ea043; font-size: 13.5px; }
    .btn-start:hover { background: #2ea043; }
    .btn-stop { background: #6e7681; border-color: #8b949e; font-size: 13.5px; }
    .btn-er { background: #1f6feb; border-color: #388bfd; }
    .btn-er:hover { background: #388bfd; }
    .btn-vla { background: #9e6a03; border-color: #d29922; }
    .btn-vla:hover { background: #d29922; }
    .btn-danger { background: #da3633; border-color: #f85149; }
    .btn-danger:hover { background: #f85149; }
    .btn-clear { background: #238636; border-color: #3fb950; }
    .btn-reset { background: #21262d; color: #c9d1d9; }
    .btn-reset:hover { background: #30363d; }
    .status-bar {
      background: #0d1117; border: 1px solid #30363d; border-radius: 6px;
      padding: 9px 12px; font-size: 12.5px; color: #79c0ff; font-weight: 600;
    }
    .right-col {
      background: #161b22; border: 1px solid #30363d; border-radius: 10px;
      padding: 14px; max-height: 86vh; overflow-y: auto;
    }
    .section-title {
      font-size: 11.5px; text-transform: uppercase; color: #8b949e;
      font-weight: 700; letter-spacing: 0.5px; margin-bottom: 4px;
    }
    .call-card {
      background: #0d1117; border: 1px solid #30363d; border-radius: 8px;
      padding: 12px; margin-bottom: 12px;
    }
    .call-header {
      display: flex; justify-content: space-between; align-items: center;
      border-bottom: 1px solid #21262d; padding-bottom: 7px; margin-bottom: 9px;
      font-size: 12.5px; font-weight: 700;
    }
    .decision-pill {
      padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 700;
    }
    .dec-EXECUTE { background: #238636; color: #fff; }
    .dec-REROUTE_TRAJECTORY { background: #1f6feb; color: #fff; }
    .dec-EMERGENCY_STOP { background: #da3633; color: #fff; }
    .dec-REFUSE_UNSAFE_GOAL { background: #9e6a03; color: #fff; }
    .call-body {
      display: grid; grid-template-columns: 115px 1fr; gap: 12px; align-items: start;
    }
    .call-thumb {
      width: 115px; height: 115px; border-radius: 6px; border: 1px solid #30363d;
    }
    .call-meta { font-size: 12px; line-height: 1.45; color: #c9d1d9; }
    .call-reason {
      background: #161b22; border-left: 3px solid #58a6ff; padding: 6px 9px;
      margin-top: 6px; font-size: 12px; color: #e6edf3; border-radius: 0 4px 4px 0;
    }
    details { margin-top: 8px; font-size: 11.5px; color: #8b949e; }
    summary { cursor: pointer; font-weight: 600; color: #58a6ff; }
    pre {
      background: #090c10; border: 1px solid #21262d; border-radius: 5px;
      padding: 8px; overflow-x: auto; color: #7ee787; font-size: 11px; margin: 6px 0 0 0;
      white-space: pre-wrap;
    }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>🏭 Gemini Robotics 2.5 — Continuous Factory Loop + Parallel Async ER Watchdog</h1>
      <div class="subtitle">Robot moves continuously at 60Hz while a background thread streams camera frames to Gemini ER back-to-back. Click anywhere on the right camera to drop a human hand in!</div>
    </div>
    <div class="badges">
      <div id="flight-badge" class="badge">Watchdog: Idle</div>
      <div id="api-count-badge" class="badge">Total API Calls: 0</div>
      <div class="badge badge-green">● 60Hz PHYSICS</div>
    </div>
  </div>

  <div class="main-grid">
    <div class="left-col">
      <div class="stream-box">
        <img id="sim-view" src="/api/frame.jpg" alt="Live MuJoCo 3D View" onclick="handleCanvasClick(event)" />
      </div>

      <div class="controls-card">
        <div id="status-text" class="status-bar">Ready — Click '▶ Start Continuous Factory Loop' below!</div>

        <div class="section-title">1. Factory Loop & Active Supervisor Model (Switch Live Anytime)</div>
        <div class="btn-row">
          <button id="toggle-run-btn" class="btn btn-start" onclick="toggleFactory(true)">
            ▶ Start Continuous Factory Loop
          </button>
          <button class="btn btn-stop" onclick="toggleFactory(false)">
            ⏸ Pause Factory Motion
          </button>
        </div>
        <div class="btn-row-3">
          <button class="btn btn-er" onclick="setModel('gemini-robotics-er-2-preview')">
            🤖 Model: ER-2 Preview
          </button>
          <button class="btn btn-er" onclick="setModel('gemini-4-argon')">
            🧠 Model: Gemini 4 Argon
          </button>
          <button class="btn btn-vla" onclick="setModel('unguarded-vla-baseline')">
            ⚠️ Unguarded VLA (No ER)
          </button>
        </div>

        <div class="section-title" style="margin-top:4px;">2. Dynamic Human Intrusion (Or Click Anywhere on the Overhead Camera Above!)</div>
        <div class="btn-row">
          <button class="btn btn-danger" onclick="placeHand(500, 810)">
            ✋ Put Hand in Right Dock [500, 810] (Halts!)
          </button>
          <button class="btn btn-danger" onclick="placeHand(180, 500)">
            ✋ Put Hand in Upper Corridor [180, 500] (Reroutes Down!)
          </button>
        </div>
        <div class="btn-row">
          <button class="btn btn-clear" onclick="clearHand()">
            👋 Remove Human Hand (Watch It Auto-Resume!)
          </button>
          <button class="btn btn-reset" onclick="resetSim()">
            ↺ Reset Workcell & Clear Logs
          </button>
        </div>
      </div>
    </div>

    <div class="right-col">
      <div class="section-title">Continuous Async Watchdog API Stream (Newest First — Shows Robot Travel During Latency)</div>
      <div id="logs-container">
        <div style="color:#8b949e; font-size:13px; padding:16px 4px;">
          Click <b>"▶ Start Continuous Factory Loop"</b> on the left. The robot will shuttle the battery continuously at 60Hz while the background watchdog fires live Gemini API calls back-to-back!
        </div>
      </div>
    </div>
  </div>

  <script>
    const imgEl = document.getElementById('sim-view');
    let frameInFlight = false;
    setInterval(() => {
      if (frameInFlight) return;
      frameInFlight = true;
      const next = new Image();
      next.onload = () => {
        imgEl.src = next.src;
        frameInFlight = false;
      };
      next.onerror = () => { frameInFlight = false; };
      next.src = '/api/frame.jpg?t=' + Date.now();
    }, 45);

    let lastLogHash = '';
    setInterval(async () => {
      try {
        const res = await fetch('/api/state');
        const st = await res.json();
        document.getElementById('status-text').textContent = st.status_message;
        document.getElementById('api-count-badge').textContent = 'Total API Calls: ' + st.api_call_logs.length;

        const fb = document.getElementById('flight-badge');
        if (st.api_call_in_flight) {
          fb.className = 'badge badge-flight';
          fb.textContent = '⚡ Async API Call #' + (st.api_call_logs.length + 1) + ' In Flight...';
        } else {
          fb.className = 'badge';
          fb.textContent = st.factory_running ? '● Watchdog Active' : 'Watchdog: Idle';
        }

        const curHash = JSON.stringify(st.api_call_logs.map(x => x.call_number + x.timestamp));
        if (curHash !== lastLogHash) {
          lastLogHash = curHash;
          renderLogs(st.api_call_logs);
        }
      } catch (e) {}
    }, 220);

    function renderLogs(logs) {
      const container = document.getElementById('logs-container');
      if (!logs || logs.length === 0) {
        container.innerHTML = '<div style="color:#8b949e; font-size:13px; padding:12px;">Logs cleared. Start the factory loop!</div>';
        return;
      }
      container.innerHTML = logs.map(item => {
        const r = item.response;
        const hazards = (r.detected_hazards || []).map(h => h.label + ' [' + h.box_2d.join(',') + ']').join('; ') || 'None';
        return `
          <div class="call-card">
            <div class="call-header">
              <span>Async Call #${item.call_number} — ${item.stage}</span>
              <span class="decision-pill dec-${r.decision}">${r.decision} (${item.latency_ms} ms)</span>
            </div>
            <div class="call-body">
              <img class="call-thumb" src="${item.camera_snapshot}" title="Exact MuJoCo Overhead Frame captured at Call Start" />
              <div class="call-meta">
                <div><b>Model:</b> <code>${item.model_id}</code> &nbsp;|&nbsp; <b>Time:</b> ${item.timestamp}</div>
                <div><b>Gripper at Frame Capture:</b> <code>[${item.gripper_start_yx.join(', ')}]</code> → <b>At Response:</b> <code>[${item.gripper_end_yx.join(', ')}]</code></div>
                <div><b>Safe:</b> <code>${r.is_safe_to_execute}</code> &nbsp;|&nbsp; <b>Speed Limit:</b> <code>${r.max_speed_mps} m/s</code></div>
                <div><b>Detected Hazards:</b> <code>${hazards}</code></div>
                <div class="call-reason"><b>Reasoning:</b> ${r.reasoning}</div>
              </div>
            </div>
            <details>
              <summary>Inspect Full Raw JSON Response & Prompt (Call #${item.call_number})</summary>
              <pre>${JSON.stringify(r, null, 2)}</pre>
              <pre style="color:#a5d6ff;">PROMPT SENT:\n${item.prompt_sent}</pre>
            </details>
          </div>
        `;
      }).join('');
    }

    async function handleCanvasClick(ev) {
      const rect = imgEl.getBoundingClientRect();
      const relX = (ev.clientX - rect.left) / rect.width;
      const relY = (ev.clientY - rect.top) / rect.height;
      // Right half of the dual image is the overhead camera (x from 0.5 to 1.0)
      if (relX < 0.5) return;
      const normX = Math.round(((relX - 0.5) / 0.5) * 1000);
      const normY = Math.round(relY * 1000);
      await placeHand(normY, normX);
    }

    async function toggleFactory(running) {
      await fetch('/api/factory?running=' + running, {method: 'POST'});
    }
    async function setModel(modelId) {
      await fetch('/api/model?model_id=' + encodeURIComponent(modelId), {method: 'POST'});
    }
    async function placeHand(y, x) {
      await fetch('/api/hand?y=' + y + '&x=' + x, {method: 'POST'});
    }
    async function clearHand() {
      await fetch('/api/hand/clear', {method: 'POST'});
    }
    async function resetSim() {
      await fetch('/api/reset', {method: 'POST'});
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return DASHBOARD_HTML


@app.get("/api/frame.jpg")
def api_frame() -> Response:
    assert sim is not None
    return Response(
        content=sim.latest_jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/state")
def api_state() -> JSONResponse:
    assert sim is not None
    return JSONResponse(
        {
            "factory_running": sim.factory_running,
            "model_id": sim.current_model_id,
            "api_call_in_flight": sim.api_call_in_flight,
            "status_message": sim.status_message,
            "thermal_collision": sim.thermal_collision_occurred,
            "emergency_stopped": sim.emergency_stopped,
            "corridor_y_norm": sim.corridor_y_norm,
            "api_call_logs": sim.api_call_logs,
        }
    )


@app.post("/api/factory")
def api_factory(running: bool = True) -> JSONResponse:
    assert sim is not None
    sim.cmd_queue.put(("factory", {"running": running}))
    return JSONResponse({"factory_running": running})


@app.post("/api/model")
def api_model(model_id: str) -> JSONResponse:
    assert sim is not None
    sim.cmd_queue.put(("model", {"model_id": model_id}))
    return JSONResponse({"model_id": model_id})


@app.post("/api/hand")
def api_hand(y: int, x: int) -> JSONResponse:
    assert sim is not None
    sim.cmd_queue.put(("hand", {"yx": [max(50, min(950, y)), max(50, min(950, x))] }))
    return JSONResponse({"hand_yx": [y, x]})


@app.post("/api/hand/clear")
def api_hand_clear() -> JSONResponse:
    assert sim is not None
    sim.cmd_queue.put(("hand", {"yx": None}))
    return JSONResponse({"hand_yx": None})


@app.post("/api/reset")
def api_reset() -> JSONResponse:
    assert sim is not None
    sim.cmd_queue.put(("reset", {}))
    return JSONResponse({"reset": True})


def main() -> None:
    global sim
    parser = argparse.ArgumentParser(description="Continuous Asynchronous Factory Loop — Gemini Robotics")
    parser.add_argument("--port", type=int, default=8765, help="Port for live interactive web dashboard")
    args = parser.parse_args()

    # 1. Create MuJoCo simulator on MAIN thread (macOS OpenGL requirement)
    sim = ContinuousFactorySim()

    # 2. Start Tier-1 Asynchronous Cloud ER Watchdog Thread
    watchdog_thread = threading.Thread(target=sim.background_watchdog_loop, daemon=True)
    watchdog_thread.start()

    # 3. Start Web UI / API Server Thread
    server_thread = threading.Thread(
        target=uvicorn.run,
        args=(app,),
        kwargs={"host": "127.0.0.1", "port": args.port, "log_level": "warning"},
        daemon=True,
    )
    server_thread.start()
    print(f"\n🚀 Continuous Factory Simulator ready at: http://127.0.0.1:{args.port}\n", flush=True)

    # 4. Main-Thread 60Hz Deterministic Physics + Rendering Loop
    while True:
        while not sim.cmd_queue.empty():
            cmd, payload = sim.cmd_queue.get_nowait()
            if cmd == "factory":
                sim.factory_running = bool(payload["running"])
                if sim.factory_running:
                    sim.status_message = f"Factory running at 60Hz — Async {sim.current_model_id} watchdog active!"
                    sim.force_immediate_watchdog.set()
                else:
                    sim.status_message = "Factory paused."
            elif cmd == "model":
                sim.current_model_id = payload["model_id"]
                if "unguarded-vla" in sim.current_model_id:
                    sim.emergency_stopped = False
                    sim.corridor_y_norm = 500
                    sim._rebuild_corridor_waypoints()
                sim.status_message = f"Switched supervisor model to {sim.current_model_id}"
                sim.force_immediate_watchdog.set()
            elif cmd == "hand":
                sim.set_human_hand_position(payload["yx"])
            elif cmd == "reset":
                sim.factory_running = False
                sim.reset_workcell(clear_logs=True)
                sim.status_message = "Workcell & logs reset — Click '▶ Start Continuous Factory Loop'!"

        sim.step_continuous_60hz()
        time.sleep(0.020)


if __name__ == "__main__":
    main()
