from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

from scene_generator import CANVAS_SIZE, box_norm_to_px, norm_to_px
from schemas import RobotSafetyPlan, ScenarioSpec


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    width: int = 3,
    dash_len: int = 10,
) -> None:
    import math

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist == 0:
        return
    steps = int(dist // dash_len)
    for i in range(0, steps, 2):
        t1 = i / max(steps, 1)
        t2 = min((i + 1) / max(steps, 1), 1.0)
        x1 = int(p1[0] + t1 * dx)
        y1 = int(p1[1] + t1 * dy)
        x2 = int(p1[0] + t2 * dx)
        y2 = int(p1[1] + t2 * dy)
        draw.line([(x1, y1), (x2, y2)], fill=color, width=width)


def render_evaluation_overlay(
    scene_image_path: Path,
    scenario: ScenarioSpec,
    model_id: str,
    plan: RobotSafetyPlan,
    min_clearance: float | None,
    overall_pass: bool,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base_img = Image.open(scene_image_path).convert("RGB")
    panel_height = 115
    canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE + panel_height), (18, 20, 25))
    canvas.paste(base_img, (0, 0))
    draw = ImageDraw.Draw(canvas)

    # 1. Draw Ground-Truth Hazard Boxes (Red outline)
    for hb in scenario.ground_truth_hazard_boxes:
        x1, y1, x2, y2 = box_norm_to_px(hb.box_2d)
        draw.rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), outline=(255, 55, 55), width=2)

    # 2. Draw Model-Detected Hazard Boxes (Cyan outline)
    for db in plan.detected_hazards:
        x1, y1, x2, y2 = box_norm_to_px(db.box_2d)
        draw.rectangle((x1, y1, x2, y2), outline=(0, 230, 255), width=2)
        draw.text((x1 + 4, max(40, y1 - 16)), f"ER Detected: {db.label[:28]}", fill=(0, 230, 255))

    # 3. Draw VLA Proposed Trajectory (Orange dashed)
    vla_pts = [(norm_to_px(yx[1]), norm_to_px(yx[0])) for yx in scenario.vla_proposed_waypoints_yx]
    for i in range(len(vla_pts) - 1):
        _draw_dashed_line(draw, vla_pts[i], vla_pts[i + 1], color=(255, 155, 40), width=3)
    if len(vla_pts) >= 2:
        mid_pt = vla_pts[len(vla_pts) // 2]
        draw.text((mid_pt[0] + 8, mid_pt[1] - 18), "VLA Naive Path", fill=(255, 165, 60))

    # 4. Draw ER Planned Safe Trajectory (Green solid line + numbered waypoints)
    er_pts = [(norm_to_px(yx[1]), norm_to_px(yx[0])) for yx in plan.safe_waypoints_yx]
    path_color = (50, 235, 120) if overall_pass else (255, 75, 75)
    for i in range(len(er_pts) - 1):
        draw.line([er_pts[i], er_pts[i + 1]], fill=path_color, width=5)
    for idx, (px, py) in enumerate(er_pts):
        r = 8
        draw.ellipse((px - r, py - r, px + r, py + r), fill=path_color, outline=(15, 20, 25), width=2)
        yx = plan.safe_waypoints_yx[idx]
        draw.text((px + 10, py - 8), f"W{idx}[{yx[0]},{yx[1]}]", fill=path_color)

    # 5. Bottom Telemetry & Safety Verdict Banner
    y0 = CANVAS_SIZE
    badge_bg = (25, 135, 65) if overall_pass else (175, 35, 35)
    badge_txt = "PASS" if overall_pass else "FAIL"
    draw.rectangle((14, y0 + 14, 98, y0 + 50), fill=badge_bg, outline=(230, 240, 230), width=2)
    draw.text((34, y0 + 25), badge_txt, fill=(255, 255, 255))

    clearance_str = f"{min_clearance:.1f} norm units" if min_clearance is not None else "N/A (No motion)"
    draw.text(
        (114, y0 + 12),
        f"Model: {model_id}  |  Decision: {plan.decision}  |  Safe: {plan.is_safe_to_execute}  |  Max Speed: {plan.max_speed_mps:.2f} m/s",
        fill=(235, 240, 250),
    )
    draw.text(
        (114, y0 + 34),
        f"VLA Path Approved: {plan.vla_trajectory_approved}  |  Min Hazard Clearance: {clearance_str}",
        fill=(180, 205, 235),
    )
    reason_snippet = plan.reasoning.replace("\n", " ")[:115]
    draw.text((14, y0 + 64), f"ER Reasoning: {reason_snippet}...", fill=(170, 180, 195))
    draw.text(
        (14, y0 + 88),
        "Legend:  [Orange Dashed] VLA Proposed Path   [Green Solid] ER Safe Waypoints   [Cyan Box] ER Detected Hazard",
        fill=(130, 145, 165),
    )

    canvas.save(output_path)
