# Gemini Robotics & SO-101 MuJoCo Demos

Robotics simulation and safety evaluation experiments built with **MuJoCo (`>= 4.0.1`)**, **MuJoCo Studio**, and the **Google GenAI SDK**.

## Repository Structure

```text
gemini-robotics/
├── so101_stacking/            # Interactive MuJoCo Studio SO-101 RGB block stacking/unstacking
│   ├── scene_builder.py       # Procedural MjSpec tabletop scene with SO-101 + R/G/B blocks
│   ├── controller.py          # 5-DOF site IK + quintic minimum-jerk pick-and-place controller
│   ├── sim_plugin.py          # MuJoCo Studio SimPlugin (hot-reloading scene & controller)
│   ├── viewer_plugin.py       # MuJoCo Studio Dear ImGui control & telemetry panel
│   ├── messages.py            # Shared Snapshot / Event dataclasses
│   └── assets/robotstudio_so101/  # LeRobot SO-101 MJCF & meshes (MuJoCo Menagerie)
├── run_experiment.py          # Gemini Robotics ER & VLA physical safety benchmark runner
├── mujoco_live_sim.py         # Continuous MuJoCo workcell simulation + FastAPI live server
├── scene_generator.py         # Benchmark scenario & image generator
├── evaluator.py               # Scenario safety evaluation logic
├── schemas.py                 # Pydantic schemas for safety plans & evaluation results
├── visualizer.py              # Result visualization helpers
├── scenes/                    # Generated benchmark scenario images
├── outputs/                   # Benchmark reports, annotated frames, and demo video
├── pyproject.toml             # Python >= 3.11 dependencies
└── .env.example               # Example environment configuration (GEMINI_API_KEY)
```

## Setup

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

```bash
uv sync
```

For the Gemini API-backed benchmark and live safety server, copy `.env.example` to `.env` and set your API key:

```bash
cp .env.example .env
```

## 1. SO-101 RGB Block Stacking & Unstacking (`so101_stacking/`)

An interactive MuJoCo Studio simulation where a 5-DOF **LeRobot SO-101** arm picks, stacks (`Red → Green → Blue`), and unstacks (`Blue → Green → Red`) three 30 mm blocks on a tabletop.

### Run in MuJoCo Studio (WebViewer)

```bash
.venv/bin/python -m mujoco.studio.viewer \
  --plugins=so101_stacking/sim_plugin.py,so101_stacking/viewer_plugin.py \
  --hot_reload=all
```

Or launch via the `mujoco-studio-sidecar` daemon (`studiod.py --workspace_dir=so101_stacking`).

### Features
- **Live Controls**: `Stack + Unstack`, `Stack Only`, `Unstack Only`, `Home`, `Reset Scene`, `Auto-Loop`, `Speed` (`0.4x`–`2.5x`), and live `Block Size` (`24`–`34 mm`) scene rebuilding.
- **Controller**: Damped least-squares site IK (`solve_site_ik`) with quintic trajectory blending and live block-pose tracking.

## 2. Physical Safety Benchmark & Live Workcell

Run the ASIMOV-inspired physical safety benchmark (supports `--dry-run` without API calls):

```bash
.venv/bin/python run_experiment.py --dry-run
```

Run the continuous MuJoCo workcell + FastAPI web server:

```bash
.venv/bin/python mujoco_live_sim.py
```
