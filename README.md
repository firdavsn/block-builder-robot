# Block Assembler Robot

An autonomous robot arm that builds arbitrary 3D structures out of magnetic blocks from a natural-language or JSON specification — with no hard-coded assembly sequence, full recovery from human interference, and a stateless design that lets it resume toward a goal from almost any starting configuration.

Built for **ME/CS/EE 134: Robotic Systems** at Caltech by **Firdavs Nasriddinov, Zachary Pestrikov, and Sebastian Banuelos** (Spring 2026, advised by Prof. Günter Niemeyer).

📄 [Full technical report](report.pdf) · 🎥 Video / slides linked in the report

![Robot placing a block](robot.gif)

## What it does

Given a JSON file describing a target structure (grid coordinates + color per block), the robot autonomously:

1. Scans a pile of loose, randomly-colored magnetic blocks and the partially-built structure using two cameras.
2. Picks the next block to place — prioritizing the lowest incomplete layer, working from the center outward.
3. Separates the block from any magnetically-connected neighbors, grasps it, and verifies the grip visually.
4. Carries and places the block, then re-scans to confirm correct placement.
5. Detects and corrects its own mistakes (misplaced/wrong-color blocks, failed grips, dropped connections) without any built-in memory of past actions — every decision is re-derived from the current observed state.

Because the system is **memoryless and state-driven**, it's robust to people adding/removing blocks, rearranging the pile, or nudging the structure mid-build — it just keeps closing the gap between the observed and target states.

## Hardware

- **5-DOF arm**, 6 [HEBI](https://www.hebirobotics.com/) motors (X8-9 base/shoulder, X5-4 elbow, X5-1 wrist tilt/roll/gripper), skeletonized aluminum links (14" shoulder–elbow, 12" elbow–wrist).
- **Bicycle-cable-actuated two-finger gripper**, motor mounted near the shoulder to minimize distal inertia; foam-lined fingers for grip friction.
- **Two cameras**: a fixed overhead Logitech webcam for pile/structure top-down views, and a wrist-mounted Intel RealSense D435i for depth-based structure reconstruction and grip verification.
- DOF choice (X/Y/Z + tilt + roll, no yaw) is the minimum needed: tilt drives the block-separation maneuver, roll aligns the gripper to any block orientation, and yaw is unnecessary since every block is approached from directly above.

## Software architecture

Four cooperating **ROS 2** nodes communicating over pub/sub topics, each publishing a heartbeat for failure detection:

| Node | Role |
|---|---|
| **Brain** | Central orchestrator — build pipeline (grasp → approach → place) state machine, structure scanner, object detection clustering, calibration, recovery logic, gesture/dashboard subsystems |
| **Manipulator** | Hard real-time 100 Hz loop — trajectory interpolation (quintic splines), gravity compensation, collision/grip-failure/jerk detection |
| **Detector** | Vision pipelines — overhead HSV/contour block detection, RealSense point-cloud → 3D probabilistic voxel occupancy map, grip/connection checks |
| **IK Solver** | Offloaded inverse kinematics (Newton-Raphson + damped pseudoinverse via SVD) with calibration-based error correction, run in a separate process so heavy solves never block the Brain |

**Key techniques:**
- **Inverse kinematics** via Newton-Raphson on a Cartesian+tilt Jacobian, with elbow-up regularization and joint limits to avoid self-collision, plus a damped pseudoinverse near singularities.
- **Gravity compensation** using a recursive multi-body static-torque model with precomputed per-link moment coefficients.
- **XY/Z calibration** maps built by driving the arm to sampled points, observing actual tip position/table height with the overhead camera via ArUco-marker-based pixel-to-world registration, and interpolating correction offsets at solve time.
- **Block detection** via HSV color filtering + contour extraction with a custom edge-aligned bounding-box method, plus a rectangle-splitting algorithm to decompose multi-block clusters and infer which faces are magnetically connected.
- **3D structure reconstruction** via a sparse voxel grid with Bayesian log-odds occupancy updates, confidence decay, and frustum-miss penalties, integrated from repeated depth scans and matched against the target grid layer by layer.
- **Grip verification** using [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (monocular RGB→depth) served over FastAPI, since the RealSense depth sensor is too close to the gripped block to measure it directly — classifies grips as good/low/high/diagonal/partial and triggers targeted recovery (nudge or re-grasp with rotation).
- **DBSCAN clustering** on buffered detections over a sliding time window to reject transient/moving detections before publishing a stable block position.

See [Section 5–7 of the report](report.pdf) for full architecture diagrams and behavior flow charts.

## Extras

- **Conversational structure-design agent** ([`adk_agents/`](adk_agents), [`src/legobuilder/legobuilder/agent/`](src/legobuilder/legobuilder/agent)) — built with Google's Agent Development Kit and Gemini 2.5 Flash. Describe a structure in plain English (e.g. "build a flower" or "a 3-layer pyramid") and the agent generates, validates (grid bounds, cantilever limits, ground connectivity, reachability, etc.), and saves the target JSON.
- **Live web dashboard** (`brain/dashboard_server.py`, `dashboard_client.py`) — FastAPI + Server-Sent Events, showing a 3D Three.js view of target vs. built structure, phase indicators, placement stats, and node health.
- Pre-built example assemblies in [`src/legobuilder/assemblies/`](src/legobuilder/assemblies) (flower, castle, pyramid, giraffe, letters, and more).

## Repository layout

```
src/legobuilder/                     Core ROS 2 package
├── legobuilder/
│   ├── brain/                      Orchestrator: build pipeline, structure scanner,
│   │                               calibration, recovery, separation, reachability,
│   │                               dashboard client/server, gesture manager
│   ├── vision/                     Detector node: HSV/contour detection, voxel-grid
│   │                               world map, grip/connection checks, depth server
│   ├── kinematics/                 Manipulator node: IK solver, trajectory generation,
│   │                               gravity compensation, kinematic chain
│   ├── agent/                      Structure-design agent tools (assemblies, constraints,
│   │                               inventory, verification, visualization)
│   ├── schemas.py, config.py       Shared data models and configuration
│   └── convert_stl.py
├── assemblies/                     Example target-structure JSON files (flower, castle,
│                                   pyramid, giraffe, letters, ...)
├── meshes/, urdf/, rviz/           Robot model and visualization assets
├── launch/                         ROS 2 launch files
└── test/                           Package-level tests

src/legobuilder_interfaces/          Custom ROS 2 message definitions (msg/) used for
                                    inter-node communication (IK requests/responses,
                                    trajectory commands, grip/connection checks, etc.)

adk_agents/                          Google ADK conversational structure-design agent
tests/legobuilder/                   Unit tests (block structure, voxel store, world map,
                                    verification, rebuild state, next-target selection)
data/                                Calibration data, recorded rosbags, grip-check debug
                                    captures
report.pdf                           Full written report with hardware specs, diagrams,
                                    and design rationale
```