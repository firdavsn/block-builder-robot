# Magnetic Block Assembler -- Project Discovery

> **Project**: Magnetic Block Assembler (codebase name: `legobuilder`)
> **Team**: Firdavs, Sebastian, Zach
> **Course**: ME134
> **Status**: Goals 4 milestone complete; pivoting to final project (block assembler)

---

## What This Project Is

A ROS2-based robotic system that autonomously constructs 3D structures from
magnetic cubes. A user provides a natural-language prompt (e.g., "Make a
flower"), an LLM generates a structured assembly plan (JSON), and a 6-DOF robot
arm picks blocks from a randomized pile, places them, and verifies the
construction.

The blocks are **same-size magnetic cubes** in multiple colors. They stick
together magnetically, which creates both the assembly mechanism and a
separation challenge.

---

## Current State of the Code (post-Goals 4)

The codebase reflects four incremental course milestones. The goals4 demo
demonstrated **perception-to-action coordination**: the arm detects flat objects
on a table (disks and strips), plans a trajectory, moves to each object, and
touches/holds at the object location.

### What Works

- **3-DOF control loop** at 100 Hz with gravity compensation and collision
  detection (manipulator node)
- **HSV color-based vision** pipeline: camera frame -> HSV filter -> morphological
  ops -> contour extraction -> shape classification (circle/rectangle)
- **ArUco-based pixel-to-world mapping** using 4 fiducial markers and
  perspective transforms with IDW interpolation
- **Temporal stability filtering** via DBSCAN clustering + moving average
  smoothing to de-noise detections
- **Trajectory planning and execution** with quintic spline interpolation,
  queue-based state management (append front/back/replace), and Newton-Raphson
  inverse kinematics
- **Heartbeat-based health monitoring** between all three nodes
- **Collision detection and recovery** (stop, wait 2s, return to ready position)

### What Does NOT Exist Yet

- **Wrist + gripper control** -- the physical 6-DOF robot has all 6 HEBI motors
  wired and communicating, but only 3 joints (base, shoulder, elbow) are
  commanded by software. The URDF only defines 3 DOF.
- **Gripper actuation** -- a 2-finger wire-driven gripper has been physically
  built but has no software integration
- **Block detection** -- current vision detects flat disks and strips (goals4
  demo objects), not magnetic cubes
- **Depth perception** -- only a single 2D USB camera is used; no depth camera
  integration despite `realsense2_camera` being listed as a dependency
- **LLM assembly planning** -- no AI/prompt-to-JSON pipeline exists
- **Pick-place-verify cycle** -- the brain currently does detect-approach-touch;
  there is no grasp, transport, place, or verify logic
- **Block separation strategies** -- no tilt/push motions for breaking magnetic
  bonds
- **Structure tracking** -- no concept of a target structure, construction
  progress, or placement verification
- **Multi-camera setup** -- proposal calls for top depth camera, end-effector
  camera, and back camera; only one USB camera exists in code
- **Block separator tool** -- the 3D-printed wedge tool has not been built

---

## Architecture

```
                    +-----------+
                    | usb_cam   |  640x480, 15 FPS, RGB8
                    +-----+-----+
                          |
                          v  /image_raw
                  +-------+--------+
                  |   DETECTOR     |  ~15 Hz
                  |  (vision pkg)  |
                  |                |
                  | HSV filter     |
                  | Contour detect |
                  | Shape classify |
                  | ArUco mapping  |
                  +-------+--------+
                          |
                          v  detector/contour_info
                  +-------+--------+
                  |     BRAIN      |  5 Hz
                  | (perception    |
                  |  -> action)    |
                  |                |
                  | Object proc   |  Temporal buffer, DBSCAN, smoothing
                  | Traj planner  |  Waypoint generation per object type
                  | IK solver     |  Newton-Raphson, pre-computed
                  +-------+--------+
                          |
                          v  brain/trajectory_command
                  +-------+--------+
                  |  MANIPULATOR   |  100 Hz
                  |  (control)     |
                  |                |
                  | Traj queue     |  Quintic spline interpolation
                  | Grav comp      |
                  | Collision det  |
                  +-------+--------+
                          |
                          v  /joint_commands
                  +-------+--------+
                  |  HEBI Motors   |
                  |  (3 of 6 used) |
                  |  base, shldr,  |
                  |  elbow         |
                  +----------------+
```

### ROS2 Nodes

| Node | Rate | Purpose |
|------|------|---------|
| `detector` | ~15 Hz | Vision processing (HSV + contour + ArUco) |
| `brain` | 5 Hz | Perception-to-action coordinator |
| `manipulator` | 100 Hz | Hardware control loop |
| `robot_state_publisher` | ~10 Hz | URDF transform broadcast |
| `hebi` | ~100 Hz | HEBI motor interface |
| `usb_cam` | 15 FPS | Camera driver |

### Key Topics

| Topic | Type | Publisher -> Subscriber |
|-------|------|----------------------|
| `/image_raw` | Image | usb_cam -> detector |
| `detector/contour_info` | ContourInfoArray | detector -> brain |
| `brain/trajectory_command` | TrajectoryCommandMsg | brain -> manipulator |
| `/joint_commands` | JointState | manipulator -> hebi |
| `/joint_states` | JointState | hebi -> manipulator |
| `manipulator/trajectory_complete` | TrajectoryCompleteMsg | manipulator -> brain |
| `manipulator/contact` | ContactMsg | manipulator -> brain |
| `*/heartbeat` | Bool | all nodes (1 Hz) |

---

## Package Structure

```
legobuilder/
  legobuilder/              Main Python package
    brain/
      brain.py              ROS node wrapper
      process.py            BrainProcessor: orchestrates pipeline
      object_proc.py        ObjectProcessor: DBSCAN, temporal filtering
      planning.py           TrajectoryPlanner: per-object-type waypoints
    vision/
      detector.py           ROS node wrapper
      detection.py          Core CV pipeline (HSV, contours, shapes)
      mapping.py            ArUco pixel-to-world transform
      schemas.py            Data models (Object, ContourInfo, ObjectType)
    kinematics/
      manipulator.py        100 Hz control loop, collision detection
      kinematic_chain.py    FK, Jacobian, IK from URDF
      trajectory.py         Queue-based state management
      trajectory_utils.py   Polynomial spline interpolation
      transform_utils.py    Rotation matrices, quaternions
    config.py               Unified configuration for all parameters
  legobuilder_interfaces/   Custom ROS2 message definitions (9 msg types)
  launch/                   Launch files (brain, manipulator, detector)
  urdf/threedof.urdf        Robot model (3-DOF only currently)
  meshes/                   STL/DAE files for HEBI X5, X8, arm segments
  markers/                  ArUco fiducial marker images
  rviz/                     RViz visualization configs
```

---

## Hardware

### Robot Arm (Physical -- 6 DOF)

| Joint | Motor | Peak Torque | Continuous | Software Support |
|-------|-------|-------------|------------|-----------------|
| Base | HEBI X8-9 | 20.0 Nm | 8.0 Nm | YES |
| Shoulder | HEBI X8-9 | 20.0 Nm | 8.0 Nm | YES |
| Elbow | HEBI X5-4 | 7.0 Nm | 4.0 Nm | YES |
| Wrist Pitch | HEBI X5-1 | 2.5 Nm | 1.3 Nm | NO |
| Wrist Roll | HEBI X5-1 | 2.5 Nm | 1.3 Nm | NO |
| Gripper | HEBI X5-1 | 2.5 Nm | 1.3 Nm | NO |

- **Workspace**: ~0.7 m radius around base (config: inner 0.25m, outer 0.73m)
- **Arm segments**: Upper arm 380mm, lower arm 370mm
- **HEBI motor IDs**: family `robotlab`, modules `4.5`, `4.4`, `4.3` (only 3 configured)
- **All 6 motors are wired and communicating** -- software needs to be extended

### End Effector

- **2-finger gripper**: Wire-driven, actuated by HEBI X5-1 at shoulder. Physically
  built, no software integration yet.
- **Block separator** (proposed): 3D-printed wedge with thin leading edge. Not
  built yet.

### Cameras

- **Current**: Single Logitech USB camera, top-down, 640x480 @ 15 FPS
- **Planned** (from proposal):
  - Top depth camera (structure top layer + pile + human detection)
  - End-effector camera (structure sides/front)
  - Back camera (structure back)

### Objects

- **Goals4 demo**: Orange disks (r=20mm, h=7.5mm) and strips (112mm x 25mm)
- **Final project**: Same-size magnetic cubes, multiple colors (red, blue, green, yellow)

---

## Key Algorithms

### Vision Pipeline
1. RGB -> HSV conversion
2. Color thresholding (orange: H[10-25], S[76-255], V[210-255])
3. Morphological ops (erode-dilate-erode, 3 iterations each)
4. Contour extraction
5. Shape classification:
   - **Circle**: `minEnclosingCircle()`, area ratio within 20% tolerance
   - **Rectangle**: `minAreaRect()`, orientation via `atan2` on longest edge
6. Pixel-to-world transform via ArUco markers (4 markers, IDW interpolation)

### Object Tracking (Brain)
1. Buffer detections in 2.0s sliding window
2. DBSCAN clustering (eps=4cm for disks, 6cm for strips)
3. Stability detection (displacement + temporal continuity)
4. Moving average smoothing (0.2s window)

### Trajectory Planning
- **Disk strategy**: Approach 5cm above -> descend to surface -> hold 1.0s
- **Strip strategy**: Approach from side -> pass through center at 5cm -> exit
- Reachability checking against workspace bounds
- Quintic spline interpolation (`goto5`: 10s^3 - 15s^4 + 6s^5)

### Inverse Kinematics
- **Newton-Raphson** mode: Iterative, up to 10,000 iterations, 1mm tolerance
- **Velocity inverse** mode: Real-time per-timestep with damped pseudo-inverse
- Damped SVD pseudo-inverse for singularity robustness

### Collision Detection
- Position error threshold: 1.0 rad + 0.2 * velocity_norm
- Velocity error threshold: 4.0 rad/s + 0.3 * velocity_norm
- Effort error threshold: 3.0 Nm + 0.5 * velocity_norm
- On collision: clear queue, publish ContactMsg, wait 2.0s

---

## Proposal vs. Reality -- Gap Analysis

| Feature | Proposal | Current Code | Gap |
|---------|----------|-------------|-----|
| DOF | 6 | 3 | URDF + software for wrist pitch, roll, gripper |
| Gripper | 2-finger wire-driven | None (pointer tip) | Software integration needed |
| Block separator | 3D-printed wedge | Not built | Hardware + software |
| LLM planning | Prompt -> AI -> JSON | Not started | Entire pipeline |
| Block detection | HSV + depth | HSV on flat objects | Retarget for cubes, add depth |
| Depth camera | Top depth camera | Single 2D USB cam | Hardware + RealSense integration |
| Multi-camera | 3 cameras | 1 camera | Hardware + software for 2 more |
| Pick-place cycle | Search -> pick -> place -> verify | Detect -> approach -> touch | Grasp, transport, place, verify |
| Block separation | Tilt/push strategies | N/A | Motion primitives for magnet separation |
| Structure tracking | Continuous re-validation | N/A | Structure state model + verification |
| Error recovery | Re-grasp, rebuild | Collision stop + wait | Sophisticated recovery behaviors |
| Construction order | AI determines sequence | N/A | Planning algorithm |
| Human safety | Detect humans in workspace | N/A | Depth camera + detection |

---

## Configuration Reference

Key parameters from `config.py`:

```
MANIPULATOR_RATE = 100 Hz     BRAIN_RATE = 5 Hz
HEARTBEAT_RATE = 1 Hz         HEARTBEAT_TIMEOUT = 3.0s
Q_READY = [pi/2, 0, pi/2]    NUM_DOFS = 3
OUTER_RADIUS = 0.73m          INNER_RADIUS = 0.25m
DURATION = 4.0s               ARC_HEIGHT = 0.2m
COLLISION_DETECTION = True     COLLISION_WAIT = 2.0s
IK_MAX_ITER = 10,000          IK_TOLERANCE = 0.001m
BUFFER_DURATION = 2.0s        SMOOTHING_WINDOW = 0.2s
```

---

## Build & Run

```bash
# Build (from workspace root, i.e. Data/)
colcon build

# Source
source install/setup.bash

# Launch individual subsystems
ros2 launch legobuilder detector.launch.py
ros2 launch legobuilder brain.launch.py
ros2 launch legobuilder manipulator.launch.py

# Or run nodes directly
ros2 run legobuilder detector
ros2 run legobuilder brain
ros2 run legobuilder manipulator
```

---

## Open Questions / Things to Investigate

1. **HEBI motor IDs for joints 4-6**: The current config only has IDs for
   `4.5`, `4.4`, `4.3`. What are the HEBI module IDs for wrist pitch, wrist
   roll, and gripper?
2. **Gripper mechanical details**: What is the gripper's range of motion, force
   profile, and how does the wire-drive mechanism work through the shoulder
   motor?
3. **Magnetic block dimensions**: Exact cube size in mm? Magnet strength?
   Force required to separate two cubes?
4. **Depth camera model**: Which Intel RealSense model will be used? Where
   will it be mounted (fixed top-down or on a separate stand)?
5. **Assembly plan JSON schema**: What will the LLM output look like? Block
   positions in a grid? Absolute coordinates? Layer-by-layer?
6. **CAD files**: Gripper and robot CAD files exist outside this repo --
   should they be integrated or referenced?

---

## Discovery Q&A Log

> **Date**: 2026-02-08

### Round 1

**Q: The proposal shows a 6-DOF robot (base, shoulder, elbow, wrist pitch, wrist
roll, gripper) but the current URDF and code only implement 3 DOF. Is the 3-DOF
setup the current physical robot, and you plan to add the wrist + gripper later?
Or has the hardware already been built with 6 DOF but the software hasn't caught
up?**

A: **6-DOF hardware exists.** The physical robot already has all 6 motors, but the
software only controls 3 so far.

---

**Q: The current code detects DISKs (circles) and STRIPs (rectangles) as flat 2D
objects on a table -- these don't seem to be the magnetic blocks from the
proposal. What are these objects? Are they placeholders from an earlier
milestone, or are they part of the final system too?**

A: **Earlier milestone objects.** These were for a course demo (Goals 4). The
magnetic blocks will replace them.

---

**Q: The proposal shows an AI/LLM pipeline (user prompt -> ChatGPT -> assembly
plan JSON). Has any work been done on this yet, or is this entirely future
work?**

A: **Not started.** The LLM integration is entirely future work -- no code exists
for it yet.

---

**Q: What is the 'goals4' branch about? Is ME134 a course with incremental
milestones (Goal 1, 2, 3, 4...) and this branch represents the 4th milestone
demo?**

A: **Yes, course milestones.** ME134 is a course with numbered goals. goals4 is the
4th milestone. The block assembler is the final project.

---

### Round 2

**Q: You mentioned the 6-DOF hardware exists. Are the extra 3 joints (wrist
pitch, wrist roll, gripper) connected via HEBI motors too? And are they already
wired up / communicating, just not commanded by the software yet?**

A: **Yes, all HEBI, all wired.** All 6 motors are HEBI actuators, physically
connected and communicating. Software just doesn't use them yet.

---

**Q: For the vision pivot to magnetic blocks: will you still use HSV color-based
detection (since blocks are colored), or are you planning to switch to a
different detection method (e.g., depth-based, learned model)?**

A: **Keep HSV + add depth.** HSV color detection stays for finding blocks by color,
but depth camera will be added for 3D structure sensing.

---

**Q: How are the magnetic blocks shaped? The proposal images show small cubes.
Are they all the same size cube, or are there different block shapes (1x1, 1x2,
2x2, etc.)?**

A: **All same-size cubes.** All blocks are identical cubes, just different colors.

---

**Q: What are the remaining course milestones after goals4? Is the block
assembler the final project, and roughly how many more goals/milestones are
there?**

A: **Block assembler is final.** The magnetic block assembler IS the final project.
goals4 was the last numbered milestone before the final.

---

### Round 3

**Q: For the end effector: the proposal mentions a 2-finger gripper wire-driven
by a motor at the shoulder, plus a 3D-printed block separator wedge tool. Has
either of these been physically built yet?**

A: **Gripper only.** The gripper exists but not the block separator.

---

**Q: The current end effector in the code is just a 'tip' frame (pointer). For
the goals4 demo, what did the robot actually do with the detected objects? Push
them? Just move near them?**

A: **Touch and hold.** The arm descended to touch objects and paused at their
location.

---

**Q: Is there any code or design work for the block assembler that lives outside
this repo (e.g., CAD files, separate repos, notebooks)?**

A: **CAD files elsewhere.** There are CAD files for the gripper/robot in a separate
location.
