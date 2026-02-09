# Brain Module

## High-Level Overview

The brain module serves as the central coordinator between perception (vision) and action (kinematics) in the legobuilder system. It receives raw contour detections from the detector, processes them into stable object detections, plans manipulation trajectories, computes inverse kinematics, and sends commands to the manipulator.

### Architecture

```
Vision/Detector                    Brain                         Kinematics/Manipulator
      |                              |                                    |
      |   ContourInfoArray           |                                    |
      +----------------------------->|                                    |
      |                              |                                    |
      |                    +---------+---------+                          |
      |                    |                   |                          |
      |                    v                   v                          |
      |              ObjectProcessor    TrajectoryPlanner                 |
      |              (buffer, cluster,  (waypoints, velocity)             |
      |               detect stable)                                      |
      |                    |                   |                          |
      |                    +---------+---------+                          |
      |                              |                                    |
      |                              v                                    |
      |                     Inverse Kinematics                            |
      |                              |                                    |
      |                              |   TrajectoryCommandMsg             |
      |                              +----------------------------------->|
      |                              |   (APPEND_FRONT/BACK/REPLACE)      |
      |                              |                                    |
      |                              |   TrajectoryCompleteMsg            |
      |                              |<-----------------------------------|
      |                              |   ContactMsg                       |
      |                              |<-----------------------------------|
```

### Files

| File | Purpose |
|------|---------|
| `brain.py` | Main ROS node - handles ROS communication, delegates processing to BrainProcessor |
| `process.py` | BrainProcessor class - orchestrates the full processing pipeline |
| `object_proc.py` | ObjectProcessor - buffering, DBSCAN clustering, and stability detection |
| `planning.py` | TrajectoryPlanner - waypoint generation for different object types |

## Implementation Methods

### Brain Processor (`process.py`)

**BrainProcessor** orchestrates the full processing pipeline:

1. `convert_contour_msgs_to_objects()` - Converts ROS messages to domain objects
2. `process_objects()` - Runs objects through ObjectProcessor for detection
3. `plan_trajectory()` - Generates trajectory waypoints via TrajectoryPlanner
4. `compute_kinematics()` - Computes IK/FK and converts velocities

### Object Processing Pipeline (`object_proc.py`)

**ObjectProcessor** handles temporal filtering of detected objects:

1. **Buffering**: Maintains a sliding window buffer (default 2.0 seconds) of detected objects
2. **Clustering**: Groups spatially close objects using DBSCAN algorithm
   - DISK: eps=0.04m, min_samples=2
   - STRIP: eps=0.06m, min_samples=2
3. **Stability Detection**: Validates objects based on:
   - Position displacement threshold (configurable per object type)
   - Presence duration (last seen within threshold)
   - Temporal continuity (no gaps exceeding tolerance)
4. **Smoothing**: Moving average over configurable window for position/orientation

### Trajectory Planning (`planning.py`)

**TrajectoryPlanner** creates motion sequences with object-specific strategies:

**DISK objects**:
- Approach from 5cm above
- Descend to touch surface at disk thickness height
- Hold position with 1.0s delay

**STRIP objects**:
- Approach from above one side (offset from center by half width + 2cm)
- Pass through center at 5cm height with computed velocity
- Exit below opposite side

**Key features**:
- Reachability checking against workspace bounds
- Intermediate midpoint waypoints for smooth transitions between objects
- Pass-through velocity computation for continuous motion
- Returns to Q_READY position after last object

### Brain Node (`brain.py`)

**BrainNode** is focused on ROS management and delegates processing to BrainProcessor:

1. **Contour Reception**: Subscribes to `detector/contour_info`
2. **Precondition Checks**: Verifies not already executing, manipulator online
3. **Processing Delegation**: Calls `BrainProcessor` pipeline methods
4. **Command Publication**: Sends `TrajectoryCommandMsg` with REPLACE command
5. **Completion Handling**: Receives `TrajectoryCompleteMsg`, resets executing flag
6. **Contact Handling**: Receives `ContactMsg`, sends recovery trajectory
7. **Heartbeat Management**: Tracks online status of detector and manipulator

## Usage

### Launch

```bash
# Via launch file (recommended)
ros2 launch legobuilder brain.launch.py

# Direct execution
ros2 run legobuilder brain
```

### ROS Topics

**Subscriptions**:
- `detector/contour_info` (ContourInfoArray) - Raw contour detections from vision
- `manipulator/trajectory_complete` (TrajectoryCompleteMsg) - Trajectory completion notification
- `manipulator/contact` (ContactMsg) - Collision/contact notification
- `manipulator/heartbeat` (Bool) - Manipulator health
- `detector/heartbeat` (Bool) - Detector health

**Publications**:
- `brain/trajectory_command` (TrajectoryCommandMsg) - Trajectory commands with queue operations
  - `COMMAND_APPEND_FRONT` (0): Add states to front of queue
  - `COMMAND_APPEND_BACK` (1): Add states to end of queue
  - `COMMAND_REPLACE` (2): Clear queue and add new states
- `brain/heartbeat` (Bool) - Brain health signal

### Configuration

Key parameters in `config.py`:

```python
# Timing
BUFFER_DURATION = 2.0           # Object buffer window (seconds)
HEARTBEAT_TIMEOUT = 3.0         # Node offline threshold (seconds)

# Stability thresholds
PRESENCE_DURATION_THRESHOLD = 0.2    # Max time since last detection
ABSENCE_DURATION_TOLERANCE = 0.3     # Max allowed gap in detections
SMOOTHING_WINDOW_DURATION = 0.2      # Moving average window

# Inverse kinematics
IK_MAX_ITERATIONS = 10000
IK_TOLERANCE = 0.001            # Position error tolerance (meters)
IK_SIM_DT = 0.05                # Jacobian stepping size

# Workspace
OUTER_RADIUS = 0.73             # Maximum reach (meters)
INNER_RADIUS = 0.25             # Minimum reach (meters)
Q_READY = [pi/2, 0, pi/2]       # Ready position (joint angles)

# Trajectory
DURATION = 4.0                  # Default trajectory duration (seconds)
ARC_HEIGHT                      # Height for midpoint transitions
ARC_SPEED                       # Speed for midpoint transitions
```

## Summary

The brain module implements a robust perception-to-action pipeline:

- **Temporal stability filtering** reduces false detections from noise
- **DBSCAN clustering** groups related detections across frames
- **Object-type-aware planning** handles different manipulation strategies
- **Pre-computed IK** offloads computation from the real-time manipulator loop
- **Heartbeat monitoring** enables system health awareness
- **Queue-based commands** support APPEND_FRONT, APPEND_BACK, and REPLACE operations
- **Collision recovery** automatically returns to ready position on contact

The design separates concerns cleanly:
- `BrainNode` handles ROS communication only
- `BrainProcessor` orchestrates the processing pipeline
- `ObjectProcessor` handles perception noise filtering
- `TrajectoryPlanner` handles motion strategy
- Inverse kinematics is a method on `KinematicChain` (`kinematic_chain.py`)
