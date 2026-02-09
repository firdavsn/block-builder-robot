# Kinematics Module

## High-Level Overview

The kinematics module handles robot motion computation and control. It provides forward kinematics (joint angles -> end-effector pose), inverse kinematics (end-effector pose -> joint angles), trajectory interpolation, and the manipulator ROS node that interfaces with hardware.

### Architecture

```
Brain Node                     Kinematics Module                    Hardware
     |                               |                                  |
     |  TrajectoryCommandMsg         |                                  |
     |  (APPEND_FRONT/BACK/REPLACE)  |                                  |
     +------------------------------>|                                  |
     |                               |                                  |
     |                    +----------+----------+                       |
     |                    |                     |                       |
     |                    v                     v                       |
     |             +------------+        +------------+                 |
     |             | Trajectory |        | Kinematic  |                 |
     |             | (queue +   |        | Chain      |                 |
     |             |  spline)   |        | (FK, Jac)  |                 |
     |             +------------+        +------------+                 |
     |                    |                     |                       |
     |                    +----------+----------+                       |
     |                               |                                  |
     |                               v                                  |
     |                    +------------------+                          |
     |                    |  ManipulatorNode |                          |
     |                    |  (100Hz control) |                          |
     |                    +--------+---------+                          |
     |                             |                                    |
     |                             |  /joint_commands                   |
     |                             +----------------------------------->|
     |                             |                                    |
     |                             |  /joint_states                     |
     |                             |<-----------------------------------|
     |                             |                                    |
     |   TrajectoryCompleteMsg     |                                    |
     |<----------------------------+                                    |
     |   ContactMsg                |                                    |
     |<----------------------------+                                    |
```

### Files

| File | Purpose |
|------|---------|
| `manipulator.py` | ROS node for hardware control and trajectory execution |
| `trajectory.py` | Trajectory state management (TrajectoryState dataclass, queue-based execution) |
| `kinematic_chain.py` | Forward kinematics, Jacobian computation, and inverse kinematics (NR + velocity) |
| `trajectory_utils.py` | Polynomial interpolation functions (linear, cubic, quintic) |
| `transform_utils.py` | Rotation matrices, quaternions, and transform utilities |

## Implementation Methods

### Forward Kinematics (`kinematic_chain.py`)

**KinematicChain** reads the URDF and computes end-effector pose:

```python
(ptip, Rtip, Jv, Jw) = chain.fkin(q)
```

**Algorithm**:
1. Parse URDF from `/robot_description` topic
2. Walk chain from base to tip, accumulating transforms
3. For each joint:
   - Fixed: apply static transform
   - Revolute: rotate about joint axis by `q[i]`
   - Linear: translate along joint axis by `q[i]`
4. Compute Jacobians using joint positions and axes:
   - Revolute: `Jv[:,i] = axis x (p_tip - p_joint)`
   - Linear: `Jv[:,i] = axis`

**Returns**:
- `ptip`: 3D end-effector position
- `Rtip`: 3x3 rotation matrix
- `Jv`: 3xN linear velocity Jacobian
- `Jw`: 3xN angular velocity Jacobian

### Inverse Kinematics (`kinematic_chain.py`)

`KinematicChain.ikin(config)` dispatches based on config type:

```python
q, qd = chain.ikin(NRIKinConfig(p_desired=target_pos))
q, qd = chain.ikin(VInvIKinConfig(...))
```

**Newton-Raphson** (`NRIKinConfig`):
- Iterative solver: `q += damped_pinv(Jv) @ (p_desired - fkin(q)) * dt`
- Parameters: `max_iter` (10,000), `tolerance` (0.001m), `sim_dt` (0.05s), `gamma` (0.001)

**Velocity Inverse** (`VInvIKinConfig`):
- Real-time per-timestep: `qd = damped_pinv(Jv) @ (v + lambda * pos_error)`
- Uses `goto5` interpolation for desired position/velocity
- Updates `pos_error` in-place for feedback across timesteps

### Trajectory Interpolation (`trajectory_utils.py`)

Polynomial splines for smooth motion:

| Function | Polynomial | Boundary Conditions |
|----------|------------|---------------------|
| `goto5(t, T, p0, pf)` | Quintic (5th) | p, v=0, a=0 at both ends |
| `spline5(t, T, p0, pf, v0, vf, a0, af)` | Quintic (5th) | Full 6 constraints |
| `spline(t, T, p0, pf, v0, vf)` | Cubic (3rd) | p, v at both ends |
| `goto(t, T, p0, pf)` | Cubic (3rd) | p, v=0 at both ends |

**Quintic polynomial**:
```
p(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
```

Coefficients computed to satisfy position, velocity, and acceleration constraints at t=0 and t=T.

### Trajectory State Management (`trajectory.py`)

**TrajectoryState** dataclass represents a waypoint:
- `mode`: P_OR_Q.P (Cartesian) or P_OR_Q.Q (joint space)
- `q`, `p`: Target joint angles / Cartesian position
- `qd`, `pd`: Target velocities
- `q_init`, `qd_init`: Initial state (auto-populated)
- `min_duration`: Movement time
- `delay_before`, `delay_after`: Hold times
- `t_at_start`, `t_at_end`: Computed timing

**Trajectory** class manages a queue (deque) of states:
- `add_state(state, prioritize=False)`: Add to back (or front if prioritize=True)
- `add_states(states, prioritize=False)`: Add multiple states
- `clear_states(q_curr)`: Clear queue and hold current position
- `get_update(t)`: Get (q, qd) for current time

**Execution phases**:
1. **Delay Before**: Hold initial position (q0)
2. **Active Movement**: Quintic interpolation via `spline5()`
3. **Delay After**: Hold final position
4. Auto-advance to next state when complete

### Manipulator Control (`manipulator.py`)

**ManipulatorNode** runs a 100Hz control loop:

1. Check for trajectory completion, publish `TrajectoryCompleteMsg`
2. Track states executed by comparing queue length
3. Run collision detection
4. Get desired (q, qd) from `trajectory.get_update(t)`
5. Compute gravity compensation torque
6. Publish commands to `/joint_commands`

**Command Reception** (`recv_trajectory_command`):
- `COMMAND_REPLACE`: Clear queue, reset counter, add states
- `COMMAND_APPEND_FRONT`: Add states to front (prioritize=True)
- `COMMAND_APPEND_BACK`: Add states to back (prioritize=False)

**Gravity Compensation**:
```python
def gravity(q):
    # Torques to hold arm against gravity based on link masses
    tau_shoulder = A * sin(q_shoulder) + B * cos(q_shoulder)
    tau_elbow = A * sin(q_shoulder + q_elbow) + B * cos(q_shoulder + q_elbow)
    return [0, -tau_shoulder, -tau_elbow]
```

**Collision Detection**:
Monitors position, velocity, and effort errors with dynamic thresholds:
- Position error > threshold (base + 0.2 * velocity_norm)
- Velocity error > threshold (base + 0.3 * velocity_norm)
- Effort error > threshold (base + 0.5 * velocity_norm)

On collision: clears trajectory, publishes `ContactMsg` to brain (or handles locally if brain offline).

## Usage

### Launch

```bash
# Via launch file
ros2 launch legobuilder manipulator.launch.py

# Direct execution
ros2 run legobuilder manipulator
```

### ROS Topics

**Subscriptions**:
- `/robot_description` (String) - URDF for kinematic chain
- `/joint_states` (JointState) - Actual joint positions/velocities/efforts
- `brain/trajectory_command` (TrajectoryCommandMsg) - Trajectory commands with queue operations
- `brain/heartbeat` (Bool) - Brain health monitoring
- `detector/heartbeat` (Bool) - Detector health monitoring

**Publications**:
- `/joint_commands` (JointState) - Commands to robot motors (position, velocity, effort)
- `manipulator/trajectory_complete` (TrajectoryCompleteMsg) - Completion with states_executed count
- `manipulator/contact` (ContactMsg) - Collision with diagnostic info (errors, q_actual, states_remaining)
- `manipulator/heartbeat` (Bool) - Manipulator health signal

### Configuration

Key parameters in `config.py`:

```python
# Robot Configuration
JOINT_NAMES = ["base", "shoulder", "elbow"]
Q_READY = [pi/2, 0, pi/2]         # Ready position

# Control Loop
MANIPULATOR_RATE = 100            # Hz
LAMBDA                            # Trajectory damping factor

# Inverse Kinematics
IK_MAX_ITERATIONS = 10000
IK_TOLERANCE = 0.001              # meters
IK_SIM_DT = 0.05

# Collision Detection
COLLISION_DETECTION = True/False  # Enable/disable
POSITION_ERROR_THRESHOLD = 1.0    # radians (base)
VELOCITY_ERROR_THRESHOLD = 4.0    # rad/s (base)
EFFORT_ERROR_THRESHOLD = 3.0      # Nm (base)
COLLISION_WAIT_DURATION           # Delay before recovery

# Workspace Bounds
OUTER_RADIUS = 0.73               # meters
INNER_RADIUS = 0.25               # meters
BASE_MOTOR_POS                    # Base position offset
```

### Transform Helpers

Common utilities in `transform_utils.py`:

```python
# Rotation matrices
R = Rotx(angle)  # Rotation about X axis
R = Roty(angle)  # Rotation about Y axis
R = Rotz(angle)  # Rotation about Z axis
R = Rotn(axis, angle)  # Rotation about arbitrary axis

# Transform composition
T = T_from_Rp(R, p)  # 4x4 from rotation and position
p = p_from_T(T)      # Extract position
R = R_from_T(T)      # Extract rotation

# Quaternion conversion
quat = quat_from_R(R)
R = R_from_quat(quat)

# ROS message conversion
T = T_from_Pose(pose_msg)
pose_msg = Pose_from_T(T)
```

## Summary

The kinematics module provides complete motion control:

- **Forward Kinematics**: URDF-based chain traversal with automatic Jacobian computation
- **Inverse Kinematics**: Iterative numerical solver with damped pseudo-inverse
- **Trajectory Interpolation**: Quintic splines ensure smooth motion with zero velocity/acceleration at endpoints
- **Queue-based Execution**: Supports APPEND_FRONT, APPEND_BACK, and REPLACE operations
- **Hardware Interface**: 100Hz control loop with gravity compensation and collision detection
- **Health Monitoring**: Heartbeat system tracks brain and detector status

**Design Principles**:
- Separation of geometry (KinematicChain) from planning (Trajectory) from control (ManipulatorNode)
- Pre-computed IK in brain reduces manipulator computational load
- Quintic interpolation provides smooth, jerk-limited motion
- Collision detection with brain notification enables coordinated recovery
