"""
Unified configuration for the legobuilder package.
All config settings consolidated from brain, vision, and kinematics modules.
"""

import numpy as np
from math import pi
from dataclasses import dataclass
from legobuilder.schemas import ObjectType, Color

# =============================================================================
# Node Rates
# =============================================================================
MANIPULATOR_RATE = 100.0  # Hz - control loop rate for manipulator
BRAIN_RATE = 5  # Hz - processing rate for brain node

# =============================================================================
# Heartbeat Settings (shared across all nodes)
# =============================================================================
HEARTBEAT_RATE = 1.0  # Hz
HEARTBEAT_TIMEOUT = 3.0  # seconds before considering a node offline

# =============================================================================
# Robot Configuration
# =============================================================================
JOINT_NAMES_3DOF = ["base", "shoulder", "elbow"]
Q_READY_3DOF = np.array([pi/2, 0, pi/2])

MOTOR_NAMES = ['4.5', '8.6', '4.4', '4.3', '4.1', '4.2']
JOINT_NAMES = ["base", "shoulder", "elbow", "wrist_tilt", "wrist_roll", "tip_slide"]
TILT_JOINT_INDICES = [JOINT_NAMES.index("shoulder"), JOINT_NAMES.index("elbow"), JOINT_NAMES.index("wrist_tilt")]
ROLL_JOINT_INDICES = [JOINT_NAMES.index("base"), JOINT_NAMES.index("wrist_roll")]
TILT_LIMITS = (-5/4 * pi, pi/4)  # radians
NUM_DOFS = 6
LAMBDA = 20.0

# Workspace bounds (relative to base motor)
OUTER_RADIUS = 0.6  # meters (conservative value for when gripper is facing down while grasping)
INNER_RADIUS = 0.25  # meters
BASE_MOTOR_POS = np.array([0.7623, 0.1016, 0.0254]) # TODO: fix (used is_point_reachable)

# =============================================================================
# Gripper
# =============================================================================
# Gripper conversion (motor radians <-> URDF prismatic meters)
# In the URDF, higher prismatic value = fingers closer together (closed)
GRIPPER_MOTOR_CLOSED_RAD   = -0.3
GRIPPER_MOTOR_OPEN_RAD     =  0.0
GRIPPER_PRISMATIC_CLOSED_M =  0.015
GRIPPER_PRISMATIC_OPEN_M   =  0.0
GRIPPER_JOINT_INDEX = JOINT_NAMES.index("tip_slide")  # 5
GRIP_FAILURE_POSITION_THRESHOLD = 0.05  # radians — if actual gripper is within this of fully closed, no object is held

def gripper_rad_to_meters(rad_value: float) -> float:
    """Convert gripper motor position from radians to prismatic meters."""
    t = (rad_value - GRIPPER_MOTOR_CLOSED_RAD) / (GRIPPER_MOTOR_OPEN_RAD - GRIPPER_MOTOR_CLOSED_RAD)
    meters = GRIPPER_PRISMATIC_CLOSED_M + t * (GRIPPER_PRISMATIC_OPEN_M - GRIPPER_PRISMATIC_CLOSED_M)
    lo = min(GRIPPER_PRISMATIC_CLOSED_M, GRIPPER_PRISMATIC_OPEN_M)
    hi = max(GRIPPER_PRISMATIC_CLOSED_M, GRIPPER_PRISMATIC_OPEN_M)
    return max(lo, min(hi, meters))

# =============================================================================
# Trajectory Planning
# =============================================================================
DURATION = 6.0  # seconds - default trajectory duration
ARC_HEIGHT = 0.2  # meters
ARC_SPEED = 0.05  # m/s
Q_READY = np.array([0, 0, pi/2, 0, 0, GRIPPER_MOTOR_OPEN_RAD]) # gripper closed (-0.5) or open (0)

# =============================================================================
# Collision Detection & Recovery
# =============================================================================
COLLISION_DETECTION = False
POSITION_ERROR_THRESHOLD = 1.0  # radians
VELOCITY_ERROR_THRESHOLD = 1.5  # radians/sec
EFFORT_ERROR_THRESHOLD = 4.0  # Newton-meters
COLLISION_WAIT_DURATION = 2.0  # seconds to wait after collision before moving

# =============================================================================
# Inverse Kinematics
# =============================================================================
IK_MAX_ITERATIONS = 10_000
IK_TOLERANCE = 1e-3
IK_SIM_DT = 0.05

# =============================================================================
# Object Dimensions
# =============================================================================
BLOCK_DIMS = {
    'thickness': 0.034036 # meters
}
DISK_DIMS = {
    'radius': 0.02,     # meters
    'thickness': 0.0075 # meters
}
STRIP_DIMS = {
    'length': 0.112,    # meters
    'width': 0.025      # meters
}

# =============================================================================
# Vision / Detection Settings
# =============================================================================
# HSV color thresholds
MIN_H = 10
MAX_H = 25
MIN_S = 76
MAX_S = 255
MIN_V = 210
MAX_V = 255

# regular camera (night)
# HSV_LIMITS = {
#     Color.YELLOW: np.array([[21, 30], [204, 255], [157, 177]]),  # H, S, V; min, max
#     Color.BLUE: np.array([[97, 179], [199, 255], [180, 209]]),  # H, S, V; min, max
#     Color.GREEN: np.array([[48, 85], [0, 255], [68, 139]]),  # H, S, V; min, max
#     # Color.RED: np.array([[0, 9], [231, 255], [144, 156]])      # H, S, V; min, max
# }

# regular camera (day)
HSV_LIMITS = {
    Color.YELLOW: np.array([[21, 30], [135, 255], [157, 177]]),  # H, S, V; min, max
    Color.BLUE: np.array([[97, 179], [169, 255], [158, 255]]),  # H, S, V; min, max
    Color.GREEN: np.array([[48, 85], [0, 255], [27, 156]]),  # H, S, V; min, max
    # Color.RED: np.array([[0, 9], [170, 255], [144, 156]])      # H, S, V; min, max
}

# depth camera
# HSV_LIMITS = {
#     # Color.ORANGE: np.array([[4, 17], [49, 255], [165, 255]]),  # H, S, V; min, max
#     Color.YELLOW: np.array([[22, 45], [70, 255], [82, 255]]),  # H, S, V; min, max
#     Color.BLUE: np.array([[56, 115], [205, 255], [134, 255]]),  # H, S, V; min, max
#     Color.GREEN: np.array([[54, 90], [92, 255], [59, 255]]),    # H, S, V; min, max
#     # Color.RED: np.array([[0, 179], [176, 226], [132, 172]])      # H, S, V; min, max
# }

# ArUco marker positions for perspective transform
ARUCO_SETTINGS = {
    # 'tl': {  # top left
    #     'cnt_x': 0.14,
    #     'cnt_y': 0.7975,
    # },
    'tr': {  # bottom right
        'cnt_x': 0.859,
        'cnt_y': 0.3835
    },
}
USE_MULTIPLE_PERSPECTIVES = False

# Pixel-to-world coordinate offset (x, y) in meters
PIXEL_TO_WORLD_OFFSET = (-0.03, -0.02)

# Image processing
ERODE_DILATE_ITERATIONS = 2

# Contour detection tolerances
CIRCLE_CONTOUR_TOLERANCE = 0.2  # lower = stricter
RECTANGLE_CONTOUR_TOLERANCE = 1.0  # lower = stricter

# =============================================================================
# Object Detection / Tracking
# =============================================================================
BUFFER_DURATION = 2.0  # seconds

CLUSTERING_SETTINGS = {
    ObjectType.DISK: {
        'eps': 0.04,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 2
    },
    ObjectType.STRIP: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 2
    },
    ObjectType.YELLOW_BLOCK: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7
    },
    ObjectType.BLUE_BLOCK: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': float('inf'),
        'max_items': 7
    },
    ObjectType.GREEN_BLOCK: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7
    },
    ObjectType.RED_BLOCK: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7
    }
}

STABILITY_THRESHOLDS = {
    ObjectType.DISK: {
        'position': 0.1,  # meters
        'quaternion': float('inf')  # N/A for disks
    },
    ObjectType.STRIP: {
        'position': float('inf'),  # meters
        'quaternion': float('inf')  # unitless
    },
    ObjectType.YELLOW_BLOCK: {
        'position': 0.2,  # meters
        'quaternion': float('inf')  # unitless
    },
    ObjectType.BLUE_BLOCK: {
        'position': 0.2,  # meters
        'quaternion': float('inf')  # unitless
    },
    ObjectType.GREEN_BLOCK: {
        'position': 0.2,  # meters
        'quaternion': float('inf')  # unitless
    },
    ObjectType.RED_BLOCK: {
        'position': 0.2,  # meters
        'quaternion': float('inf')  # unitless
    }
}

# Presence/absence duration thresholds
PRESENCE_DURATION_THRESHOLD = 0.5  # seconds
ABSENCE_DURATION_TOLERANCE = 1.0  # seconds

# Moving average smoothing window
SMOOTHING_WINDOW_DURATION = 0.2  # seconds

# =============================================================================
# Structure Build Demo
# =============================================================================
STRUCTURE_BUILD_DEMO = True   # Enable block pick-and-place stacking demo
EE_DEPTH_SCAN = False          # Enable end-effector depth camera world mapping

PILE_X_MIN = 0.76  # blocks with center x > this are in the pickup pile
MAX_PENDING_OBJECTS = 1          # Queue size limit
QUEUE_MOVEMENT_THRESHOLD = 0.06  # meters — matches DBSCAN eps
QUEUE_VALIDATION_GRACE_PERIOD = 5.0  # seconds after trajectory starts before validating queue
GRIP_FAILURE_RECOVERY = True  # If True, abort trajectory + return to Q_READY on grip failure

# Approximate XY occlusion radius per link (motor half-width + margin)
ARM_OCCLUSION_RADII = {
    'base':       0.035,   # X8 motor (~22.5mm) + margin
    'shoulder':   0.035,   # X8 motor
    'elbow':      0.025,   # X5 motor (~15.6mm) + margin
    'wrist_tilt': 0.025,   # X5 motor
    'wrist_roll': 0.025,   # X5 motor
    'tip_slide':  0.050,   # Gripper base (100mm wide / 2)
}

# Each entry: ObjectType → world origin of that color's 1x1 structure
DEMO_STRUCTURES = {
    ObjectType.GREEN_BLOCK:  {'origin': np.array([0.48, 0.5, 0.0]), 'roll_deg': -22},
    ObjectType.BLUE_BLOCK:   {'origin': np.array([0.27, 0.36, 0.0]), 'roll_deg': -29},
    # ObjectType.RED_BLOCK:    {'origin': np.array([0.32, 0.51, 0.0]), 'roll_deg': 34},
    ObjectType.YELLOW_BLOCK: {'origin': np.array([0.41, 0.28, 0.0]),  'roll_deg': -37},
}
DEMO_STRUCTURE_INIT_HEIGHT = 2  # each structure starts with 2 blocks stacked

# =============================================================================
# Gravity Compensation
# =============================================================================
STARTUP_GRAV_DURATION = 2.0 # seconds
TEST_GRAVITY = False

# =============================================================================
# 3D World Mapping
# =============================================================================
@dataclass
class WorldMapConfig:
    voxel_length: float = 0.005        # meters per voxel (5mm resolution)
    sdf_trunc: float = 0.02            # truncation distance (~4x voxel_length)
    depth_min: float = 0.15            # meters — RealSense D400 min range
    depth_max: float = 1.0             # meters — max useful range for tabletop
    depth_scale: float = 0.001         # depth image value → meters (RealSense 16UC1 is mm)
    use_tsdf: bool = True              # True=TSDF volume, False=simple accumulation
    outlier_nb_neighbors: int = 20     # statistical outlier removal: neighbor count
    outlier_std_ratio: float = 2.0     # statistical outlier removal: std ratio threshold
    downsample_voxel_size: float = 0.005  # voxel size for accumulation mode downsampling

# Camera-to-tip mounting offset
# Transform from tip FK frame to camera optical frame
T_CAMERA_TIP_TRANSLATION = (0.0, 0.0, 0.0)  # (x, y, z) meters in tip frame
T_CAMERA_TIP_RPY = (0.0, 0.0, 0.0)           # (roll, pitch, yaw) radians

SCAN_INTERVAL = 2.0  # seconds between map scans
