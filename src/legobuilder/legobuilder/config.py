"""Unified configuration for the legobuilder package.

All tunable parameters for brain, vision, and kinematics modules are
consolidated here: node rates, joint limits, gripper settings, trajectory
planning, collision detection, IK solver, object dimensions, HSV color
thresholds, detection/tracking, structure build demo, gravity compensation,
and 3D world mapping.
"""

import numpy as np
from math import pi
from dataclasses import dataclass, field
from legobuilder.schemas import ObjectType, Color

# ── Node Rates ──────────────────────────────────────────────────────
MANIPULATOR_RATE = 100.0  # Hz
BRAIN_RATE = 5  # Hz

# ── Heartbeat Settings ──────────────────────────────────────────────
HEARTBEAT_RATE = 1.0  # Hz
HEARTBEAT_TIMEOUT = 3.0  # seconds before considering a node offline

# ── Robot Configuration ─────────────────────────────────────────────
JOINT_NAMES_3DOF = ["base", "shoulder", "elbow"]
Q_READY_3DOF = np.array([pi/2, 0, pi/2])

MOTOR_NAMES = ['4.5', '8.6', '4.4', '4.3', '4.1', '4.2']
JOINT_NAMES = [
    "base", "shoulder", "elbow",
    "wrist_tilt", "wrist_roll", "tip_slide",
]
CAMERA_JOINT_NAMES = ["base", "shoulder", "elbow", "wrist_tilt"]
TILT_JOINT_INDICES = [
    JOINT_NAMES.index("shoulder"),
    JOINT_NAMES.index("elbow"),
    JOINT_NAMES.index("wrist_tilt"),
]
ROLL_JOINT_INDICES = [
    JOINT_NAMES.index("base"),
    JOINT_NAMES.index("wrist_roll"),
]
TILT_LIMITS = (-5/4 * pi, pi/4)  # radians
NUM_DOFS = 6
LAMBDA = 20.0  # damped-least-squares damping factor for IK

# Workspace bounds (relative to base motor)
OUTER_RADIUS = 0.6  # meters (conservative, gripper facing down)
INNER_RADIUS = 0.25  # meters
# Gap: BASE_MOTOR_POS is approximate — measure actual base motor XYZ
# for accurate reachability checks
BASE_MOTOR_POS = np.array([0.7623, 0.1016, 0.0254])

# ── Gripper ─────────────────────────────────────────────────────────
# Motor radians <-> URDF prismatic meters conversion.
# In the URDF, higher prismatic value = fingers closer (closed).
GRIPPER_MOTOR_CLOSED_RAD   = -0.3
GRIPPER_MOTOR_OPEN_RAD     =  0.0
GRIPPER_PRISMATIC_CLOSED_M =  0.015
GRIPPER_PRISMATIC_OPEN_M   =  0.0
GRIPPER_JOINT_INDEX = JOINT_NAMES.index("tip_slide")  # 5
GRIP_FAILURE_POSITION_THRESHOLD = 0.05  # rad — within this of fully closed = empty

# Diagonal grip detection
DIAGONAL_GRIP_RECOVERY = True
DIAGONAL_GRIP_MAX_RETRIES = 2
GRIPPER_FACE_GRIP_RAD = -0.20  # expected motor pos for face-on grip (CALIBRATE)
DIAGONAL_GRIP_THRESHOLD_RAD = -0.15  # more open = diagonal (CALIBRATE)

# Visual grip check (Depth Anything V2)
VISUAL_GRIP_CHECK = True
DEPTH_ANYTHING_MODEL_ID = 'depth-anything/Depth-Anything-V2-Base-hf'
DEPTH_SERVER_URL = 'http://localhost:8000'

# Image crop: remove left portion (background) before depth estimation
GRIP_IMAGE_CROP_X = 0.65  # fraction of image width to remove from the left

# Column-std roll detection (10 columns extending left of block trapezoid)
GRIP_COLUMN_STD_THRESHOLD = 8.5  # per-column std above this = "high" (CALIBRATE)
GRIP_DIAGONAL_MIN_COLS = 8  # >= this many high-std columns = DIAGONAL
GRIP_PARTIAL_MIN_COLS = 4  # >= this many high-std columns = PARTIAL

# High detection (block_mean - finger_mean, computed at runtime)
GRIP_HIGH_THRESHOLD = 15.0  # block protrudes above this = HIGH (CALIBRATE)

# Brain timeout waiting for grip check response
GRIP_CHECK_TIMEOUT = 3.0  # seconds


def gripper_rad_to_meters(rad_value: float) -> float:
    """Convert gripper motor position from radians to prismatic meters.

    Linearly interpolates between closed and open limits, then clamps
    the result to the valid prismatic range.

    Arguments
    ---------
    rad_value : float
        Motor position in radians.

    Returns
    -------
    float
        Equivalent prismatic distance in meters.
    """
    t = (rad_value - GRIPPER_MOTOR_CLOSED_RAD) / (
        GRIPPER_MOTOR_OPEN_RAD - GRIPPER_MOTOR_CLOSED_RAD
    )
    meters = (
        GRIPPER_PRISMATIC_CLOSED_M
        + t * (GRIPPER_PRISMATIC_OPEN_M - GRIPPER_PRISMATIC_CLOSED_M)
    )
    lo = min(GRIPPER_PRISMATIC_CLOSED_M, GRIPPER_PRISMATIC_OPEN_M)
    hi = max(GRIPPER_PRISMATIC_CLOSED_M, GRIPPER_PRISMATIC_OPEN_M)
    return max(lo, min(hi, meters))


# ── Trajectory Planning ─────────────────────────────────────────────
DURATION = 6.0  # seconds — default trajectory duration
ARC_HEIGHT = 0.2  # meters
ARC_SPEED = 0.05  # m/s
Q_READY = np.array([
    0, 0, pi/2, -0.785398, 0, GRIPPER_MOTOR_OPEN_RAD,
])

# ── Collision Detection & Recovery ──────────────────────────────────
COLLISION_DETECTION = False
POSITION_ERROR_THRESHOLD = 0.5  # radians
VELOCITY_ERROR_THRESHOLD = 1.5  # rad/s
EFFORT_ERROR_THRESHOLD = 3.0  # Nm
COLLISION_WAIT_DURATION = 2.0  # seconds to wait after collision

# ── Inverse Kinematics ──────────────────────────────────────────────
IK_MAX_ITERATIONS = 10_000
IK_TOLERANCE = 1e-3
IK_SIM_DT = 0.05

# ── Object Dimensions ──────────────────────────────────────────────
BLOCK_DIMS = {
    'thickness': 0.034036,  # meters
}
DISK_DIMS = {
    'radius': 0.02,      # meters
    'thickness': 0.0075,  # meters
}
STRIP_DIMS = {
    'length': 0.112,  # meters
    'width': 0.025,   # meters
}

# ── Vision / Detection Settings ─────────────────────────────────────
# HSV color thresholds (legacy single-color filter, unused in current pipeline)
MIN_H = 10
MAX_H = 25
MIN_S = 76
MAX_S = 255
MIN_V = 210
MAX_V = 255

# HSV_LIMITS: {color: H, S, V; min, max}

# regular camera (night)
# HSV_LIMITS = {
#     Color.YELLOW: np.array([[21, 30], [204, 255], [160, 177]]), 
#     Color.BLUE: np.array([[97, 179], [199, 255], [180, 209]]), 
#     Color.GREEN: np.array([[48, 85], [0, 255], [70, 139]]), 
#     # Color.RED: np.array([[0, 9], [231, 255], [144, 156]])     
# }

# regular camera (night 2)
# HSV_LIMITS = {
#     Color.YELLOW: np.array([[21, 30], [135, 255], [157, 177]]), 
#     Color.BLUE: np.array([[97, 179], [199, 255], [160, 209]]), 
#     Color.GREEN: np.array([[48, 85], [0, 255], [40, 139]]), 
#     # Color.RED: np.array([[0, 9], [231, 255], [144, 156]])     
# }

# regular camera (night 2)
HSV_LIMITS = {
    Color.YELLOW: np.array([[21, 30], [100, 255], [130, 177]]),
    Color.BLUE: np.array([[97, 179], [180, 255], [160, 209]]),
    Color.GREEN: np.array([[48, 85], [0, 255], [40, 139]]),
    # Color.RED: np.array([[0, 9], [231, 255], [144, 156]])
}


# regular camera (day)
# HSV_LIMITS = {
#     Color.YELLOW: np.array([[21, 30], [135, 255], [157, 177]]), 
#     Color.BLUE: np.array([[97, 179], [169, 255], [158, 255]]), 
#     Color.GREEN: np.array([[48, 85], [0, 255], [27, 156]]), 
#     # Color.RED: np.array([[0, 9], [170, 255], [144, 156]])     
# }

# depth camera
# HSV_LIMITS = {
#     # Color.ORANGE: np.array([[4, 17], [49, 255], [165, 255]]), 
#     Color.YELLOW: np.array([[22, 45], [70, 255], [82, 255]]), 
#     Color.BLUE: np.array([[56, 115], [205, 255], [134, 255]]), 
#     Color.GREEN: np.array([[54, 90], [92, 255], [59, 255]]),   
#     # Color.RED: np.array([[0, 179], [176, 226], [132, 172]])     
# }

# ArUco marker positions for perspective transform
ARUCO_SETTINGS = {
    'tr': {
        'cnt_x': 0.859,
        'cnt_y': 0.3835,
    },
}
USE_MULTIPLE_PERSPECTIVES = False

USE_ERROR_MAP = True

# Pixel-to-world coordinate offset (x, y) in meters
PIXEL_TO_WORLD_OFFSET = (-0.03, -0.01)

# Calibration interval in seconds (0 = once, >0 = periodic)
CALIBRATION_INTERVAL = 100.0

ERODE_DILATE_ITERATIONS = 2  # morphological open/close iterations

# Contour detection tolerances (lower = stricter)
CIRCLE_CONTOUR_TOLERANCE = 0.2
RECTANGLE_CONTOUR_TOLERANCE = 1.0
SQUARE_CONTOUR_TOLERANCE = 1.5
SQUARE_LENGTH_THRESH = 0.02  # side-length ratio threshold for squareness

# ── Object Detection / Tracking ─────────────────────────────────────
BUFFER_DURATION = 5.0  # seconds

CLUSTERING_SETTINGS = {
    ObjectType.DISK: {
        'eps': 0.04,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 2,
    },
    ObjectType.STRIP: {
        'eps': 0.06,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 2,
    },
    ObjectType.YELLOW_BLOCK: {
        'eps': 0.04,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7,
    },
    ObjectType.BLUE_BLOCK: {
        'eps': 0.04,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': float('inf'),
        'max_items': 7,
    },
    ObjectType.GREEN_BLOCK: {
        'eps': 0.04,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7,
    },
    ObjectType.RED_BLOCK: {
        'eps': 0.04,
        'min_samples': 2,
        'length_threshold': 2,
        'error_threshold': 0.02,
        'max_items': 7,
    },
}

STABILITY_THRESHOLDS = {
    ObjectType.DISK: {
        'position': 0.1,  # meters
        'quaternion': float('inf'),
    },
    ObjectType.STRIP: {
        'position': float('inf'),
        'quaternion': float('inf'),
    },
    ObjectType.YELLOW_BLOCK: {
        'position': 0.2,
        'quaternion': float('inf'),
        'angle': float('inf'),  # radians
    },
    ObjectType.BLUE_BLOCK: {
        'position': 0.2,
        'quaternion': float('inf'),
        'angle': float('inf'),
    },
    ObjectType.GREEN_BLOCK: {
        'position': 0.2,
        'quaternion': float('inf'),
        'angle': float('inf'),
    },
    ObjectType.RED_BLOCK: {
        'position': 0.2,
        'quaternion': float('inf'),
        'angle': float('inf'),
    },
}

# Presence/absence duration thresholds
PRESENCE_DURATION_THRESHOLD = 0.3  # seconds
ABSENCE_DURATION_TOLERANCE = 0.8  # seconds

# Moving average smoothing window
SMOOTHING_WINDOW_DURATION = 1.5  # seconds

# ── Structure Build Demo ────────────────────────────────────────────
STRUCTURE_BUILD_DEMO = True
EE_DEPTH_SCAN = False  # end-effector depth camera world mapping
RECORD_BAG = False

PILE_X_MIN = 0.76  # blocks with center x > this are in the pickup pile
MAX_PENDING_OBJECTS = 1
QUEUE_MOVEMENT_THRESHOLD = 0.06  # meters — matches DBSCAN eps
QUEUE_VALIDATION_GRACE_PERIOD = 5.0  # seconds after trajectory start
GRIP_FAILURE_RECOVERY = True

# Approximate XY occlusion radius per link (motor half-width + margin)
ARM_OCCLUSION_RADII = {
    'base':       0.035,  # X8 motor (~22.5 mm)
    'shoulder':   0.035,  # X8 motor
    'elbow':      0.025,  # X5 motor (~15.6 mm)
    'wrist_tilt': 0.025,  # X5 motor
    'wrist_roll': 0.025,  # X5 motor
    'tip_slide':  0.050,  # gripper base (100 mm wide / 2)
}

# ── Gravity Compensation ────────────────────────────────────────────
STARTUP_GRAV_DURATION = 2.0  # seconds
TEST_GRAVITY = False
TEST_GRIPPER = False
TEST_GRIPPER_EFFORT = -1.0  # Nm, constant closing effort (CALIBRATE)

# ── 3D World Mapping ────────────────────────────────────────────────


@dataclass
class WorldMapConfig:
    """Configuration for 3D world mapping and voxel grid.

    Includes Open3D WorldMap settings (range filtering, outlier removal,
    downsampling) and sparse VoxelStore settings (resolution, workspace
    bounds, log-odds priors, observation limits, decay, frustum FOV,
    and pruning).

    Attributes
    ----------
    range_min : float
        Minimum depth range in meters for point cloud filtering.
    range_max : float
        Maximum depth range in meters for point cloud filtering.
    voxel_resolution : float
        Voxel side length in meters.
    workspace_base_xy : np.ndarray
        XY position of the base motor in world frame.
    workspace_inner_radius : float
        Inner cylindrical workspace bound in meters (with leeway).
    workspace_outer_radius : float
        Outer cylindrical workspace bound in meters (with leeway).
    workspace_z_min : float
        Minimum Z workspace bound in meters.
    workspace_z_max : float
        Maximum Z workspace bound in meters.
    log_odds_prior : float
        Initial log-odds for new voxels (negative = skeptical).
    log_odds_hit : float
        Log-odds increment on observation.
    log_odds_miss : float
        Log-odds decrement on miss.
    log_odds_max : float
        Upper clamp for log-odds accumulation.
    log_odds_min : float
        Lower clamp for log-odds accumulation.
    obs_count_max : int
        Maximum observation count per voxel (caps decay recovery).
    decay_after_scans : int
        Number of scans before decay activates.
    decay_factor : float
        Multiplicative decay for stale positive log-odds (0 < f < 1).
    prune_interval : int
        Scans between dead-voxel garbage collection sweeps.
    confidence_threshold : float
        Log-odds floor for queries and frustum miss.
    publish_every_n_scans : int
        RViz PointCloud2 publishing throttle (1 = every scan).
    camera_hfov : float
        Horizontal FOV in radians for frustum-based miss model.
    camera_vfov : float
        Vertical FOV in radians for frustum-based miss model.
    kalman_enabled : bool
        Enable Kalman filter refinement of voxel positions.
    kalman_process_noise : float
        Kalman Q: process noise (low for static scene).
    kalman_measurement_noise : float
        Kalman R: measurement noise (~3 mm std at 0.3-0.6 m).
    """

    range_min: float = 0.2
    range_max: float = 0.8

    voxel_resolution: float = 0.005  # m/voxel

    workspace_base_xy: np.ndarray = field(
        default_factory=lambda: BASE_MOTOR_POS[:2].copy()
    )
    workspace_inner_radius: float = INNER_RADIUS - 0.1
    workspace_outer_radius: float = OUTER_RADIUS + 0.1
    workspace_z_min: float = 0.0
    workspace_z_max: float = 0.4

    log_odds_prior: float = -0.8
    log_odds_hit: float = 1.0
    log_odds_miss: float = -0.5
    log_odds_max: float = 3.5
    log_odds_min: float = -2.0

    obs_count_max: int = 20

    decay_after_scans: int = 6
    decay_factor: float = 0.3

    prune_interval: int = 5

    confidence_threshold: float = 0.0 # log-odds threshold for queries and frustum miss (probability 50%)

    publish_every_n_scans: int = 1

    camera_hfov: float = 1.22  # ~70 deg, conservative for RealSense
    camera_vfov: float = 0.79  # ~45 deg, conservative

    # Kalman refinement; TODO: tune, disable, or replace with more sophisticated method if it doesn't help
    kalman_enabled: bool = False
    kalman_process_noise: float = 1e-8       # Q: very low for static scene (blocks don't move)
    kalman_measurement_noise: float = 9e-6   # R: ~3mm std per axis (RealSense at 0.3-0.6m)

SCAN_INTERVAL = 0.5  # seconds between map scans

# Trapezoid ROI corners (normalized) for grip analysis
GRIP_TOP_FINGER_TRAP = [
    (0.75, 0.348), (0.825, 0.188), (0.998, 0.138), (0.994, 0.31),
]
GRIP_BLOCK_TRAP = [
    (0.797, 0.36), (0.997, 0.331), (0.997, 0.688), (0.806, 0.656),
]
GRIP_BOTTOM_FINGER_TRAP = [
    (0.827, 0.825), (0.742, 0.665), (0.997, 0.7), (0.997, 0.871),
]
