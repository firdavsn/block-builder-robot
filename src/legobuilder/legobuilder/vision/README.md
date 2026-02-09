# Vision Module

## High-Level Overview

The vision module handles computer vision processing for detecting LEGO components (disks and strips) in the workspace. It uses color-based segmentation, shape classification, and ArUco marker-based coordinate transformation to convert camera pixels into world coordinates.

### Architecture

```
USB Camera (640x480 @ 15fps)
          |
          v
    +-------------+
    | DetectorNode| (ROS wrapper)
    +------+------+
           |
           v
    +-------------+
    |  Detector   | (Core CV pipeline)
    |             |
    |  +--------+ |     +--------+
    |  | Color  | |     | Mapper | (ArUco-based)
    |  | Filter | |     | pixel  |
    |  +--------+ |     |   ->   |
    |      |      |     | world  |
    |      v      |     +--------+
    |  +--------+ |          |
    |  |Contour | |          |
    |  |Extract |-+----------+
    |  +--------+ |
    |      |      |
    |      v      |
    |  +--------+ |
    |  | Shape  | |
    |  |Classify| |
    |  +--------+ |
    +------+------+
           |
           v
    ContourInfoArray -> Brain Node
```

### Files

| File | Purpose |
|------|---------|
| `detector.py` | ROS node wrapper - handles subscriptions, publications, message conversion |
| `detection.py` | Core detection pipeline - color filtering, contour extraction, shape classification |
| `mapping.py` | Pixel-to-world coordinate transformation using ArUco markers |
| `schemas.py` | Data models (ContourInfo, CircleContourInfo, RectangleContourInfo, Object, ObjectType) |

## Implementation Methods

### Color-Based Segmentation (`detection.py`)

Objects are detected using HSV color space filtering:

1. **RGB to HSV conversion**: More robust to lighting variations
2. **Threshold application**: Isolate target color (default: orange)
   ```
   Orange: H[10-25], S[76-255], V[210-255]
   ```
3. **Morphological operations**: Erode -> Dilate(2x) -> Erode to clean noise
4. **Contour extraction**: OpenCV `findContours()` with external retrieval

### Shape Classification (`detection.py`)

Each contour is classified as a circle (DISK) or rectangle (STRIP):

**Circle Detection**:
- Fit minimum enclosing circle using `cv2.minEnclosingCircle()`
- Compare theoretical area (pi * r^2) vs actual contour area
- Accept if difference < tolerance (default 20%)
- Convert center to world coordinates via Mapper

**Rectangle Detection**:
- Fit minimum area bounding rectangle using `cv2.minAreaRect()`
- Compare rectangle area vs enclosing circle area ratio
- Compute orientation angle from bottom corner to longest edge corner using `atan2`
- Generate quaternion for Z-axis rotation: `(0, 0, sin(angle/2), cos(angle/2))`
- Convert center and corners to world coordinates via Mapper

### Coordinate Transformation (`mapping.py`)

The **Mapper** class converts pixel coordinates to world coordinates using ArUco markers:

1. **Marker Detection**: 4 ArUco markers (DICT_4X4_50, IDs 1-4) at workspace corners
2. **Quadrant Processing**: Each image quadrant is processed separately with contrast enhancement (CLAHE)
3. **Perspective Transform**: OpenCV `getPerspectiveTransform()` computed per quadrant
4. **Coordinate Mapping**:
   - If `use_multiple_perspectives=False`: Inverse Distance Weighting (IDW) interpolates between all 4 transforms
   - If `use_multiple_perspectives=True`: Uses only first available transform
5. **Offset Correction**: Applies calibration offset from config

```
Marker Layout (ArUco 4x4 dictionary):
  TL(1,2,3,4) ----------- TR(1,2,3,4)
      |                       |
      |     Workspace         |
      |                       |
  BL(1,2,3,4) ----------- BR(1,2,3,4)

Each quadrant detects all 4 markers for its perspective transform
```

**IDW Interpolation**:
```python
weights = 1.0 / (distances + epsilon)
weights = weights / sum(weights)
world_coord = sum(world_coords * weights)
```

### Data Models (`schemas.py`)

**ContourInfo** base class:
- `t`: Timestamp in seconds
- `frame_idx`: Frame index
- `is_circle`, `is_rectangle`: Type flags

**CircleContourInfo** (extends ContourInfo):
- `center_uv`: Pixel coordinates
- `center_xy`: World coordinates (meters)
- `radius`: Pixel radius

**RectangleContourInfo** (extends ContourInfo):
- `center_uv`, `center_xy`: Center in pixels and world
- `corner_uvs`, `corner_xys`: 4 corners in pixels and world
- `length`, `width`: Pixel dimensions
- `angle`: Radians (orientation)
- `quaternion`: (x, y, z, w) for 3D orientation

**Object**: Unified detection result with:
- `obj_type`: ObjectType.DISK or ObjectType.STRIP
- `center_xyz`: World coordinates (z typically 0)
- `quaternion`: Orientation (for STRIPs)
- `t`, `frame_idx`: Temporal information
- `obj_label`: Cluster label (set by ObjectProcessor)
- `contour_info`: Original contour data

**ObjectType** enum:
- `DISK = 0`
- `STRIP = 1`

## Usage

### Launch

```bash
# Via launch file (starts camera + detector)
ros2 launch legobuilder detector.launch.py

# Direct execution (requires camera running separately)
ros2 run legobuilder detector
```

### ROS Topics

**Subscriptions**:
- `/image_raw` (Image) - Camera frames (RGB8 encoding)
- `brain/heartbeat` (Bool) - Brain health monitoring
- `manipulator/heartbeat` (Bool) - Manipulator health monitoring

**Publications**:
- `detector/contour_info` (ContourInfoArray) - Raw contours sent to brain
- `detector/detected_objects` (ObjectArray) - Legacy object array (backward compatibility)
- `detector/annotated` (Image) - Visualization with detected shapes annotated
- `detector/binary` (Image) - HSV-filtered binary mask
- `detector/raw` (Image) - Unprocessed camera frame
- `detector/heartbeat` (Bool) - Detector health signal

### Configuration

Key parameters in `config.py`:

```python
# Color Detection
HSV_LIMITS = {
    'orange': np.array([[10, 25], [76, 255], [210, 255]])
}

# Shape Detection
CIRCLE_CONTOUR_TOLERANCE = 0.2      # 20% area difference allowed
RECTANGLE_CONTOUR_TOLERANCE = 0.2
ERODE_DILATE_ITERATIONS = 3

# ArUco Calibration
USE_MULTIPLE_PERSPECTIVES = True/False
PIXEL_TO_WORLD_OFFSET = (-0.01, 0.015)
ARUCO_SETTINGS = {
    'tl': {'cnt_x': 0.14, 'cnt_y': 0.7975},
    'tr': {'cnt_x': 0.987, 'cnt_y': 0.7975},
    'bl': {'cnt_x': 0.14, 'cnt_y': 0.108},
    'br': {'cnt_x': 0.987, 'cnt_y': 0.108}
}

# Object Dimensions (meters)
DISK_RADIUS = 0.02
DISK_THICKNESS = 0.0075
STRIP_LENGTH = 0.112
STRIP_WIDTH = 0.025
```

### Camera Configuration

The launch file configures the USB camera:
- Device: `/dev/video0`
- Resolution: 640x480
- Frame rate: 15 FPS
- Format: YUYV -> RGB conversion

## Summary

The vision module provides reliable object detection through:

- **HSV color filtering** for robust color-based segmentation
- **Shape classification** distinguishes circles (DISKs) from rectangles (STRIPs)
- **ArUco marker calibration** enables accurate pixel-to-world transformation
- **IDW interpolation** improves accuracy across the entire workspace
- **Quaternion representation** captures strip orientation for manipulation planning
- **CLAHE contrast enhancement** improves marker detection in varying lighting

The module outputs raw contours to the brain node, which handles temporal filtering and stability detection. This separation allows the vision system to run at full frame rate while the brain manages detection confidence.

**Data Flow**:
```
Camera Frame -> Color Filter -> Morphological Ops -> Contour Extract -> Shape Classify -> Coordinate Transform -> ContourInfoArray -> Brain
```
