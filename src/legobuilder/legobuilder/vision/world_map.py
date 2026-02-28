"""
3D world mapping via depth camera fusion.

Supports two modes:
  - TSDF volume integration (Open3D ScalableTSDFVolume) for noise-averaged reconstruction
  - Simple voxel-downsampled point cloud accumulation for lightweight use

The WorldMap class is node-agnostic: it is a pure Python data structure that can be
owned by any ROS node (typically the detector node).
"""

import numpy as np
import open3d as o3d
from typing import Optional

from legobuilder.config import WorldMapConfig, T_CAMERA_TIP_TRANSLATION, T_CAMERA_TIP_RPY
from legobuilder.kinematics.transform_utils import T_from_Rp, R_from_RPY


class WorldMap:
    """
    Maintains a 3D map of the environment by fusing depth images from multiple
    camera poses into a unified representation.

    The camera pose in world frame is:
        T_world_camera = T_world_tip @ T_tip_camera
    where T_world_tip comes from FK (sent by the brain), and T_tip_camera is
    the fixed calibration offset for the camera mounting on the end-effector.
    """

    def __init__(self, config: Optional[WorldMapConfig] = None, logger=None):
        """
        Args:
            config: WorldMapConfig with TSDF/accumulation parameters.
            logger: Optional ROS-style logger for diagnostics.
        """
        self.config = config or WorldMapConfig()
        self._logger = logger
        self._frame_count = 0

        # Default camera intrinsics (updated from CameraInfo at runtime)
        self._intrinsics = o3d.camera.PinholeCameraIntrinsic(
            width=1280, height=720,
            fx=640.0, fy=640.0, cx=640.0, cy=360.0
        )
        self._intrinsics_set = False

        # Camera-to-tip fixed transform
        self._T_tip_camera = self._build_camera_offset()

        # Initialize storage
        self._init_storage()

    def _init_storage(self):
        """Initialize or reinitialize the TSDF volume or accumulated cloud."""
        if self.config.use_tsdf:
            self._volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=self.config.voxel_length,
                sdf_trunc=self.config.sdf_trunc,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            )
        else:
            self._accumulated_cloud = o3d.geometry.PointCloud()

    def _build_camera_offset(self) -> np.ndarray:
        """
        Build the fixed 4x4 transform from the tip FK frame to the camera
        optical frame, using the calibration constants from config.
        """
        R = R_from_RPY(*T_CAMERA_TIP_RPY)
        p = np.array(T_CAMERA_TIP_TRANSLATION, dtype=float)
        return T_from_Rp(R, p)

    @property
    def T_tip_camera(self) -> np.ndarray:
        """The fixed tip-to-camera mounting offset transform."""
        return self._T_tip_camera.copy()

    def update_intrinsics(self, width: int, height: int,
                          fx: float, fy: float, cx: float, cy: float):
        """
        Update camera intrinsics from actual camera parameters.
        Typically called once when a CameraInfo message is first received.
        """
        self._intrinsics = o3d.camera.PinholeCameraIntrinsic(
            width=width, height=height,
            fx=fx, fy=fy, cx=cx, cy=cy,
        )
        self._intrinsics_set = True
        if self._logger:
            self._logger.info(
                f"WorldMap: intrinsics updated — {width}x{height} "
                f"fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}"
            )

    def update_intrinsics_from_camera_info(self, camera_info_msg):
        """
        Update intrinsics from a sensor_msgs/CameraInfo message.

        Args:
            camera_info_msg: ROS CameraInfo message with K matrix.
        """
        K = camera_info_msg.k
        self.update_intrinsics(
            width=camera_info_msg.width,
            height=camera_info_msg.height,
            fx=K[0], fy=K[4], cx=K[2], cy=K[5],
        )

    # ─── Integration ──────────────────────────────────────────────────

    def integrate(self, depth_image: np.ndarray, T_world_camera: np.ndarray,
                  color_image: Optional[np.ndarray] = None):
        """
        Integrate a single depth frame into the map.

        This is the main entry point, called by the detector on each scan.

        Args:
            depth_image: HxW uint16 array (raw depth in sensor units, e.g. mm).
            T_world_camera: 4x4 camera-to-world homogeneous transform.
            color_image: Optional HxWx3 uint8 RGB image for colored point clouds.
        """
        depth_m = self._preprocess_depth(depth_image)

        if self.config.use_tsdf:
            self._integrate_tsdf(depth_m, color_image, T_world_camera)
        else:
            self._integrate_accumulate(depth_m, color_image, T_world_camera)

        self._frame_count += 1
        if self._logger:
            self._logger.debug(f"WorldMap: integrated frame {self._frame_count}")

    def _preprocess_depth(self, depth_image: np.ndarray) -> np.ndarray:
        """
        Scale raw depth to meters and filter out-of-range pixels.

        Returns:
            Float32 depth image in meters; invalid pixels set to 0.
        """
        depth_m = depth_image.astype(np.float32) * self.config.depth_scale
        depth_m[depth_m < self.config.depth_min] = 0.0
        depth_m[depth_m > self.config.depth_max] = 0.0
        return depth_m

    def _integrate_tsdf(self, depth_m: np.ndarray,
                        color_image: Optional[np.ndarray],
                        T_world_camera: np.ndarray):
        """Integrate one frame into the TSDF volume."""
        depth_o3d = o3d.geometry.Image(depth_m)

        if color_image is not None:
            color_o3d = o3d.geometry.Image(np.ascontiguousarray(color_image))
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d, depth_o3d,
                depth_scale=1.0,  # already in meters
                depth_trunc=self.config.depth_max,
                convert_rgb_to_intensity=False,
            )
        else:
            # Create a dummy white color image
            h, w = depth_m.shape[:2]
            white = np.full((h, w, 3), 255, dtype=np.uint8)
            color_o3d = o3d.geometry.Image(white)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d, depth_o3d,
                depth_scale=1.0,
                depth_trunc=self.config.depth_max,
                convert_rgb_to_intensity=False,
            )

        # Open3D expects the extrinsic as world-to-camera (camera extrinsic matrix)
        extrinsic = np.linalg.inv(T_world_camera)
        self._volume.integrate(rgbd, self._intrinsics, extrinsic)

    def _integrate_accumulate(self, depth_m: np.ndarray,
                              color_image: Optional[np.ndarray],
                              T_world_camera: np.ndarray):
        """Simple accumulation: depth → point cloud → transform → merge → downsample."""
        depth_o3d = o3d.geometry.Image(depth_m)

        if color_image is not None:
            color_o3d = o3d.geometry.Image(np.ascontiguousarray(color_image))
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_o3d, depth_o3d,
                depth_scale=1.0,
                depth_trunc=self.config.depth_max,
                convert_rgb_to_intensity=False,
            )
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self._intrinsics)
        else:
            pcd = o3d.geometry.PointCloud.create_from_depth_image(depth_o3d, self._intrinsics)

        # Transform from camera frame to world frame
        pcd.transform(T_world_camera)

        # Merge with accumulated cloud
        self._accumulated_cloud += pcd

        # Downsample to bound memory
        self._accumulated_cloud = self._accumulated_cloud.voxel_down_sample(
            voxel_size=self.config.downsample_voxel_size
        )

    # ─── Extraction ───────────────────────────────────────────────────

    def get_point_cloud(self, remove_outliers: bool = True) -> o3d.geometry.PointCloud:
        """
        Extract the current map as an Open3D PointCloud.

        Args:
            remove_outliers: If True, apply statistical outlier removal.

        Returns:
            Point cloud in world frame.
        """
        if self.config.use_tsdf:
            pcd = self._volume.extract_point_cloud()
        else:
            pcd = o3d.geometry.PointCloud(self._accumulated_cloud)

        if remove_outliers and len(pcd.points) > 0:
            pcd, _ = pcd.remove_statistical_outlier(
                nb_neighbors=self.config.outlier_nb_neighbors,
                std_ratio=self.config.outlier_std_ratio,
            )

        return pcd

    def get_mesh(self) -> o3d.geometry.TriangleMesh:
        """
        Extract a triangle mesh via marching cubes (TSDF mode only).

        Returns:
            Triangle mesh in world frame.

        Raises:
            RuntimeError: If not in TSDF mode.
        """
        if not self.config.use_tsdf:
            raise RuntimeError("Mesh extraction is only supported in TSDF mode")
        return self._volume.extract_triangle_mesh()

    def get_numpy_points(self, remove_outliers: bool = True) -> np.ndarray:
        """
        Get map points as an Nx3 numpy array.

        Returns:
            Nx3 float64 array of (x, y, z) in world frame.
            Empty (0, 3) array if no data.
        """
        pcd = self.get_point_cloud(remove_outliers=remove_outliers)
        points = np.asarray(pcd.points)
        if len(points) == 0:
            return np.empty((0, 3), dtype=np.float64)
        return points

    # ─── Spatial Queries ──────────────────────────────────────────────

    def query_height(self, x: float, y: float,
                     radius: float = 0.02) -> Optional[float]:
        """
        Query the surface height (max Z) at a given (x, y) location.

        Useful for determining block stacking heights.

        Args:
            x, y: World coordinates to query.
            radius: XY search radius in meters.

        Returns:
            Max Z value within the radius, or None if no points found.
        """
        points = self.get_numpy_points(remove_outliers=True)
        if len(points) == 0:
            return None

        dists_xy = np.linalg.norm(points[:, :2] - np.array([x, y]), axis=1)
        mask = dists_xy < radius
        if not np.any(mask):
            return None

        return float(np.max(points[mask, 2]))

    def query_region(self, center: np.ndarray,
                     radius: float) -> o3d.geometry.PointCloud:
        """
        Get all points within a given radius of a 3D center point.

        Uses a KD-tree for efficient spatial lookup.

        Args:
            center: 3D point [x, y, z] in world frame.
            radius: Search radius in meters.

        Returns:
            Point cloud containing only the points within the sphere.
        """
        pcd = self.get_point_cloud(remove_outliers=False)
        if len(pcd.points) == 0:
            return o3d.geometry.PointCloud()

        kdtree = o3d.geometry.KDTreeFlann(pcd)
        _, indices, _ = kdtree.search_radius_vector_3d(center.astype(np.float64), radius)

        if len(indices) == 0:
            return o3d.geometry.PointCloud()

        return pcd.select_by_index(indices)

    # ─── Lifecycle ────────────────────────────────────────────────────

    def reset(self):
        """Clear the map and reinitialize storage."""
        self._frame_count = 0
        self._init_storage()
        if self._logger:
            self._logger.info("WorldMap: reset")

    @property
    def frame_count(self) -> int:
        """Number of depth frames integrated so far."""
        return self._frame_count

    @property
    def has_data(self) -> bool:
        """Whether at least one frame has been integrated."""
        return self._frame_count > 0

    # ─── Persistence ──────────────────────────────────────────────────

    def save(self, path: str):
        """
        Save the current map as a .ply point cloud file.

        Args:
            path: File path (should end in .ply).
        """
        pcd = self.get_point_cloud(remove_outliers=True)
        o3d.io.write_point_cloud(path, pcd)
        if self._logger:
            self._logger.info(f"WorldMap: saved {len(pcd.points)} points to {path}")

    @staticmethod
    def load(path: str) -> o3d.geometry.PointCloud:
        """
        Load a point cloud from a .ply file.

        Args:
            path: File path to load.

        Returns:
            Open3D PointCloud.
        """
        return o3d.io.read_point_cloud(path)
