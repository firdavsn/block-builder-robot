import time

import numpy as np
import cv2

def increase_contrast_clahe(frame, clip_limit=2.0, grid_size=(8,8)):
    # 1. Convert to LAB color space
    lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB)
    
    # 2. Split the channels
    l, a, b = cv2.split(lab)
    
    # 3. Create CLAHE object and apply to L channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    cl = clahe.apply(l)
    
    # 4. Merge the enhanced L channel back with A and B
    limg = cv2.merge((cl, a, b))
    
    # 5. Convert back to RGB
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    
    return final

class Mapper:
    def __init__(self, use_multiple_perspectives: bool, aruco_settings: dict, pixel_to_world_offset: tuple[float, float], calibration_interval: float, logger):
        self.use_multiple_perspectives = use_multiple_perspectives
        self.aruco_settings = aruco_settings
        self.pixel_to_world_offset = pixel_to_world_offset
        self.calibration_interval = calibration_interval
        self.logger = logger
        self.perspective_transforms = {}
        self.marker_pixel_centers = {}
        self.is_calibrated = False
        self._last_calibration_time = 0.0
        self._needs_recalibration = False

    def ensure_valid_mapping(self, frame: np.ndarray):
        if not self.is_calibrated:
            self.set_mapping(frame)
            if self.perspective_transforms == {}:
                self.logger.warning("Perspective transform not set. Either markers not present or obstructed by objects.")
                return False
            self.logger.info("Perspective transform set")
            self.is_calibrated = True
            self._last_calibration_time = time.time()
            return True

        if self._needs_recalibration:
            # NOTE: no need to copy because these dicts get set to new initialized dicts in set_mapping
            prev_transforms = self.perspective_transforms
            prev_centers = self.marker_pixel_centers
            self.set_mapping(frame)
            if self.perspective_transforms == {}:
                self.perspective_transforms = prev_transforms
                self.marker_pixel_centers = prev_centers
                self.logger.warning("Recalibration failed, keeping previous calibration.")
                return True
            self.logger.info("Perspective transform recalibrated")
            self._needs_recalibration = False
            self._last_calibration_time = time.time()
            return True

        if (self.calibration_interval > 0
                and (time.time() - self._last_calibration_time) >= self.calibration_interval):
            self._needs_recalibration = True

        return True
    
    def set_mapping(self, frame: np.ndarray):
        if frame is None:
            self.logger.warning("set_perspective_transform: Frame is None")
            return
        
        frame = frame.copy()
        
        perspective_transforms = {}
        marker_pixel_centers = {}
        missing_markers = []
        
        for name, _ in self.aruco_settings.items():
            if name == 'tl':
                mask_incl = np.zeros(frame.shape[:2], dtype="uint8")
                mask_incl[0:frame.shape[0]//2, 0:frame.shape[1]//2] = 1
                
                # increase contrast
                frame = increase_contrast_clahe(frame, clip_limit=3.0, grid_size=(8,8))

            elif name == 'tr':
                mask_incl = np.ones(frame.shape[:2], dtype="uint8")
                # mask_incl[0:frame.shape[0]//2, frame.shape[1]//2:frame.shape[1]] = 1
            elif name == 'bl':
                mask_incl = np.zeros(frame.shape[:2], dtype="uint8")
                mask_incl[frame.shape[0]//2:frame.shape[0], 0:frame.shape[1]//2] = 1
            elif name == 'br':
                mask_incl = np.zeros(frame.shape[:2], dtype="uint8")
                mask_incl[frame.shape[0]//2:frame.shape[0], frame.shape[1]//2:frame.shape[1]] = 1
            else:
                self.logger.warning(f"set_perspective_transform: Unknown Aruco setting name {name}")
                continue
            new_frame = cv2.bitwise_and(frame, frame, mask=mask_incl)
            
            # Detect the Aruco markers (using the 4X4 dictionary).
            markerCorners, markerIds, _ = cv2.aruco.detectMarkers(
                new_frame, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))

            # Abort if not all markers are detected.
            if (markerIds is None or len(markerIds) != 4 or
                set(markerIds.flatten()) != set([1,2,3,4])):
                self.logger.warning(f"set_perspective_transform: marker {name} not detected")
                missing_markers.append(name)
                continue

            # Determine the center of the marker pixel coordinates.
            uvMarkers = np.zeros((4,2), dtype='float32')
            for i in range(4):
                uvMarkers[markerIds[i]-1,:] = np.mean(markerCorners[i], axis=1)
                
            # Calculate the matching World coordinates of the 4 Aruco markers.
            DX = 1.296 / 2
            DY = 0.642 / 2
            x0 = 0
            y0 = 0
            xyMarkers = np.float32([[x0+dx, y0+dy] for (dx, dy) in
                                    [(-DX, DY), (DX, DY), (-DX, -DY), (DX, -DY)]])
        
            M = cv2.getPerspectiveTransform(uvMarkers, xyMarkers)
            perspective_transforms[name] = M
            marker_pixel_centers[name] = np.mean(uvMarkers, axis=0)
        
        if len(missing_markers) > 0 and self.use_multiple_perspectives:
            self.logger.warning(f"set_perspective_transform: Missing markers ({missing_markers}) for multiple perspectives, not setting transforms")
            return
        else:
            self.perspective_transforms = perspective_transforms
            self.marker_pixel_centers = marker_pixel_centers
            
        self.logger.debug(f"Perspective transforms: {self.perspective_transforms}")
    
    def pixel2world(self, u: int, v: int) -> tuple[float, float]:
        def _pixel_to_world(uv: tuple[int, int], M: np.ndarray, aruco_cnt_xy: tuple[float, float]) -> tuple[float, float]:
            u, v = uv
            cnt_x, cnt_y = aruco_cnt_xy
            uvObj = np.float32([u, v])
            xyObj = cv2.perspectiveTransform(uvObj.reshape(1,1,2), M).reshape(2)
            world_coord = (cnt_x + xyObj[0], cnt_y + xyObj[1])
            return world_coord
        
        # Interpolate the pixel to world coordinate using multiple perspective transforms
        if not self.use_multiple_perspectives:
            world_coords = []
            distances = []
            for name, M in self.perspective_transforms.items():
                aruco_settings = self.aruco_settings[name]
                world_coord = _pixel_to_world((u, v), M, (aruco_settings['cnt_x'], aruco_settings['cnt_y']))
                world_coords.append(world_coord)

                marker_uv = self.marker_pixel_centers[name]
                dist = np.sqrt((u - marker_uv[0])**2 + (v - marker_uv[1])**2)
                distances.append(dist)

            world_coords = np.array(world_coords)
            distances = np.array(distances)

            # Inverse distance weighting (add epsilon to avoid division by zero)
            weights = 1.0 / (distances + 1e-6)
            weights = weights / np.sum(weights)

            weighted_coord = np.sum(world_coords * weights[:, np.newaxis], axis=0)
            return (weighted_coord[0] + self.pixel_to_world_offset[0], weighted_coord[1] + self.pixel_to_world_offset[1])
        else:
            # use top-left perspective transform only
            first_name = list(self.perspective_transforms.keys())[0]
            aruco_settings = self.aruco_settings[first_name]
            M = self.perspective_transforms[first_name]
            aruco_cnt_xy = (aruco_settings['cnt_x'], aruco_settings['cnt_y'])
            world_coord = _pixel_to_world((u, v), M, aruco_cnt_xy)
            return (world_coord[0] + self.pixel_to_world_offset[0], world_coord[1] + self.pixel_to_world_offset[1])