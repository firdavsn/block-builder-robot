import numpy as np
from enum import IntEnum
from dataclasses import dataclass, field
from typing import List

from legobuilder.config import (
    GRIP_TOP_FINGER_TRAP, GRIP_BLOCK_TRAP, GRIP_BOTTOM_FINGER_TRAP,
    GRIP_IMAGE_CROP_X,
    GRIP_COLUMN_STD_THRESHOLD,
    GRIP_DIAGONAL_MIN_COLS, GRIP_PARTIAL_MIN_COLS,
)


class GripQuality(IntEnum):
    GOOD = 0
    DIAGONAL = 1
    PARTIAL = 2
    LOW = 3
    HIGH = 4
    NO_FRAME = 5


@dataclass
class GripAnalysisResult:
    quality: GripQuality
    diagonal_score: float = 0.0   # mean of column stds (roll summary)
    height_score: float = 0.0     # block_mean - finger_mean
    column_stds: List[float] = field(default_factory=list)
    n_high_columns: int = 0


class GripAnalyzer:

    def __init__(self):
        # Pre-compute crop-adjusted trapezoid coordinates (normalized 0-1)
        self._block_trap = self._adjust_for_crop(GRIP_BLOCK_TRAP)
        self._top_finger_trap = self._adjust_for_crop(GRIP_TOP_FINGER_TRAP)
        self._bot_finger_trap = self._adjust_for_crop(GRIP_BOTTOM_FINGER_TRAP)

    @staticmethod
    def _adjust_for_crop(trap):
        """Remap normalized x-coords from original image space to cropped space."""
        crop = GRIP_IMAGE_CROP_X
        scale = 1.0 - crop
        return [((x - crop) / scale, y) for x, y in trap]

    @staticmethod
    def _polygon_mask(h, w, vertices):
        """Boolean mask for a convex polygon. Vertices as normalized (x,y) tuples."""
        # Convert normalized to pixel coords
        pts = [(x * w, y * h) for x, y in vertices]
        Y, X = np.mgrid[:h, :w]
        n = len(pts)
        # Cross-product test: inside if all same sign (handles CW or CCW)
        crosses = []
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            crosses.append((x2 - x1) * (Y - y1) - (y2 - y1) * (X - x1))
        all_pos = np.ones((h, w), dtype=bool)
        all_neg = np.ones((h, w), dtype=bool)
        for c in crosses:
            all_pos &= (c >= 0)
            all_neg &= (c <= 0)
        return all_pos | all_neg

    def _interpolate_trap_y(self, trap, x_frac):
        """Get y bounds at a given x within a trapezoid (TL, TR, BR, BL order)."""
        tl, tr, br, bl = trap
        # Top edge: TL -> TR
        dx_top = tr[0] - tl[0]
        t_top = (x_frac - tl[0]) / dx_top if abs(dx_top) > 1e-9 else 0.5
        t_top = np.clip(t_top, 0, 1)
        y_top = tl[1] + t_top * (tr[1] - tl[1])
        # Bottom edge: BL -> BR
        dx_bot = br[0] - bl[0]
        t_bot = (x_frac - bl[0]) / dx_bot if abs(dx_bot) > 1e-9 else 0.5
        t_bot = np.clip(t_bot, 0, 1)
        y_bot = bl[1] + t_bot * (br[1] - bl[1])
        return float(y_top), float(y_bot)

    def analyze(self, depth_map: np.ndarray) -> GripAnalysisResult:
        """
        Analyze a depth map to determine grip quality.

        Args:
            depth_map: 2D uint8 array (H, W) from Depth Anything.
                       Higher value = closer to camera.
                       Expected to be already cropped (left portion removed).
        """
        h, w = depth_map.shape[:2]

        # ── 1. Roll check: 5 columns within block trapezoid ──
        block_xs = [x for x, y in self._block_trap]
        x_min, x_max = min(block_xs), max(block_xs)
        # Extend sampling left of the trapezoid for better coverage
        x_span = x_max - x_min
        col_positions = np.linspace(x_min - x_span * 0.5, x_max, 10)

        column_stds = []
        for cx in col_positions:
            y_top, y_bot = self._interpolate_trap_y(self._block_trap, cx)
            px = int(cx * w)
            py_top = max(0, int(y_top * h))
            py_bot = min(h, int(y_bot * h))
            px = max(0, min(w - 1, px))

            if py_bot > py_top + 1:
                col_depths = depth_map[py_top:py_bot, px].astype(np.float64)
                column_stds.append(float(np.std(col_depths)))
            else:
                column_stds.append(0.0)

        n_high = sum(1 for s in column_stds if s > GRIP_COLUMN_STD_THRESHOLD)
        diagonal_score = float(np.mean(column_stds))

        if n_high >= GRIP_DIAGONAL_MIN_COLS:
            return GripAnalysisResult(
                quality=GripQuality.DIAGONAL,
                diagonal_score=diagonal_score,
                column_stds=column_stds,
                n_high_columns=n_high,
            )

        if n_high >= GRIP_PARTIAL_MIN_COLS:
            return GripAnalysisResult(
                quality=GripQuality.PARTIAL,
                diagonal_score=diagonal_score,
                column_stds=column_stds,
                n_high_columns=n_high,
            )

        # ── 2. Height check: block depth vs finger depth (runtime) ──
        block_mask = self._polygon_mask(h, w, self._block_trap)
        top_mask = self._polygon_mask(h, w, self._top_finger_trap)
        bot_mask = self._polygon_mask(h, w, self._bot_finger_trap)

        block_pixels = depth_map[block_mask].astype(np.float64)
        top_pixels = depth_map[top_mask].astype(np.float64)
        bot_pixels = depth_map[bot_mask].astype(np.float64)

        if len(block_pixels) == 0 or len(top_pixels) == 0 or len(bot_pixels) == 0:
            return GripAnalysisResult(quality=GripQuality.NO_FRAME)

        block_mean = float(np.mean(block_pixels))
        finger_mean = float(np.mean(top_pixels) + np.mean(bot_pixels)) / 2.0
        height_score = block_mean - finger_mean

        if height_score < 0:
            return GripAnalysisResult(
                quality=GripQuality.LOW,
                diagonal_score=diagonal_score,
                height_score=height_score,
                column_stds=column_stds,
                n_high_columns=n_high,
            )

        # HIGH is detected by checking LOW at 180° wrist roll, not here.

        # ── 3. All checks passed ──
        return GripAnalysisResult(
            quality=GripQuality.GOOD,
            diagonal_score=diagonal_score,
            height_score=height_score,
            column_stds=column_stds,
            n_high_columns=n_high,
        )
