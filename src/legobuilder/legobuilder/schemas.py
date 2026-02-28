from pydantic import BaseModel
from enum import Enum
from typing import Optional
import numpy as np
from dataclasses import dataclass

class Color(Enum):
    ORANGE = 0
    YELLOW = 1
    BLUE = 2
    GREEN = 3
    RED = 4

class ContourInfo(BaseModel):
    t: float  # timestamp in seconds
    frame_idx: int
    is_circle: bool = False
    is_rectangle: bool = False
    color: Color = None

class CircleContourInfo(ContourInfo):
    center_uv: tuple[int, int]
    center_xy: tuple[float, float]
    radius: int

class RectangleContourInfo(ContourInfo):
    center_uv: tuple[int, int]
    center_xy: tuple[float, float]
    length: int
    width: int
    corner_uvs: list[tuple[int, int]] = None
    corner_xys: list[tuple[float, float]] = None
    angle: float = None            # rad north of x-axis
    quaternion: tuple[float, float, float, float] = None  # [x, y, z, w]

class BlockContourInfo(ContourInfo):
    """
    Blocks are always squares.
    """
    center_uv: tuple[int, int]
    center_xy: tuple[float, float]
    size: int
    corner_uvs: list[tuple[int, int]] = None
    corner_xys: list[tuple[float, float]] = None
    angle: float = None            # rad north of x-axis
    quaternion: tuple[float, float, float, float] = None  # [x, y, z, w]

class ObjectType(Enum):
    YELLOW_BLOCK = 1
    BLUE_BLOCK = 2
    GREEN_BLOCK = 3
    RED_BLOCK = 4
    
    DISK = 5
    STRIP = 6

    def is_block(self):
        return self in {ObjectType.YELLOW_BLOCK, ObjectType.BLUE_BLOCK, ObjectType.GREEN_BLOCK, ObjectType.RED_BLOCK}


class Object(BaseModel):
    t: float  # timestamp in seconds
    frame_idx: int
    obj_type: ObjectType
    center_xyz: tuple[float, float, float] # z most likely 0
    quaternion: tuple[float, float, float, float] = None  # [x, y, z, w]
    obj_label: Optional[int] = None
    contour_info: Optional[ContourInfo] = None
    
    