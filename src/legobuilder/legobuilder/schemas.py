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

    @classmethod
    def from_str(cls, color_str: str):
        color_str = color_str.lower()
        if color_str == 'orange':
            return Color.ORANGE
        elif color_str == 'yellow':
            return Color.YELLOW
        elif color_str == 'blue':
            return Color.BLUE
        elif color_str == 'green':
            return Color.GREEN
        elif color_str == 'red':
            return Color.RED
        else:
            raise ValueError(f"Unknown color string: {color_str}")

class ContourInfo(BaseModel):
    t: float  # timestamp in seconds
    frame_idx: int
    is_circle: bool = False
    is_rectangle: bool = False
    is_square: bool = False
    color: Color = None

class CircleContourInfo(ContourInfo):
    center_uv: tuple[int, int]
    center_xy: tuple[float, float]
    radius: int

class RectangleContourInfo(ContourInfo):
    center_uv: tuple[int, int]
    center_xy: tuple[float, float]
    length: int # pixel
    width: int # pixel
    corner_uvs: list[tuple[int, int]] = None
    corner_xys: list[tuple[float, float]] = None
    angle: float = None            # rad north of x-axis
    quaternion: tuple[float, float, float, float] = None  # [x, y, z, w]

class SquareContourInfo(ContourInfo):
    center_uv: tuple[int, int]
    center_xy: tuple[float, float]
    size: int # pixel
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

    @classmethod    
    def block_from_color(cls, color: Color):
        if color == Color.YELLOW:
            return ObjectType.YELLOW_BLOCK
        elif color == Color.BLUE:
            return ObjectType.BLUE_BLOCK
        elif color == Color.GREEN:
            return ObjectType.GREEN_BLOCK
        elif color == Color.RED:
            return ObjectType.RED_BLOCK
        else:
            raise ValueError(f"No block type for color {color}")


class Object(BaseModel):
    t: float  # timestamp in seconds
    frame_idx: int
    obj_type: ObjectType
    center_xyz: tuple[float, float, float] # z most likely 0
    angle: float = None # rad north of x-axis
    quaternion: tuple[float, float, float, float] = None  # [x, y, z, w]
    corner_xys: Optional[list[tuple[float, float]]] = None
    obj_label: Optional[int] = None
    contour_info: Optional[ContourInfo] = None
    
    