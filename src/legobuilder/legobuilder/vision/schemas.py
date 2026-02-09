from pydantic import BaseModel
from enum import Enum

class ContourInfo(BaseModel):
    t: float  # timestamp in seconds
    frame_idx: int
    is_circle: bool = False
    is_rectangle: bool = False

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

class ObjectType(Enum):
    DISK = 0
    STRIP = 1

class Object(BaseModel):
    t: float  # timestamp in seconds
    frame_idx: int
    obj_type: ObjectType
    center_xyz: tuple[float, float, float] # z most likely 0
    quaternion: tuple[float, float, float, float] = None  # [x, y, z, w]
    obj_label: int | None = None
    contour_info: ContourInfo | None = None
    
    