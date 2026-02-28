import numpy as np

from legobuilder.schemas import ObjectType


class BlockStructure:
    """
    Models a 3D structure of magnetic cubic blocks.
    Blocks can attach to any adjacent neighbor (6-connected), not just stack vertically.
    Grid stores ObjectType.value ints (0 = empty).
    """

    BLOCK_SIZE_INCHES = 1.34
    BLOCK_SIZE_M = 1.34 * 0.0254  # 0.034036

    def __init__(
        self,
        max_length: int = 8,
        max_width: int = 8,
        max_height: int = 8,
        origin: np.ndarray = np.zeros(3),
        roll: float = 0.0,
    ):
        self.block_grid = np.zeros((max_length, max_width, max_height), dtype=int)
        self.origin = np.array(origin, dtype=float)
        self.roll = roll  # radians

    def get_height(self, row: int, col: int) -> int:
        """Return the highest occupied layer + 1 at (row, col). 0 if empty."""
        column = self.block_grid[row, col, :]
        nonzero = np.nonzero(column)[0]
        if len(nonzero) == 0:
            return 0
        return int(nonzero[-1]) + 1

    def has_neighbor(self, row: int, col: int, layer: int) -> bool:
        """Check if cell has an adjacent occupied neighbor or is on the ground."""
        if layer == 0:
            return True
        grid = self.block_grid
        for dr, dc, dl in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
            nr, nc, nl = row + dr, col + dc, layer + dl
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1] and 0 <= nl < grid.shape[2]:
                if grid[nr, nc, nl] != 0:
                    return True
        return False

    def place_block(self, row: int, col: int, layer: int, block_type: ObjectType) -> None:
        """Place a block at (row, col, layer). Validates bounds, emptiness, type, and adjacency."""
        grid = self.block_grid
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and 0 <= layer < grid.shape[2]):
            raise ValueError(f"Position ({row}, {col}, {layer}) out of bounds {grid.shape}")
        if grid[row, col, layer] != 0:
            raise ValueError(f"Cell ({row}, {col}, {layer}) is already occupied")
        if not block_type.is_block():
            raise ValueError(f"{block_type} is not a block type")
        if not self.has_neighbor(row, col, layer):
            raise ValueError(f"No adjacent neighbor at ({row}, {col}, {layer})")
        grid[row, col, layer] = block_type.value

    def place_top_block(self, row: int, col: int, block_type: ObjectType) -> int:
        """Place a block on top of the column at (row, col). Returns the layer index."""
        layer = self.get_height(row, col)
        if layer >= self.block_grid.shape[2]:
            raise ValueError(f"Column ({row}, {col}) is full")
        self.place_block(row, col, layer, block_type)
        return layer

    def get_block(self, row: int, col: int, layer: int):
        """Return ObjectType at (row, col, layer), or None if empty."""
        val = self.block_grid[row, col, layer]
        if val == 0:
            return None
        return ObjectType(val)

    def remove_block(self, row: int, col: int, layer: int) -> ObjectType:
        """Remove and return the block at (row, col, layer)."""
        val = self.block_grid[row, col, layer]
        if val == 0:
            raise ValueError(f"Cell ({row}, {col}, {layer}) is empty")
        self.block_grid[row, col, layer] = 0
        return ObjectType(val)

    def get_world_position(self, row: int, col: int, layer: int) -> np.ndarray:
        """Convert grid (row, col, layer) to world XYZ position (center of cell)."""
        s = self.BLOCK_SIZE_M
        return np.array([
            self.origin[0] + col * s + s / 2,
            self.origin[1] + row * s + s / 2,
            self.origin[2] + layer * s + s / 2,
        ])

    BLOCK_COLORS = {
        1: (1.0, 1.0, 0.0),   # YELLOW_BLOCK
        2: (0.2, 0.4, 1.0),   # BLUE_BLOCK
        3: (0.2, 0.8, 0.2),   # GREEN_BLOCK
        4: (1.0, 0.2, 0.2),   # RED_BLOCK
    }

    def visualize(self):
        """Open an interactive 3D popup showing the block grid with colored voxels."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')

        grid = self.block_grid
        filled = grid != 0

        # Build RGBA color array matching grid shape
        colors = np.zeros(grid.shape + (4,))
        for val, rgb in self.BLOCK_COLORS.items():
            mask = grid == val
            colors[mask] = (*rgb, 0.9)

        ax.voxels(filled, facecolors=colors, edgecolors='gray', linewidth=0.5)

        # Axis labels and ticks
        ax.set_xlabel('Col')
        ax.set_ylabel('Row')
        ax.set_zlabel('Layer')
        ax.set_xlim(0, grid.shape[1])
        ax.set_ylim(0, grid.shape[0])
        ax.set_zlim(0, grid.shape[2])
        ax.set_xticks(range(grid.shape[1] + 1))
        ax.set_yticks(range(grid.shape[0] + 1))
        ax.set_zticks(range(grid.shape[2] + 1))
        ax.set_aspect('equal')
        ax.set_title(repr(self))

        plt.tight_layout()
        plt.show(block=True)

    def __repr__(self) -> str:
        l, w, h = self.block_grid.shape
        n = int(np.count_nonzero(self.block_grid))
        return f"BlockStructure({l}x{w}x{h}, {n} blocks)"
