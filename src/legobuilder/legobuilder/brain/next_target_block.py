"""Smart block placement ordering: center-outward, bottom-up."""

from __future__ import annotations

import numpy as np

from legobuilder.schemas import ObjectType


def next_target_block(
    block_grid: np.ndarray,
    placed_grid: np.ndarray,
    unassigned_types: list[ObjectType] | None = None,
    available_blocks: list[ObjectType] | None = None,
) -> tuple[tuple[int, int, int] | None, ObjectType | None]:
    """Return (grid_index, block_type) for the next block to place.

    Parameters
    ----------
    block_grid : np.ndarray
        Target grid of shape (rows, cols, layers) with ObjectType.value ints.
    placed_grid : np.ndarray
        Current placement grid, same shape as *block_grid*.
    unassigned_types : list[ObjectType] or None
        Block types of unassigned (misplaced) blocks on/near the structure.
        Prioritized over *available_blocks* — if any type matches a target
        layer cell, that cell is returned first.
    available_blocks : list[ObjectType] or None
        Block types available in the pile. ``None`` means all types available.

    Returns
    -------
    tuple[tuple[int, int, int] | None, ObjectType | None]
        ``((row, col, layer), ObjectType)`` or ``(None, None)`` when done or
        no placeable cell matches available blocks.
    """
    delta = block_grid - placed_grid  # non-zero where still need filling

    unfilled = np.argwhere(delta != 0)
    if unfilled.size == 0:
        return None, None

    # Filter to placeable cells: a cell is placeable if all required
    # support blocks below it (non-zero in block_grid) are already placed.
    # Cells above empty layers (e.g. structures starting at layer 1) are
    # considered self-supporting (they sit on the build plate).
    def _is_placeable(r, c, layer):
        if layer == 0:
            return True
        for l in range(layer):
            if block_grid[r, c, l] != 0 and placed_grid[r, c, l] == 0:
                return False
        return True

    placeable_mask = np.array([
        _is_placeable(cell[0], cell[1], cell[2])
        for cell in unfilled
    ])
    placeable = unfilled[placeable_mask]
    if placeable.size == 0:
        return None, None

    # Lowest placeable layer.
    target_layer = int(placeable[:, 2].min())

    # Center of the target layer (not global center).
    layer_occupied = np.argwhere(block_grid[:, :, target_layer] != 0)
    if layer_occupied.size > 0:
        center_row = layer_occupied[:, 0].mean()
        center_col = layer_occupied[:, 1].mean()
    else:
        occupied = np.argwhere(block_grid != 0)
        center_row = occupied[:, 0].mean()
        center_col = occupied[:, 1].mean()

    # Placeable cells on the target layer, sorted by distance from center.
    layer_mask = placeable[:, 2] == target_layer
    layer_cells = placeable[layer_mask]

    dists = np.sqrt(
        (layer_cells[:, 0] - center_row) ** 2
        + (layer_cells[:, 1] - center_col) ** 2
    )

    # Support-aware tiebreaking: cells supporting more upper-layer blocks
    # are placed first among equidistant candidates.
    num_layers = block_grid.shape[2]
    support_scores = np.array([
        sum(
            block_grid[cell[0], cell[1], l] != 0
            for l in range(target_layer + 1, num_layers)
        )
        for cell in layer_cells
    ])
    order = np.lexsort((-support_scores, dists))
    layer_cells = layer_cells[order]

    def _make_result(cell):
        idx = (int(cell[0]), int(cell[1]), int(cell[2]))
        return idx, ObjectType(block_grid[idx])

    # Priority 1: unassigned blocks (misplaced blocks on/near structure).
    if unassigned_types is not None:
        unassigned_values = {b.value for b in unassigned_types}
        for cell in layer_cells:
            if block_grid[cell[0], cell[1], cell[2]] in unassigned_values:
                return _make_result(cell)

    # Priority 2: available blocks filter.
    if available_blocks is not None:
        available_values = {b.value for b in available_blocks}
        for cell in layer_cells:
            if block_grid[cell[0], cell[1], cell[2]] in available_values:
                return _make_result(cell)
        return None, None

    # No filters — return closest to center.
    return _make_result(layer_cells[0])
