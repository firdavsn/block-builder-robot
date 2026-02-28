"""
Assembly plan verifier — validates that an assembly JSON is physically buildable
before the robot attempts it.

Usage:
    python -m legobuilder.brain.verify_assembly_plan path/to/assembly.json
    python verify_assembly_plan.py path/to/assembly.json
"""

import json
import sys
import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

# Handle both direct execution and module import
try:
    from legobuilder.schemas import Color
except ImportError:
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from schemas import Color


VALID_COLORS = {'orange', 'yellow', 'blue', 'green', 'red'}

NEIGHBORS_6 = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


@dataclass
class VerificationReport:
    """Result of assembly plan verification."""
    passed: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = []
        if self.passed:
            lines.append("PASSED: Assembly plan is valid.")
        else:
            lines.append("FAILED: Assembly plan has errors.")
        if self.errors:
            lines.append(f"\n  Errors ({len(self.errors)}):")
            for e in self.errors:
                lines.append(f"    - {e}")
        if self.warnings:
            lines.append(f"\n  Warnings ({len(self.warnings)}):")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return '\n'.join(lines)


class AssemblyPlanVerifier:
    """
    Validates that an assembly JSON describes a physically buildable structure.

    Checks performed:
        1. Grid bounds — all positions within declared gridSize, z >= 1
        2. Duplicate positions — no two blocks at same (x, y, z)
        3. Duplicate IDs — all block IDs unique
        4. Valid colors — all colors map to known Color enum values
        5. Build order support — each block when placed has a 6-connected neighbor
           among previously placed blocks, or is at z=1 (ground-supported)
        6. Cantilever limits — no block exceeds max_cantilever horizontal hops
           from a vertically-supported column
        7. Ground connectivity — all placed blocks form a single connected
           component touching ground (warns on disconnected islands)
        8. Reachability — optional check via user-provided callable
    """

    def __init__(
        self,
        json_path: str,
        max_cantilever: int = 2,
        is_point_reachable: Callable[[tuple[int, int, int]], bool] | None = None,
    ):
        self.json_path = json_path
        self.max_cantilever = max_cantilever
        self.is_point_reachable = is_point_reachable

        with open(json_path, 'r') as f:
            data = json.load(f)

        metadata = data.get("metadata", {})
        self.grid_size = metadata.get("gridSize", {})
        self.blocks = data.get("blocks", [])

    def verify(self) -> VerificationReport:
        """Run all checks and return a VerificationReport."""
        report = VerificationReport()

        checkers = [
            self._check_grid_bounds,
            self._check_duplicate_positions,
            self._check_duplicate_ids,
            self._check_valid_colors,
            self._check_build_order_support,
            self._check_cantilever_limits,
            self._check_ground_connectivity,
            self._check_reachability,
        ]

        for checker in checkers:
            errors, warnings = checker()
            report.errors.extend(errors)
            report.warnings.extend(warnings)

        report.passed = len(report.errors) == 0
        return report

    def _get_pos(self, block: dict) -> tuple[int, int, int]:
        """Extract (x, y, z) position tuple from a block dict."""
        pos = block["position"]
        return (pos["x"], pos["y"], pos["z"])

    def _check_grid_bounds(self) -> tuple[list[str], list[str]]:
        """Check that all block positions are within the declared grid and z >= 1."""
        errors = []
        length = self.grid_size.get("length", 0)
        width = self.grid_size.get("width", 0)
        height = self.grid_size.get("height", 0)

        for block in self.blocks:
            bid = block.get("id", "?")
            pos = block.get("position", {})
            x, y, z = pos.get("x"), pos.get("y"), pos.get("z")

            if x is None or y is None or z is None:
                errors.append(f"Block {bid}: missing position coordinates")
                continue

            if z < 1:
                errors.append(f"Block {bid} at ({x},{y},{z}): z must be >= 1 (z=1 is ground level)")
            if not (0 <= x < length):
                errors.append(f"Block {bid} at ({x},{y},{z}): x={x} out of grid bounds [0, {length})")
            if not (0 <= y < width):
                errors.append(f"Block {bid} at ({x},{y},{z}): y={y} out of grid bounds [0, {width})")
            if not (1 <= z < height):
                errors.append(f"Block {bid} at ({x},{y},{z}): z={z} out of grid bounds [1, {height})")

        return errors, []

    def _check_duplicate_positions(self) -> tuple[list[str], list[str]]:
        """Check that no two blocks share the same (x, y, z) position."""
        errors = []
        seen = {}
        for block in self.blocks:
            bid = block.get("id", "?")
            pos = self._get_pos(block)
            if pos in seen:
                errors.append(
                    f"Block {bid} at {pos}: duplicate position (already used by block {seen[pos]})"
                )
            else:
                seen[pos] = bid
        return errors, []

    def _check_duplicate_ids(self) -> tuple[list[str], list[str]]:
        """Check that all block IDs are unique."""
        errors = []
        seen = set()
        for block in self.blocks:
            bid = block.get("id", "?")
            if bid in seen:
                errors.append(f"Block ID {bid}: duplicate ID")
            seen.add(bid)
        return errors, []

    def _check_valid_colors(self) -> tuple[list[str], list[str]]:
        """Check that all block colors are recognized."""
        errors = []
        for block in self.blocks:
            bid = block.get("id", "?")
            color = block.get("color", "")
            try:
                Color.from_str(color)
            except ValueError:
                errors.append(
                    f"Block {bid}: unknown color '{color}' (valid: {', '.join(sorted(VALID_COLORS))})"
                )
        return errors, []

    def _check_build_order_support(self) -> tuple[list[str], list[str]]:
        """
        Step-by-step check: each block when placed must have a 6-connected neighbor
        among previously placed blocks, or be at z=1 (directly on the ground).
        """
        errors = []
        placed = set()

        for block in self.blocks:
            bid = block.get("id", "?")
            x, y, z = self._get_pos(block)

            if z == 1:
                # Ground-supported
                placed.add((x, y, z))
                continue

            # Check for any 6-connected neighbor among already-placed blocks
            has_support = False
            for dx, dy, dz in NEIGHBORS_6:
                nx, ny, nz = x + dx, y + dy, z + dz
                if nz == 0:
                    # Ground plane — only valid support if block is at z=1 (handled above)
                    continue
                if (nx, ny, nz) in placed:
                    has_support = True
                    break

            if not has_support:
                errors.append(
                    f"Block {bid} at ({x},{y},{z}): no adjacent support when placed "
                    f"(build step {len(placed) + 1})"
                )

            placed.add((x, y, z))

        return errors, []

    def _check_cantilever_limits(self) -> tuple[list[str], list[str]]:
        """
        Step-by-step check: at each build step, no block exceeds max_cantilever
        horizontal hops from a vertically-supported column.

        Algorithm at each step:
        1. Mark vertically-supported blocks: z=1 blocks are supported; z>1 blocks
           are supported if the block directly below is vertically supported (bottom-up).
        2. Dijkstra from all vertically-supported blocks: vertical moves cost 0,
           horizontal moves cost 1.
        3. Any block with distance > max_cantilever is an error.
        """
        errors = []
        placed = set()

        for block in self.blocks:
            bid = block.get("id", "?")
            pos = self._get_pos(block)
            placed.add(pos)

            # 1. Find vertically-supported blocks (bottom-up)
            vert_supported = set()
            # Sort placed blocks by z to do bottom-up pass
            by_z = sorted(placed, key=lambda p: p[2])
            for (bx, by, bz) in by_z:
                if bz == 1:
                    vert_supported.add((bx, by, bz))
                elif (bx, by, bz - 1) in vert_supported:
                    vert_supported.add((bx, by, bz))

            # 2. Dijkstra from all vertically-supported blocks
            dist = {}
            heap = []
            for vp in vert_supported:
                dist[vp] = 0
                heapq.heappush(heap, (0, vp))

            while heap:
                d, cur = heapq.heappop(heap)
                if d > dist.get(cur, float('inf')):
                    continue
                for dx, dy, dz in NEIGHBORS_6:
                    nb = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                    if nb not in placed:
                        continue
                    # Vertical moves cost 0, horizontal moves cost 1
                    cost = 0 if (dx == 0 and dy == 0) else 1
                    nd = d + cost
                    if nd < dist.get(nb, float('inf')):
                        dist[nb] = nd
                        heapq.heappush(heap, (nd, nb))

            # 3. Check all placed blocks
            for p in placed:
                cantilever_dist = dist.get(p, float('inf'))
                if cantilever_dist > self.max_cantilever:
                    errors.append(
                        f"Block at {p}: cantilever distance {cantilever_dist} exceeds "
                        f"limit {self.max_cantilever} (after placing block {bid})"
                    )

        return errors, []

    def _check_ground_connectivity(self) -> tuple[list[str], list[str]]:
        """
        Step-by-step check: at each build step, all placed blocks should form a
        single connected component touching ground. Disconnected islands are warned
        (both may be stable but it's likely a design bug).
        """
        warnings = []
        placed = set()

        for block in self.blocks:
            bid = block.get("id", "?")
            pos = self._get_pos(block)
            placed.add(pos)

            # Find a z=1 block to start BFS
            start = None
            for p in placed:
                if p[2] == 1:
                    start = p
                    break

            if start is None:
                # No ground block yet — all blocks are floating (caught by other checks)
                continue

            # BFS from start through 6-connected placed neighbors
            visited = set()
            queue = deque([start])
            visited.add(start)
            while queue:
                cur = queue.popleft()
                for dx, dy, dz in NEIGHBORS_6:
                    nb = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                    if nb in placed and nb not in visited:
                        visited.add(nb)
                        queue.append(nb)

            unreached = placed - visited
            if unreached:
                warnings.append(
                    f"After placing block {bid}: {len(unreached)} block(s) not connected "
                    f"to ground component: {sorted(unreached)}"
                )

        return [], warnings

    def _check_reachability(self) -> tuple[list[str], list[str]]:
        """Optional check: verify each block position is reachable by the robot arm."""
        if self.is_point_reachable is None:
            return [], []

        errors = []
        for block in self.blocks:
            bid = block.get("id", "?")
            pos = self._get_pos(block)
            if not self.is_point_reachable(pos):
                errors.append(f"Block {bid} at {pos}: position not reachable by robot arm")

        return errors, []


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <assembly.json> [max_cantilever]")
        sys.exit(1)

    json_path = sys.argv[1]
    max_cantilever = int(sys.argv[2]) if len(sys.argv) > 2 else 2

    verifier = AssemblyPlanVerifier(json_path, max_cantilever=max_cantilever)
    report = verifier.verify()
    print(report)
    sys.exit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
