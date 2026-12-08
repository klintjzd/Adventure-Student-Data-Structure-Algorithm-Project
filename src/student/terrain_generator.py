"""Deterministic terrain generation for every public terrain topology.

The generator is a pure function of (specification, seed): no state is kept
between calls, no global random state is touched and nothing depends on hash
ordering, so fresh instances agree with each other.

Supported topologies
    STRAIGHT_PATH   one row or column of consecutive floor tiles
    BENT_PATH       a simple path with at least one turn (no tile touches a
                    non-neighbouring path tile, so every tile has degree <= 2)
    BRANCHING_TREE  a connected acyclic floor graph with a junction (degree >= 3)
    GENERAL         a connected floor region (blob or winding, may contain loops)
"""
from __future__ import annotations

import random

from src.api import (
    GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology,
)

_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_COMPONENT = "TerrainGenerator"


def _mix(seed: int, salt: int) -> int:
    """Stable integer mixing; avoids str/tuple hashing, which is randomized."""
    value = (seed * 0x9E3779B97F4A7C15 + salt * 0xBF58476D1CE4E5B9 + 0x94D049BB133111EB) & (2**64 - 1)
    value ^= value >> 31
    return value


class TerrainGenerator:
    """Keep state local; identical inputs must also agree across fresh instances."""

    def __init__(self) -> None:
        # Intentionally stateless.
        pass

    # ------------------------------------------------------------------ API
    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        if type(specification) is not TerrainGenerationSpec:
            raise GenerationFailure(_COMPONENT, "specification must be a TerrainGenerationSpec")
        if type(seed) is not int or seed < 0:
            raise GenerationFailure(_COMPONENT, "seed must be a nonnegative integer")

        rows, columns = specification.rows, specification.columns
        low, high = specification.min_open_tiles, specification.max_open_tiles
        rng = random.Random(_mix(seed, 1))

        builders = {
            TerrainTopology.STRAIGHT_PATH: self._straight,
            TerrainTopology.BENT_PATH: self._bent,
            TerrainTopology.BRANCHING_TREE: self._tree,
            TerrainTopology.GENERAL: self._general,
        }
        build = builders.get(specification.topology)
        if build is None:
            raise GenerationFailure(_COMPONENT, "unsupported topology")
        cells = build(rows, columns, low, high, rng)
        if cells is None:
            raise GenerationFailure(_COMPONENT, "no terrain satisfies the specification")
        return self._to_terrain(rows, columns, cells)

    # ---------------------------------------------------------- utilities
    @staticmethod
    def _to_terrain(rows: int, columns: int, cells: set) -> Terrain:
        return Terrain(tuple(
            "".join("." if (r, c) in cells else "#" for c in range(columns))
            for r in range(rows)
        ))

    @staticmethod
    def _neighbors(cell, rows, columns):
        r, c = cell
        for dr, dc in _DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < columns:
                yield (nr, nc)

    # ----------------------------------------------------- STRAIGHT_PATH
    def _straight(self, rows, columns, low, high, rng):
        low, high = max(low, 2), min(high, max(rows, columns))
        if low > high:
            return None
        n = rng.randint(low, high)
        orientations = []
        if columns >= n:
            orientations.append("h")
        if rows >= n:
            orientations.append("v")
        orientation = orientations[rng.randrange(len(orientations))]
        if orientation == "h":
            row = rng.randrange(rows)
            first = rng.randrange(columns - n + 1)
            return {(row, first + i) for i in range(n)}
        column = rng.randrange(columns)
        first = rng.randrange(rows - n + 1)
        return {(first + i, column) for i in range(n)}

    # ---------------------------------------------------------- BENT_PATH
    def _bent(self, rows, columns, low, high, rng):
        if rows < 2 or columns < 2:
            return None
        low, high = max(low, 3), min(high, rows * columns)
        if low > high:
            return None
        # 1) a few bounded random walks (cheap, gives varied shapes)
        for _ in range(12):
            n = rng.randint(low, high)
            path = self._induced_path(rows, columns, n, rng)
            if path is not None and self._is_bent(path):
                return set(path)
        # 2) a serpentine, truncated to a legal length (reaches long paths)
        snake = self._snake(rows, columns, rng)
        usable = [n for n in range(low, min(high, len(snake)) + 1)
                  if self._is_bent(snake[:n])]
        if usable:
            n = usable[rng.randrange(len(usable))]
            return set(snake[:n])
        # 3) an L shape, always valid for 3 <= n <= rows + columns - 1
        lengths = list(range(low, min(high, rows + columns - 1) + 1))
        rng.shuffle(lengths)
        for n in lengths:
            path = self._l_shape(rows, columns, n, rng)
            if path is not None:
                return set(path)
        return None

    @staticmethod
    def _is_bent(path) -> bool:
        return len({r for r, _ in path}) > 1 and len({c for _, c in path}) > 1

    def _shuffled(self, cell, rows, columns, rng):
        options = list(self._neighbors(cell, rows, columns))
        rng.shuffle(options)
        return options

    def _induced_path(self, rows, columns, n, rng):
        """Random path whose tiles touch only their path neighbours.

        Depth-first with a hard expansion budget, so it can never run away on
        lengths that are hard or impossible to reach.
        """
        for _ in range(6):
            start = (rng.randrange(rows), rng.randrange(columns))
            path = [start]
            used = {start}
            stack = [iter(self._shuffled(start, rows, columns, rng))]
            budget = 400 + 20 * n
            while stack and len(path) < n and budget > 0:
                budget -= 1
                nxt = next(stack[-1], None)
                if nxt is None:
                    stack.pop()
                    used.discard(path.pop())
                    continue
                if nxt in used:
                    continue
                touching = sum(1 for nb in self._neighbors(nxt, rows, columns) if nb in used)
                if touching != 1:  # only the current head may touch it
                    continue
                path.append(nxt)
                used.add(nxt)
                stack.append(iter(self._shuffled(nxt, rows, columns, rng)))
            if len(path) == n:
                return path
        return None

    @staticmethod
    def _snake(rows, columns, rng):
        """Boustrophedon path: full rows 0,2,4,... joined by single connectors.

        Rows two apart are separated by a row holding only the connector, so
        the floor graph is exactly this path (every tile has degree <= 2).
        Random transpose / mirroring gives four-fold variety.
        """
        transpose = rng.random() < 0.5
        flip_rows, flip_columns = rng.random() < 0.5, rng.random() < 0.5
        height, width = (columns, rows) if transpose else (rows, columns)
        path = []
        for band, row in enumerate(range(0, height, 2)):
            order = range(width) if band % 2 == 0 else range(width - 1, -1, -1)
            path.extend((row, column) for column in order)
            if row + 2 < height:
                path.append((row + 1, width - 1 if band % 2 == 0 else 0))
        mapped = []
        for r, c in path:
            if flip_rows:
                r = height - 1 - r
            if flip_columns:
                c = width - 1 - c
            mapped.append((c, r) if transpose else (r, c))
        return mapped

    @staticmethod
    def _l_shape(rows, columns, n, rng):
        # Horizontal leg of a tiles, then vertical leg of b tiles: a + b - 1 == n.
        legs = [(a, n + 1 - a) for a in range(2, columns + 1) if 2 <= n + 1 - a <= rows]
        if not legs:
            return None
        a, b = legs[rng.randrange(len(legs))]
        top = rng.randrange(rows - b + 1)
        left = rng.randrange(columns - a + 1)
        path = [(top, left + i) for i in range(a)]
        path += [(top + j, left + a - 1) for j in range(1, b)]
        return path

    # ------------------------------------------------------ BRANCHING_TREE
    def _tree(self, rows, columns, low, high, rng):
        can_branch = (rows >= 2 and columns >= 3) or (rows >= 3 and columns >= 2)
        if not can_branch:
            return None
        low, high = max(low, 4), min(high, rows * columns)
        if low > high:
            return None
        for _ in range(120):
            n = rng.randint(low, high)
            cells = self._grow_tree(rows, columns, n, low, rng)
            if cells is not None and self._has_junction(cells, rows, columns):
                return cells
        lengths = list(range(low, high + 1))
        rng.shuffle(lengths)
        for n in lengths:
            cells = self._comb(rows, columns, n)
            if cells is not None:
                return cells
        return None

    def _grow_tree(self, rows, columns, n, low, rng):
        """Add tiles touching exactly one existing tile, so no cycle can form.

        Stops at n tiles; if the tree gets stuck first, it is still accepted
        when it already holds at least ``low`` tiles (so it fits the range).
        """
        start = (rng.randrange(rows), rng.randrange(columns))
        cells = {start}
        while len(cells) < n:
            options = sorted({
                nb for cell in cells for nb in self._neighbors(cell, rows, columns)
                if nb not in cells
                and sum(1 for x in self._neighbors(nb, rows, columns) if x in cells) == 1
            })
            if not options:
                return cells if len(cells) >= low else None
            cells.add(options[rng.randrange(len(options))])
        return cells

    def _has_junction(self, cells, rows, columns) -> bool:
        return any(sum(1 for nb in self._neighbors(cell, rows, columns) if nb in cells) >= 3
                   for cell in cells)

    @staticmethod
    def _comb(rows, columns, n):
        """Spine on row 0 with teeth hanging from every second inner column."""
        if rows < 2 or columns < 3:
            return None
        teeth = list(range(1, columns - 1, 2))
        if n <= columns:
            length = n - 1  # spine of n-1 tiles plus one tooth tile
            if length < 3:
                return None
            cells = {(0, c) for c in range(length)}
            cells.add((1, 1))
            return cells
        remaining = n - columns
        if remaining > len(teeth) * (rows - 1):
            return None
        cells = {(0, c) for c in range(columns)}
        for depth in range(1, rows):
            for column in teeth:
                if remaining == 0:
                    break
                cells.add((depth, column))
                remaining -= 1
        return cells if remaining == 0 else None

    # ------------------------------------------------------------ GENERAL
    def _general(self, rows, columns, low, high, rng):
        high = min(high, rows * columns)
        if high < low:
            return None
        if high == 0:
            return set()
        n = rng.randint(max(low, 1), high)
        # winding in [0,1): 0 grows compact blobs (many loops), near 1 grows
        # long corridors. Connected by construction (always grows off a tile).
        winding = rng.random()
        start = (rng.randrange(rows), rng.randrange(columns))
        cells = {start}
        head = start
        frontier = set(self._neighbors(start, rows, columns))
        while len(cells) < n:
            options = sorted(frontier)
            if rng.random() < winding:
                near = set(self._neighbors(head, rows, columns))
                preferred = [o for o in options if o in near]
                if preferred:
                    options = preferred
            pick = options[rng.randrange(len(options))]
            frontier.discard(pick)
            cells.add(pick)
            head = pick
            frontier.update(nb for nb in self._neighbors(pick, rows, columns) if nb not in cells)
        return cells
