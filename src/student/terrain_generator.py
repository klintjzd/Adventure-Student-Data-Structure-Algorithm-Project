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

GRAPHS and TREES: this file also holds the Graph class (used by
level_generator.py too). Every finished map is checked with it: all floor must
be connected (BFS), and path and tree maps must really be a TREE (connected and
no cycles, checked by a recursive DFS).

HOW A MAP IS STORED
-------------------
    A map is a tuple of strings, one string per row. "." is floor, "#" is wall.
    A tile is written as (row, column), counted from 0, top-left first.

        row 0:  "#.#"        tile (0,1) is floor
        row 1:  "..."        tiles (1,0), (1,1), (1,2) are floor
        row 2:  "#.#"        tile (2,1) is floor

    While building, a map is just a SET of floor tiles, for example
    {(0,1), (1,0), (1,1), (1,2), (2,1)}. _to_terrain() turns that set into
    the strings above.

HOW generate_terrain() WORKS
----------------------------
    1. Check the inputs.
    2. Make our OWN random number generator from the seed (same seed ->
       same random numbers -> same map, every time).
    3. Pick the builder for the requested shape (straight, bent, tree, general)
       and let it build a set of floor tiles.
    4. Turn the set into a Terrain.
    5. Check it as a GRAPH: connected (BFS) and, for paths/trees, no loops (DFS).
"""
# Makes type hints like "-> Terrain" be read as plain text (no effect on how the
# code runs). It must be the first import in the file.
from __future__ import annotations

import random                       # random.Random: our own random number generator
from collections import deque       # FIFO queue for BFS

from src.api import (
    GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology,
)

# north, south, west, east (row change, column change) -- same order as controller.py
_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
# The name we put in error messages, so the workbench knows who failed.
_COMPONENT = "TerrainGenerator"
# Straight paths, bent paths and branching trees have no loops: they are TREES.
_TREE_TOPOLOGIES = (
    TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH, TerrainTopology.BRANCHING_TREE,
)


# ======================================================= DSA: GRAPH class
class Graph:
    """The floor of a map as a GRAPH (DSA Module 7).

        vertex = one floor tile (row, column)
        edge   = two floor tiles that touch (north, south, west or east)

    We store it as an ADJACENCY LIST, a dictionary {tile: neighbor tiles}.
    Example map and part of its adjacency list:

        ##.##          (1,2): (0,2), (2,2), (1,1), (1,3)
        .....          (1,0): (1,1)                 <- a dead end (leaf)
        ##.##          (0,2): (1,2)                 <- a dead end (leaf)

    A TREE is a graph that is connected and has no cycles (no loops).

    ENCAPSULATION: the adjacency list is private (self.__adjacency). Other code,
    even child classes such as LevelGraph, must use the methods below to read it.
    """

    def __init__(self, terrain_rows):
        # terrain_rows is the tuple of strings, e.g. ("##.##", ".....", "##.##")
        adjacency = {}
        # 1) every floor tile becomes a vertex (row by row, so they stay sorted)
        #    enumerate() gives us the index AND the item: (0, "##.##"), (1, "....."), ...
        for row, line in enumerate(terrain_rows):
            for column, symbol in enumerate(line):          # each character of the row
                if symbol == ".":                           # "." = floor
                    adjacency[(row, column)] = []           # a vertex with no edges yet
        # 2) add an edge to every floor tile next to it
        #    .items() gives each (key, value) pair: the tile and its (empty) list.
        for (row, column), neighbors in adjacency.items():
            for d_row, d_col in _DELTAS:                    # look north, south, west, east
                next_tile = (row + d_row, column + d_col)
                if next_tile in adjacency:                  # is that tile floor too?
                    neighbors.append(next_tile)             # then they are connected
        # Change every list into a tuple. Tuples cannot be changed, so nobody can
        # add or remove edges after the graph is built.
        # (dictionary comprehension: {key: value for ... in ...})
        self.__adjacency = {tile: tuple(near) for tile, near in adjacency.items()}

    # ------------------------------------------------------- basic questions
    def vertices(self):
        # list(dictionary) gives a list of its KEYS, here: every floor tile.
        return list(self.__adjacency)

    def neighbors(self, tile):
        # The tiles connected to `tile` (looked up in O(1) time).
        return self.__adjacency[tile]

    def degree(self, tile):
        """How many edges touch this tile."""
        # 1 = dead end, 2 = part of a corridor, 3 or 4 = a junction.
        return len(self.__adjacency[tile])

    def vertex_count(self):
        return len(self.__adjacency)        # number of floor tiles

    def edge_count(self):
        # Add up every tile's degree...
        total = 0
        for tile in self.__adjacency:
            total += self.degree(tile)
        return total // 2       # each edge is stored twice: A->B and B->A

    def leaves(self):
        """Dead ends: tiles with exactly one neighbor."""
        # list comprehension: keep the tiles whose degree is 1
        return [tile for tile in self.__adjacency if self.degree(tile) == 1]

    def junctions(self):
        """Branching tiles: tiles with three or more neighbors."""
        return [tile for tile in self.__adjacency if self.degree(tile) >= 3]

    # ------------------------------------------------------------------- BFS
    def bfs(self, start):
        """BREADTH-FIRST SEARCH with a queue (first in, first out).

        Returns {tile: distance} for every tile we can reach from `start`.
        Nearer tiles leave the queue first, so the first distance we write
        for a tile is the shortest one.

        Example on this map, starting at S:

            S . .       distances:  0 1 2
            . # .                   1 # 3
            . . .                   2 3 4

        The queue always holds tiles of distance d, then tiles of distance
        d + 1 behind them, so the search spreads out like a ripple in water.
        """
        distance = {start: 0}       # also works as the "seen" set
        queue = deque([start])      # the queue starts with only the start tile
        while queue:                # keep going until the queue is empty
            current = queue.popleft()                       # take the OLDEST tile
            for neighbor in self.neighbors(current):        # look at every edge
                if neighbor not in distance:                # never seen before?
                    distance[neighbor] = distance[current] + 1  # one step further
                    queue.append(neighbor)                  # explore it later
        return distance

    def is_connected(self):
        """True if one BFS from any tile reaches every floor tile."""
        tiles = self.vertices()
        if not tiles:
            return True             # an empty map counts as connected
        # If BFS from the first tile reached ALL tiles, there is one single
        # piece of floor. If it reached fewer, some floor is cut off.
        return len(self.bfs(tiles[0])) == len(tiles)

    # ------------------------------------------------------------------- DFS
    def has_cycle(self):
        """DEPTH-FIRST SEARCH with RECURSION.

        We walk as deep as we can. If we meet a tile we have already seen and it
        is not the tile we just came from, we went around a loop (a cycle).

        Example: the 2x2 block below is a loop.

            A B         visit(A) -> visit(C) -> visit(D) -> visit(B)
            C D         (south is tried before east, so A goes to C first)
                        B's neighbors are D and A. D is where we came from
                        (skip it). A is already SEEN -> we walked in a circle,
                        so there is a cycle.

        In a corridor or tree, the only seen neighbor is always the one we came
        from, so has_cycle() returns False.
        """
        seen = set()                # tiles DFS has already visited

        # A nested function: it can use `seen` and `self` from has_cycle.
        def visit(current, came_from):
            seen.add(current)
            for neighbor in self.neighbors(current):
                if neighbor == came_from:
                    continue                    # do not count the way back
                if neighbor in seen:
                    return True                 # found a loop
                if visit(neighbor, current):    # RECURSION: go one level deeper
                    return True                 # a loop was found deeper down
            return False                        # base case: nothing new here

        for tile in self.vertices():            # check every separate part
            if tile not in seen and visit(tile, None):   # None: the start came from nowhere
                return True
        return False

    # ------------------------------------------------------------------ TREE
    def is_tree(self):
        """A TREE is connected (BFS) and has no cycles (DFS)."""
        # "and" stops early: if the graph is not connected, has_cycle() is not run.
        return self.is_connected() and not self.has_cycle()


def _mix(seed: int, salt: int) -> int:
    """Stable integer mixing; avoids str/tuple hashing, which is randomized."""
    # Turns (seed, salt) into one big, well-scrambled number, used to start our
    # random number generator. Nearby seeds (1, 2, 3) then give very different maps.
    #   * multiply by large odd constants -> spreads the bits around
    #   * & (2**64 - 1)                   -> keep only the lowest 64 bits
    #   ^= value >> 31                    -> XOR the high bits into the low bits
    # We do NOT use Python's hash() for this: hash() of a string changes every
    # time Python starts, and the workbench needs the SAME map every time.
    value = (seed * 0x9E3779B97F4A7C15 + salt * 0xBF58476D1CE4E5B9 + 0x94D049BB133111EB) & (2**64 - 1)
    value ^= value >> 31
    return value


class TerrainGenerator:
    """Keep state local; identical inputs must also agree across fresh instances."""

    def __init__(self) -> None:
        # Intentionally stateless: the object stores nothing, so calling
        # generate_terrain twice with the same input always gives the same map.
        pass

    # ------------------------------------------------------------------ API
    # The workbench calls this. Same (specification, seed) -> same Terrain.
    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        # 1) Check the inputs. "type(x) is not ..." is an EXACT type check
        #    (even a child class of TerrainGenerationSpec is refused).
        if type(specification) is not TerrainGenerationSpec:
            raise GenerationFailure(_COMPONENT, "specification must be a TerrainGenerationSpec")
        if type(seed) is not int or seed < 0:
            raise GenerationFailure(_COMPONENT, "seed must be a nonnegative integer")

        # Read the size of the map and how many floor tiles it may have.
        rows, columns = specification.rows, specification.columns
        low, high = specification.min_open_tiles, specification.max_open_tiles
        # 2) Our OWN random generator, started from the seed. We never use the
        #    shared random.randint(...) functions, so nothing outside can change
        #    our random numbers.
        rng = random.Random(_mix(seed, 1))

        # 3) A dictionary that maps each shape to the method that builds it
        #    ("dictionary dispatch": it replaces a long if / elif chain).
        builders = {
            TerrainTopology.STRAIGHT_PATH: self._straight,
            TerrainTopology.BENT_PATH: self._bent,
            TerrainTopology.BRANCHING_TREE: self._tree,
            TerrainTopology.GENERAL: self._general,
        }
        build = builders.get(specification.topology)   # .get() gives None if missing
        if build is None:
            raise GenerationFailure(_COMPONENT, "unsupported topology")
        cells = build(rows, columns, low, high, rng)    # the set of floor tiles
        if cells is None:
            raise GenerationFailure(_COMPONENT, "no terrain satisfies the specification")
        # 4) Turn the set of tiles into the Terrain (tuple of strings).
        terrain = self._to_terrain(rows, columns, cells)

        # 5) Check the finished map as a GRAPH before returning it.
        graph = Graph(terrain.terrain_rows)
        if not graph.is_connected():                    # BFS check
            raise GenerationFailure(_COMPONENT, "the floor is not connected")
        if specification.topology in _TREE_TOPOLOGIES and not graph.is_tree():  # DFS check
            raise GenerationFailure(_COMPONENT, "a path or tree map must not have loops")
        return terrain

    # ---------------------------------------------------------- utilities
    # @staticmethod: a method that needs neither self nor cls. It lives in the
    # class only to keep related code together.
    @staticmethod
    def _to_terrain(rows: int, columns: int, cells: set) -> Terrain:
        # For every row r, build a string: "." where (r, c) is in `cells`,
        # "#" everywhere else. "".join(...) glues the characters together.
        # Example: rows=2, columns=3, cells={(0,1), (1,1)}  ->  ("#.#", "#.#")
        return Terrain(tuple(
            "".join("." if (r, c) in cells else "#" for c in range(columns))
            for r in range(rows)
        ))

    @staticmethod
    def _neighbors(cell, rows, columns):
        # A GENERATOR function: "yield" hands back one tile at a time instead of
        # building a whole list. It gives the up-to-4 tiles next to `cell` that
        # are still INSIDE the map (it does not care about walls).
        r, c = cell
        for dr, dc in _DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < columns:    # inside the map?
                yield (nr, nc)

    # ----------------------------------------------------- STRAIGHT_PATH
    def _straight(self, rows, columns, low, high, rng):
        # A straight path needs at least 2 tiles, and cannot be longer than the
        # longer side of the map.
        low, high = max(low, 2), min(high, max(rows, columns))
        if low > high:
            return None                     # impossible: ask the caller to fail
        n = rng.randint(low, high)          # the path length (low and high included)
        # Which directions fit n tiles? "h" = horizontal (along a row),
        # "v" = vertical (down a column). At least one always fits, because
        # n <= max(rows, columns).
        orientations = []
        if columns >= n:
            orientations.append("h")
        if rows >= n:
            orientations.append("v")
        orientation = orientations[rng.randrange(len(orientations))]   # pick one at random
        if orientation == "h":
            row = rng.randrange(rows)                       # which row
            first = rng.randrange(columns - n + 1)          # leftmost column that still fits
            return {(row, first + i) for i in range(n)}     # n tiles side by side
        column = rng.randrange(columns)                     # which column
        first = rng.randrange(rows - n + 1)                 # top row that still fits
        return {(first + i, column) for i in range(n)}      # n tiles stacked

    # ---------------------------------------------------------- BENT_PATH
    def _bent(self, rows, columns, low, high, rng):
        # A bend needs at least 2 rows and 2 columns, and at least 3 tiles
        # (for example an "L":  ..  plus one tile below).
        if rows < 2 or columns < 2:
            return None
        low, high = max(low, 3), min(high, rows * columns)
        if low > high:
            return None
        # We try three methods, from most random to most reliable.
        # 1) a few bounded random walks (cheap, gives varied shapes)
        for _ in range(12):                             # "_" = we do not need the counter
            n = rng.randint(low, high)
            path = self._induced_path(rows, columns, n, rng)
            if path is not None and self._is_bent(path):
                return set(path)
        # 2) a serpentine, truncated to a legal length (reaches long paths)
        snake = self._snake(rows, columns, rng)
        # every length n in range whose first n snake tiles contain a bend
        usable = [n for n in range(low, min(high, len(snake)) + 1)
                  if self._is_bent(snake[:n])]
        if usable:
            n = usable[rng.randrange(len(usable))]
            return set(snake[:n])                       # snake[:n] = the first n tiles
        # 3) an L shape, always valid for 3 <= n <= rows + columns - 1
        lengths = list(range(low, min(high, rows + columns - 1) + 1))
        rng.shuffle(lengths)                            # try the lengths in random order
        for n in lengths:
            path = self._l_shape(rows, columns, n, rng)
            if path is not None:
                return set(path)
        return None

    @staticmethod
    def _is_bent(path) -> bool:
        # A path has a turn if it uses more than one row AND more than one column.
        # {r for r, _ in path} is a SET comprehension: the different rows used.
        return len({r for r, _ in path}) > 1 and len({c for _, c in path}) > 1

    def _shuffled(self, cell, rows, columns, rng):
        # The tiles next to `cell`, in a random order (so each walk is different).
        options = list(self._neighbors(cell, rows, columns))
        rng.shuffle(options)
        return options

    def _induced_path(self, rows, columns, n, rng):
        """Random path whose tiles touch only their path neighbours.

        DFS with BACKTRACKING (an explicit stack instead of recursion): add a
        tile and go deeper; when a tile has no good next step, remove it again
        (path.pop()) and try the next option. A hard expansion budget stops it
        from running away on lengths that are hard or impossible to reach.

        The three lists move TOGETHER:
            path   the tiles of the path, in order (path[-1] is the head)
            used   the same tiles as a set (fast "is it in the path?" check)
            stack  one iterator per path tile: the neighbors of that tile that
                   we have NOT tried yet

        Rule for a new tile: it may touch ONLY the head. If it also touched an
        older path tile, the path would have a shortcut (a loop), and the floor
        would no longer be a simple path. This kind of path is called "induced".
        """
        for _ in range(6):                              # up to 6 different starting tiles
            start = (rng.randrange(rows), rng.randrange(columns))
            path = [start]
            used = {start}
            # iter(list) makes an ITERATOR: next(it) gives the next item each time.
            stack = [iter(self._shuffled(start, rows, columns, rng))]
            budget = 400 + 20 * n                       # max loop rounds for this start
            while stack and len(path) < n and budget > 0:
                budget -= 1
                # The next untried neighbor of the head (None if all were tried).
                nxt = next(stack[-1], None)
                if nxt is None:
                    stack.pop()                 # BACKTRACK: dead end,
                    used.discard(path.pop())    # undo the last tile
                    continue
                if nxt in used:
                    continue                    # already on the path
                # How many path tiles does this candidate touch?
                touching = sum(1 for nb in self._neighbors(nxt, rows, columns) if nb in used)
                if touching != 1:  # only the current head may touch it
                    continue
                # CHOOSE: add the tile, and remember ITS untried neighbors.
                path.append(nxt)
                used.add(nxt)
                stack.append(iter(self._shuffled(nxt, rows, columns, rng)))
            if len(path) == n:
                return path                     # success: exactly n tiles
        return None                             # every start failed

    @staticmethod
    def _snake(rows, columns, rng):
        """Boustrophedon path: full rows 0,2,4,... joined by single connectors.

        Rows two apart are separated by a row holding only the connector, so
        the floor graph is exactly this path (every tile has degree <= 2).
        Random transpose / mirroring gives four-fold variety.

        Example on a 5 x 5 map (numbers = order along the path):

            row 0:   1  2  3  4  5      left to right
            row 1:   #  #  #  #  6      one connector tile
            row 2:  11 10  9  8  7      right to left
            row 3:  12  #  #  #  #      one connector tile
            row 4:  13 14 15 16 17      left to right

        ("Boustrophedon" means "turning like an ox plowing a field".)
        """
        transpose = rng.random() < 0.5             # 50%: swap rows and columns
        flip_rows, flip_columns = rng.random() < 0.5, rng.random() < 0.5   # 50% mirror each way
        height, width = (columns, rows) if transpose else (rows, columns)
        path = []
        # enumerate(range(0, height, 2)) gives (0, 0), (1, 2), (2, 4), ...
        # band = which full row we are on, row = its row number
        for band, row in enumerate(range(0, height, 2)):
            # even bands go left -> right, odd bands go right -> left
            order = range(width) if band % 2 == 0 else range(width - 1, -1, -1)
            path.extend((row, column) for column in order)
            if row + 2 < height:                    # another full row comes later:
                # add one connector tile at the end where we stopped
                path.append((row + 1, width - 1 if band % 2 == 0 else 0))
        # Apply the random mirroring / transposing to every tile.
        mapped = []
        for r, c in path:
            if flip_rows:
                r = height - 1 - r                  # mirror top <-> bottom
            if flip_columns:
                c = width - 1 - c                   # mirror left <-> right
            mapped.append((c, r) if transpose else (r, c))
        return mapped

    @staticmethod
    def _l_shape(rows, columns, n, rng):
        # Horizontal leg of a tiles, then vertical leg of b tiles: a + b - 1 == n.
        # (-1 because the corner tile belongs to both legs.)
        #
        #     . . . .      a = 4 (top row)
        #           .      b = 3 (right column, including the corner)
        #           .      total n = 4 + 3 - 1 = 6
        #
        # Every (a, b) pair that fits inside the map, each leg at least 2 long:
        legs = [(a, n + 1 - a) for a in range(2, columns + 1) if 2 <= n + 1 - a <= rows]
        if not legs:
            return None
        a, b = legs[rng.randrange(len(legs))]
        top = rng.randrange(rows - b + 1)           # a random spot where it fits
        left = rng.randrange(columns - a + 1)
        path = [(top, left + i) for i in range(a)]              # the horizontal leg
        path += [(top + j, left + a - 1) for j in range(1, b)]  # the vertical leg (below the corner)
        return path

    # ------------------------------------------------------ BRANCHING_TREE
    def _tree(self, rows, columns, low, high, rng):
        # A junction needs a tile with 3 floor neighbors: that needs a 2x3 or
        # 3x2 map at least, and at least 4 tiles (the junction + 3 neighbors).
        can_branch = (rows >= 2 and columns >= 3) or (rows >= 3 and columns >= 2)
        if not can_branch:
            return None
        low, high = max(low, 4), min(high, rows * columns)
        if low > high:
            return None
        # 1) up to 120 random trees; keep the first one that has a junction
        for _ in range(120):
            n = rng.randint(low, high)
            cells = self._grow_tree(rows, columns, n, low, rng)
            if cells is not None and self._has_junction(cells, rows, columns):
                return cells
        # 2) fallback: a "comb" shape, which always has junctions
        lengths = list(range(low, high + 1))
        rng.shuffle(lengths)
        for n in lengths:
            cells = self._comb(rows, columns, n)
            if cells is not None:
                return cells
        return None

    def _grow_tree(self, rows, columns, n, low, rng):
        """Grow a TREE: add tiles touching exactly one existing tile, so no cycle can form.

        Stops at n tiles; if the tree gets stuck first, it is still accepted
        when it already holds at least ``low`` tiles (so it fits the range).

        Why this always gives a tree: a new tile that touches exactly ONE tile
        of the tree adds one vertex and one edge. A tree with V vertices has
        V - 1 edges; adding 1 of each keeps it that way, so it stays connected
        with no loops. (If the new tile touched TWO tree tiles, it would close
        a loop.)
        """
        start = (rng.randrange(rows), rng.randrange(columns))
        cells = {start}                                 # the tree so far
        while len(cells) < n:
            # All the tiles we may add: next to the tree, not in it yet, and
            # touching exactly one tree tile. sorted() gives a fixed order, so
            # the same seed always picks the same tile.
            options = sorted({
                nb for cell in cells for nb in self._neighbors(cell, rows, columns)
                if nb not in cells
                and sum(1 for x in self._neighbors(nb, rows, columns) if x in cells) == 1
            })
            if not options:                             # stuck: nothing can be added
                return cells if len(cells) >= low else None
            cells.add(options[rng.randrange(len(options))])   # add one at random
        return cells

    def _has_junction(self, cells, rows, columns) -> bool:
        # any(...) is True if at least one tile has 3 or more floor neighbors.
        return any(sum(1 for nb in self._neighbors(cell, rows, columns) if nb in cells) >= 3
                   for cell in cells)

    @staticmethod
    def _comb(rows, columns, n):
        """Spine on row 0 with teeth hanging from every second inner column.

        Example (7 columns): the spine is row 0, the teeth hang at columns 1, 3, 5.

            . . . . . . .      <- spine (row 0)
            # . # . # . #      <- teeth, depth 1
            # . # . # # #      <- teeth, depth 2 (filled left to right)

        Teeth are two columns apart, so they never touch each other: no loops.
        Where a tooth meets the spine, that spine tile has 3 neighbors: a junction.
        """
        if rows < 2 or columns < 3:
            return None
        teeth = list(range(1, columns - 1, 2))      # columns 1, 3, 5, ... (not the edges)
        if n <= columns:
            length = n - 1  # spine of n-1 tiles plus one tooth tile
            if length < 3:
                return None                         # too short to have a junction
            cells = {(0, c) for c in range(length)}
            cells.add((1, 1))                       # one tooth under column 1
            return cells
        remaining = n - columns                     # tiles left after the full spine
        if remaining > len(teeth) * (rows - 1):
            return None                             # not enough room for that many
        cells = {(0, c) for c in range(columns)}    # the full spine
        for depth in range(1, rows):                # fill teeth one row deeper at a time
            for column in teeth:
                if remaining == 0:
                    break                           # all n tiles are placed
                cells.add((depth, column))
                remaining -= 1
        return cells if remaining == 0 else None

    # ------------------------------------------------------------ GENERAL
    def _general(self, rows, columns, low, high, rng):
        high = min(high, rows * columns)            # cannot have more tiles than the map
        if high < low:
            return None
        if high == 0:
            return set()                            # a map with no floor at all
        n = rng.randint(max(low, 1), high)          # how many floor tiles to make
        # winding in [0,1): 0 grows compact blobs (many loops), near 1 grows
        # long corridors. Connected by construction (always grows off a tile).
        winding = rng.random()
        start = (rng.randrange(rows), rng.randrange(columns))
        cells = {start}                             # the floor so far
        head = start                                # the tile added last
        # The FRONTIER: every tile next to the floor that is not floor yet.
        frontier = set(self._neighbors(start, rows, columns))
        while len(cells) < n:
            options = sorted(frontier)              # fixed order (same seed -> same map)
            # Sometimes (probability = winding) prefer tiles next to the head,
            # which makes the floor grow in a long line like a corridor.
            if rng.random() < winding:
                near = set(self._neighbors(head, rows, columns))
                preferred = [o for o in options if o in near]
                if preferred:
                    options = preferred
            pick = options[rng.randrange(len(options))]
            frontier.discard(pick)                  # it is floor now, not frontier
            cells.add(pick)
            head = pick
            # Its outside neighbors join the frontier.
            frontier.update(nb for nb in self._neighbors(pick, rows, columns) if nb not in cells)
        return cells
