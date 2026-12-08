"""Level assembly on top of an injected terrain generator.

Pipeline for every attempt (at most ``specification.max_attempts`` terrain
requests, using the strictly increasing seeds ``seed, seed + 1, ...``):

1. ask the injected terrain generator for geometry (the terrain_spec is
   forwarded unchanged);
2. reject geometry that cannot meet the graph-shape limits (branch tiles,
   dead ends);
3. choose distinct endpoints whose shortest movement route lies inside the
   requested bounds (leaf endpoints on path/tree topologies, and an endpoint
   pair with an alternate route when that is required);
4. place artifacts and enemies on floor tiles obeying the overlap / endpoint
   rules, never putting an enemy on the start;
5. make sure the world can still be completed inside ``max_turns``
   (moves + one ENGAGE per blocking enemy + EXIT);
6. detach everything through the public adapters and return the initial
   LevelDefinition. No route or score is ever stored.

All randomness comes from ``random.Random`` instances seeded from integers
only, so identical inputs give identical levels in fresh instances.

OOP in this file:
    INHERITANCE   LevelGraph is a child class of Graph (from terrain_generator.py).
    COMPOSITION   LevelGenerator has-a terrain generator (given to its
                  constructor) and asks it for the map.

DSA in this file:
    GRAPH         LevelGraph (the floor as vertices and edges)
    DFS           _find_bridges(): finds the edges that are not on any loop
    BFS           reachable(): how far every tile is from a start tile
    GREEDY        minimum_turns(): Dijkstra's algorithm with a priority queue
                  (Module 8: always expand the cheapest tile first)
    MEMOIZATION   _choose_endpoints() remembers results in a cache dictionary
                  so the same BFS is never run twice (a Dynamic Programming idea)
"""
from __future__ import annotations

import heapq                        # a PRIORITY QUEUE (min-heap): pop gives the smallest item
import random                       # random.Random: our own random number generator
from collections import deque       # FIFO queue for BFS

from src.api import (
    GenerationFailure, LevelDefinition, LevelSpecification, Position,
    TerrainGeneratorContract, TerrainTopology,
    to_artifact_definition, to_character_definition, to_enemy_definition,
)
from src.student.artifact import Artifact
from src.student.character import Character
from src.student.enemy import Enemy
from src.student.terrain_generator import Graph   # parent class of LevelGraph

_COMPONENT = "LevelGenerator"       # the name used in error messages
_PLACEMENT_TRIES = 24               # how many times we try to place things on ONE map
# Map shapes that are trees: their start and exit must be dead ends (leaves).
_LEAF_TOPOLOGIES = (
    TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH, TerrainTopology.BRANCHING_TREE,
)


def _mix(seed: int, salt: int) -> int:
    """Stable integer mixing (never use str/tuple hash(): it is randomized)."""
    # Scrambles (seed, salt) into one big number to start a random generator.
    # Multiply by big odd constants, keep 64 bits (& (2**64 - 1)), then XOR the
    # high bits into the low bits. Same inputs -> same output, every time.
    value = (seed * 0x9E3779B97F4A7C15 + (salt + 1) * 0xD6E8FEB86659FD93) & (2**64 - 1)
    value ^= value >> 29
    return value


class LevelGraph(Graph):
    """INHERITANCE: a LevelGraph is-a Graph.

    From Graph it gets the adjacency list, vertices(), neighbors(), leaves(),
    junctions() and bfs(). It adds the extra tools the level generator needs:
    bridges, a limited BFS, and the cheapest number of turns to finish.
    """

    def __init__(self, rows: tuple[str, ...]) -> None:
        super().__init__(rows)                    # Graph builds the adjacency list
        self.__bridges = self._find_bridges()     # ENCAPSULATION: private

    def _find_bridges(self) -> set:
        """Iterative lowlink DFS over every component; edges as (min, max).

        A bridge is an edge with no other way around it: removing it splits the
        map. Edges that are not bridges are part of a loop (cycle).

        Example:
            A B # #        A-B, A-C, B-D, C-D form a loop: NOT bridges
            C D E F        (remove one, you can still go around the other way).
                           D-E and E-F are BRIDGES (remove one: the map splits).

        How it works (Tarjan's bridge algorithm):
            discovery[t]  the ORDER in which DFS first visits tile t (0, 1, 2...)
            low[t]        the smallest discovery number that t, or any tile
                          DFS reached THROUGH t, can touch with an edge that
                          goes back to an older tile ("a way back up")

            When DFS finishes a child tile and goes back to its parent:
                if low[child] > discovery[parent]
                    -> nothing below the child can get back to the parent
                       (or older tiles) except by the edge parent-child,
                       so that edge is a BRIDGE.

            In the example: DFS visits A(0), C(1), D(2), B(3). B touches A,
            so low[B] = 0, and that "way back up" passes to D and C too: the
            loop edges are not bridges. E(4) and F(5) can only go back
            through D, so low[E] = 4 > discovery[D] = 2: D-E is a bridge,
            and low[F] = 5 > discovery[E] = 4: E-F is a bridge.

        This DFS uses an explicit STACK instead of recursion, so a very long
        corridor cannot hit Python's recursion limit. Each stack entry is
        (tile, its parent, an iterator over its neighbors not tried yet).
        """
        discovery, low, bridges = {}, {}, set()
        for root in self.vertices():                # every separate piece of floor
            if root in discovery:
                continue                            # already visited by an earlier DFS
            discovery[root] = low[root] = len(discovery)   # next visiting number
            stack = [(root, None, iter(self.neighbors(root)))]
            while stack:
                vertex, parent, neighbors = stack[-1]       # look at the top (do not pop yet)
                neighbor = next(neighbors, None)            # next untried neighbor, or None
                if neighbor is not None:
                    if neighbor == parent:
                        continue                            # the edge we just came along
                    if neighbor in discovery:
                        # An already-visited tile: a "way back up". Update low.
                        low[vertex] = min(low[vertex], discovery[neighbor])
                    else:
                        # A new tile: give it a number and go DEEPER (push it).
                        discovery[neighbor] = low[neighbor] = len(discovery)
                        stack.append((neighbor, vertex, iter(self.neighbors(neighbor))))
                else:
                    # All neighbors tried: this tile is finished, go back up (pop).
                    stack.pop()
                    if parent is not None:
                        # The parent can use every "way back up" its child found.
                        low[parent] = min(low[parent], low[vertex])
                        if low[vertex] > discovery[parent]:
                            # Store the edge as (smaller tile, bigger tile), so the
                            # same edge always has the same name in either direction.
                            bridges.add((min(parent, vertex), max(parent, vertex)))
        return bridges

    def reachable(self, start, longest):
        """BFS to ``longest`` moves: {cell: (distance, has_non_bridge_edge)}."""
        # Like Graph.bfs(), but:
        #   1. it stops spreading at `longest` moves (we do not need farther tiles);
        #   2. for every tile it also remembers whether the BFS route to it used a
        #      NON-bridge edge (an edge on a loop). If it did, there is a second,
        #      different way to that tile: an "alternate route".
        info = {start: (0, False)}          # the start: distance 0, no loop edge yet
        queue = deque([start])
        while queue:
            cell = queue.popleft()                  # the OLDEST tile in the queue
            distance, alternate = info[cell]        # unpack the pair
            if distance == longest:
                continue                            # far enough: do not go further
            for nb in self.neighbors(cell):
                if nb not in info:                  # a new tile
                    # Is the edge cell-nb on a loop (not a bridge)?
                    crossing = (min(cell, nb), max(cell, nb)) not in self.__bridges
                    # One step further; "alternate" stays True once it is True.
                    info[nb] = (distance + 1, alternate or crossing)
                    queue.append(nb)
        return info

    def minimum_turns(self, start, goal, enemy_counts) -> int | None:
        """Fewest accepted actions to finish: moves + ENGAGEs + EXIT.

        Entering a tile costs one move plus one ENGAGE per enemy on it, since
        every enemy there must be cleared (from the previous tile) first.

        DIJKSTRA'S ALGORITHM (a GREEDY algorithm, Module 8):
            Plain BFS only works when every step costs the same. Here a step
            onto an enemy tile costs MORE (1 move + 1 ENGAGE per enemy), so we
            use a PRIORITY QUEUE (heapq) instead of a normal queue. heappop()
            always gives the tile with the SMALLEST cost so far. The greedy
            choice "always finish the cheapest tile first" guarantees that the
            first time we pop the goal, its cost is the minimum.
        """
        best = {start: 0}           # tile -> cheapest cost found so far
        heap = [(0, start)]         # (cost, tile) pairs; the smallest cost comes out first
        while heap:
            cost, cell = heapq.heappop(heap)        # GREEDY: the cheapest tile
            if cost > best.get(cell, cost):
                continue                            # an old, outdated entry: skip it
            if cell == goal:
                return cost + 1  # explicit EXIT
            for nb in self.neighbors(cell):
                # cost to step onto nb = 1 move + 1 ENGAGE for each enemy there
                step = cost + 1 + enemy_counts.get(nb, 0)
                # Keep it if it is cheaper than what we knew. If nb is new,
                # best.get(...) returns step + 1, so the test is always True.
                if step < best.get(nb, step + 1):
                    best[nb] = step
                    heapq.heappush(heap, (step, nb))
        return None                                 # the goal cannot be reached


class LevelGenerator:
    """Use the supplied TerrainGeneratorContract; do not instantiate a replacement."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        # COMPOSITION: the LevelGenerator HAS-A terrain generator. It is given to
        # us from outside (we do not create our own), and we ask it for maps.
        self._terrain_generator = terrain_generator

    # ------------------------------------------------------------------ API
    # The workbench calls this. Same (specification, seed) -> same level.
    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        # Check the inputs (exact type checks).
        if type(specification) is not LevelSpecification:
            raise GenerationFailure(_COMPONENT, "specification must be a LevelSpecification")
        if type(seed) is not int or seed < 0:
            raise GenerationFailure(_COMPONENT, "seed must be a nonnegative integer")

        # Try up to max_attempts maps: seeds seed, seed+1, seed+2, ...
        for attempt in range(specification.max_attempts):
            try:
                # Ask the terrain generator (COMPOSITION) for a map.
                terrain = self._terrain_generator.generate_terrain(
                    specification.terrain_spec, seed + attempt,
                )
            except GenerationFailure:
                continue  # the next derived seed may succeed
            # Our own random generator for this attempt (deterministic).
            rng = random.Random(_mix(seed, attempt))
            level = self._assemble(specification, seed, terrain, rng)
            if level is not None:
                return level                        # success
        raise GenerationFailure(_COMPONENT, "attempt budget exhausted without a valid level")

    # ------------------------------------------------------------- assembly
    def _assemble(self, spec, seed, terrain, rng):
        # Build the GRAPH of the map once; everything below asks it questions.
        graph = LevelGraph(terrain.terrain_rows)
        # Reject maps whose shape breaks the rules:
        if graph.vertex_count() < 2:
            return None                             # need room for a start AND an exit
        if len(graph.junctions()) < spec.min_branch_tiles:
            return None                             # not enough branching tiles
        if len(graph.leaves()) > spec.max_dead_end_tiles:
            return None                             # too many dead ends
        if spec.terrain_spec.topology in (TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH):
            if len(graph.leaves()) != 2:
                return None                         # a path has exactly two ends

        # Where may the start and exit go? On tree-shaped maps: dead ends only.
        # On general maps: any floor tile. (conditional expression: A if test else B)
        endpoint_pool = (graph.leaves() if spec.terrain_spec.topology in _LEAF_TOPOLOGIES
                         else graph.vertices())
        if len(endpoint_pool) < 2:
            return None
        endpoint_set = set(endpoint_pool)           # same tiles, as a set (fast lookups)
        valid_ends: dict = {}  # per-terrain cache: start -> admissible exits

        for _ in range(_PLACEMENT_TRIES):
            # 1) pick a start and an exit
            chosen = self._choose_endpoints(spec, graph, endpoint_pool, endpoint_set, valid_ends, rng)
            if chosen is None:
                return None  # no endpoint pair exists on this terrain
            start, exit_cell = chosen               # unpack the pair
            # 2) place artifacts and enemies
            placed = self._place_entities(spec, graph, start, exit_cell, rng)
            if placed is None:
                continue                            # did not fit: try again
            artifacts, enemies = placed
            # 3) count the enemies on each tile: {(row, column): how many}
            counts: dict = {}
            for enemy in enemies:
                key = (enemy.position.row, enemy.position.column)
                counts[key] = counts.get(key, 0) + 1    # .get(key, 0): 0 if not there yet
            # 4) can the level be finished in time? (Dijkstra)
            turns = graph.minimum_turns(start, exit_cell, counts)
            if turns is None or turns > spec.max_turns:
                continue                            # too slow or impossible: try again
            # 5) build the level. The to_..._definition adapters read our
            #    classes' read-only properties (agent_id, artifact_id, position,
            #    value, enemy_id, encounter_penalty).
            #    Position(*start): the * unpacks (row, column) into two arguments.
            return LevelDefinition(
                level_id=spec.level_id,
                profile_id=spec.profile_id,
                seed=seed,
                terrain=terrain,
                start=Position(*start),
                exit=Position(*exit_cell),
                character=to_character_definition(Character(spec.agent_id)),
                artifacts=tuple(to_artifact_definition(a) for a in artifacts),
                enemies=tuple(to_enemy_definition(e) for e in enemies),
                patrols=(),
            )
        return None                                 # every placement try failed

    # ------------------------------------------------------------ endpoints
    def _choose_endpoints(self, spec, graph, pool, pool_set, cache, rng):
        # Try the possible start tiles in a random order.
        starts = list(pool)
        rng.shuffle(starts)
        for start in starts:
            # MEMOIZATION: if we already worked out the good exits for this
            # start, reuse them instead of running the BFS again.
            ends = cache.get(start)
            if ends is None:
                # BFS from the start (up to max_route_moves steps).
                info = graph.reachable(start, spec.max_route_moves)
                # Keep the tiles that can be the exit:
                #   - not the start itself, and in the endpoint pool
                #   - shortest route length between min and max route moves
                #   - has an alternate route, if the level requires one
                # sorted() gives a fixed order, so the same seed -> same choice.
                ends = sorted(
                    cell for cell, (distance, alternate) in info.items()
                    if cell != start and cell in pool_set
                    and spec.min_route_moves <= distance <= spec.max_route_moves
                    and (alternate or not spec.require_alternate_path)
                )
                cache[start] = ends                 # remember it for next time
            if ends:
                return start, ends[rng.randrange(len(ends))]   # a random good exit
        return None                                 # no start tile has a good exit

    # ------------------------------------------------------------- entities
    def _place_entities(self, spec, graph, start, exit_cell, rng):
        # The tiles each kind of object may use. Enemies NEVER go on the start.
        enemy_pool = [cell for cell in graph.vertices() if cell != start]
        artifact_pool = graph.vertices()
        if not spec.allow_entities_on_endpoints:
            # This level wants the start and exit to be empty.
            blocked = {start, exit_cell}
            enemy_pool = [c for c in enemy_pool if c not in blocked]
            artifact_pool = [c for c in artifact_pool if c not in blocked]

        if spec.allow_entity_overlap:
            # Overlap allowed: pick tiles WITH replacement (the same tile may be
            # picked more than once), one random pick per object.
            if (spec.enemy_count and not enemy_pool) or (spec.artifact_count and not artifact_pool):
                return None                         # we need tiles but there are none
            enemy_cells = [enemy_pool[rng.randrange(len(enemy_pool))]
                           for _ in range(spec.enemy_count)]
            artifact_cells = [artifact_pool[rng.randrange(len(artifact_pool))]
                              for _ in range(spec.artifact_count)]
        else:
            # No overlap: rng.sample picks DIFFERENT tiles (without replacement).
            if spec.enemy_count > len(enemy_pool):
                return None                         # not enough tiles for every enemy
            enemy_cells = rng.sample(enemy_pool, spec.enemy_count)
            taken = set(enemy_cells)
            # Artifacts may not share a tile with an enemy either.
            artifact_pool = [c for c in artifact_pool if c not in taken]
            if spec.artifact_count > len(artifact_pool):
                return None
            artifact_cells = rng.sample(artifact_pool, spec.artifact_count)

        # Create the OBJECTS (our own classes from artifact.py and enemy.py).
        # enumerate gives the number i, used for ids "artifact-0", "artifact-1", ...
        artifacts = [
            Artifact(f"artifact-{i}", Position(*cell),
                     rng.randint(spec.artifact_value_min, spec.artifact_value_max))
            for i, cell in enumerate(artifact_cells)
        ]
        enemies = [
            Enemy(f"enemy-{i}", Position(*cell),
                  rng.randint(spec.enemy_penalty_min, spec.enemy_penalty_max))
            for i, cell in enumerate(enemy_cells)
        ]
        return artifacts, enemies
