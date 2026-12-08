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
"""
from __future__ import annotations

import heapq
import random
from collections import deque

from src.api import (
    GenerationFailure, LevelDefinition, LevelSpecification, Position,
    TerrainGeneratorContract, TerrainTopology,
    to_artifact_definition, to_character_definition, to_enemy_definition,
)
from src.student.artifact import Artifact
from src.student.character import Character
from src.student.enemy import Enemy

_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_COMPONENT = "LevelGenerator"
_PLACEMENT_TRIES = 24
_LEAF_TOPOLOGIES = (
    TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH, TerrainTopology.BRANCHING_TREE,
)


def _mix(seed: int, salt: int) -> int:
    """Stable integer mixing (never use str/tuple hash(): it is randomized)."""
    value = (seed * 0x9E3779B97F4A7C15 + (salt + 1) * 0xD6E8FEB86659FD93) & (2**64 - 1)
    value ^= value >> 29
    return value


class _Graph:
    """Floor graph of one terrain, with bridge information."""

    def __init__(self, rows: tuple[str, ...]) -> None:
        self.cells = sorted(
            (r, c) for r, line in enumerate(rows) for c, ch in enumerate(line) if ch == "."
        )
        floor = set(self.cells)
        self.adjacent = {
            (r, c): [(r + dr, c + dc) for dr, dc in _DELTAS if (r + dr, c + dc) in floor]
            for r, c in self.cells
        }
        self.bridges = self._find_bridges()

    @property
    def branch_count(self) -> int:
        return sum(len(n) >= 3 for n in self.adjacent.values())

    @property
    def dead_end_count(self) -> int:
        return sum(len(n) == 1 for n in self.adjacent.values())

    def leaves(self) -> list:
        return [cell for cell in self.cells if len(self.adjacent[cell]) == 1]

    def _find_bridges(self) -> set:
        """Iterative lowlink DFS over every component; edges as (min, max)."""
        discovery, low, bridges = {}, {}, set()
        for root in self.cells:
            if root in discovery:
                continue
            discovery[root] = low[root] = len(discovery)
            stack = [(root, None, iter(self.adjacent[root]))]
            while stack:
                vertex, parent, neighbors = stack[-1]
                neighbor = next(neighbors, None)
                if neighbor is not None:
                    if neighbor == parent:
                        continue
                    if neighbor in discovery:
                        low[vertex] = min(low[vertex], discovery[neighbor])
                    else:
                        discovery[neighbor] = low[neighbor] = len(discovery)
                        stack.append((neighbor, vertex, iter(self.adjacent[neighbor])))
                else:
                    stack.pop()
                    if parent is not None:
                        low[parent] = min(low[parent], low[vertex])
                        if low[vertex] > discovery[parent]:
                            bridges.add((min(parent, vertex), max(parent, vertex)))
        return bridges

    def reachable(self, start, longest):
        """BFS to ``longest`` moves: {cell: (distance, has_non_bridge_edge)}."""
        info = {start: (0, False)}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            distance, alternate = info[cell]
            if distance == longest:
                continue
            for nb in self.adjacent[cell]:
                if nb not in info:
                    crossing = (min(cell, nb), max(cell, nb)) not in self.bridges
                    info[nb] = (distance + 1, alternate or crossing)
                    queue.append(nb)
        return info

    def minimum_turns(self, start, goal, enemy_counts) -> int | None:
        """Fewest accepted actions to finish: moves + ENGAGEs + EXIT.

        Entering a tile costs one move plus one ENGAGE per enemy on it, since
        every enemy there must be cleared (from the previous tile) first.
        """
        best = {start: 0}
        heap = [(0, start)]
        while heap:
            cost, cell = heapq.heappop(heap)
            if cost > best.get(cell, cost):
                continue
            if cell == goal:
                return cost + 1  # explicit EXIT
            for nb in self.adjacent[cell]:
                step = cost + 1 + enemy_counts.get(nb, 0)
                if step < best.get(nb, step + 1):
                    best[nb] = step
                    heapq.heappush(heap, (step, nb))
        return None


class LevelGenerator:
    """Use the supplied TerrainGeneratorContract; do not instantiate a replacement."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

    # ------------------------------------------------------------------ API
    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        if type(specification) is not LevelSpecification:
            raise GenerationFailure(_COMPONENT, "specification must be a LevelSpecification")
        if type(seed) is not int or seed < 0:
            raise GenerationFailure(_COMPONENT, "seed must be a nonnegative integer")

        for attempt in range(specification.max_attempts):
            try:
                terrain = self._terrain_generator.generate_terrain(
                    specification.terrain_spec, seed + attempt,
                )
            except GenerationFailure:
                continue  # the next derived seed may succeed
            rng = random.Random(_mix(seed, attempt))
            level = self._assemble(specification, seed, terrain, rng)
            if level is not None:
                return level
        raise GenerationFailure(_COMPONENT, "attempt budget exhausted without a valid level")

    # ------------------------------------------------------------- assembly
    def _assemble(self, spec, seed, terrain, rng):
        graph = _Graph(terrain.terrain_rows)
        if len(graph.cells) < 2:
            return None
        if graph.branch_count < spec.min_branch_tiles:
            return None
        if graph.dead_end_count > spec.max_dead_end_tiles:
            return None
        if spec.terrain_spec.topology in (TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH):
            if graph.dead_end_count != 2:
                return None

        endpoint_pool = (graph.leaves() if spec.terrain_spec.topology in _LEAF_TOPOLOGIES
                         else list(graph.cells))
        if len(endpoint_pool) < 2:
            return None
        endpoint_set = set(endpoint_pool)
        valid_ends: dict = {}  # per-terrain cache: start -> admissible exits

        for _ in range(_PLACEMENT_TRIES):
            chosen = self._choose_endpoints(spec, graph, endpoint_pool, endpoint_set, valid_ends, rng)
            if chosen is None:
                return None  # no endpoint pair exists on this terrain
            start, exit_cell = chosen
            placed = self._place_entities(spec, graph, start, exit_cell, rng)
            if placed is None:
                continue
            artifacts, enemies = placed
            counts: dict = {}
            for enemy in enemies:
                key = (enemy.position.row, enemy.position.column)
                counts[key] = counts.get(key, 0) + 1
            turns = graph.minimum_turns(start, exit_cell, counts)
            if turns is None or turns > spec.max_turns:
                continue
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
        return None

    # ------------------------------------------------------------ endpoints
    def _choose_endpoints(self, spec, graph, pool, pool_set, cache, rng):
        starts = list(pool)
        rng.shuffle(starts)
        for start in starts:
            ends = cache.get(start)
            if ends is None:
                info = graph.reachable(start, spec.max_route_moves)
                ends = sorted(
                    cell for cell, (distance, alternate) in info.items()
                    if cell != start and cell in pool_set
                    and spec.min_route_moves <= distance <= spec.max_route_moves
                    and (alternate or not spec.require_alternate_path)
                )
                cache[start] = ends
            if ends:
                return start, ends[rng.randrange(len(ends))]
        return None

    # ------------------------------------------------------------- entities
    def _place_entities(self, spec, graph, start, exit_cell, rng):
        enemy_pool = [cell for cell in graph.cells if cell != start]
        artifact_pool = list(graph.cells)
        if not spec.allow_entities_on_endpoints:
            blocked = {start, exit_cell}
            enemy_pool = [c for c in enemy_pool if c not in blocked]
            artifact_pool = [c for c in artifact_pool if c not in blocked]

        if spec.allow_entity_overlap:
            if (spec.enemy_count and not enemy_pool) or (spec.artifact_count and not artifact_pool):
                return None
            enemy_cells = [enemy_pool[rng.randrange(len(enemy_pool))]
                           for _ in range(spec.enemy_count)]
            artifact_cells = [artifact_pool[rng.randrange(len(artifact_pool))]
                              for _ in range(spec.artifact_count)]
        else:
            if spec.enemy_count > len(enemy_pool):
                return None
            enemy_cells = rng.sample(enemy_pool, spec.enemy_count)
            taken = set(enemy_cells)
            artifact_pool = [c for c in artifact_pool if c not in taken]
            if spec.artifact_count > len(artifact_pool):
                return None
            artifact_cells = rng.sample(artifact_pool, spec.artifact_count)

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
