"""Controller that finds the best route using BFS and DFS.

OOP part (classes):
    World            - facts about the map, enemies, patrols
    Objective        - one thing we may do: collect an artifact or fight an enemy
    Planner          - builds the best plan
    AgentController  - plays the plan one action per turn

DSA part (algorithms):
    bfs()            - Breadth-First Search (uses a queue): shortest path from
                       our tile to every other tile we can reach
    Planner.dfs()    - Depth-First Search (recursion + backtracking): tries
                       every order of objectives, then walks to the exit

Score of a plan = artifact values - deduction_rate * total cost
(total cost = number of actions + enemy penalties). The highest score wins.
"""
from collections import deque

from src.api import Position, WorldAction, WorldActionType
from src.student.artifact import Artifact
from src.student.enemy import Enemy

# (row change, column change, action)
MOVES = [
    (-1, 0, WorldActionType.MOVE_NORTH),
    (1, 0, WorldActionType.MOVE_SOUTH),
    (0, -1, WorldActionType.MOVE_WEST),
    (0, 1, WorldActionType.MOVE_EAST),
]

MAX_STEPS = 3000  # stop the DFS if it gets too big


# ---------------------------------------------------------------- OOP: World
class World:
    """Everything we need to know about the current snapshot."""

    def __init__(self, state):
        level = state.level
        self.terrain = state.terrain
        self.exit = state.exit_position
        self.allowed = state.allowed_actions
        self.rate = state.deduction_rate
        self.patrols = level.patrols

        self.artifacts = []
        for definition in level.artifacts:
            self.artifacts.append(Artifact.from_definition(definition))

        # Patrols walk by themselves and cannot be engaged, so skip them here.
        patrol_ids = [patrol.enemy_id for patrol in self.patrols]
        self.enemies = []
        for definition in level.enemies:
            if definition.enemy_id not in patrol_ids:
                self.enemies.append(Enemy.from_definition(definition))

        # The last turn number where we may still act.
        limit = state.max_turns
        if state.deadline_turn is not None:
            limit = min(limit, state.deadline_turn)
        self.last_turn = limit - 1

    def patrol_tiles(self, turn):
        """Tiles that patrols stand on at this turn."""
        tiles = set()
        for patrol in self.patrols:
            index = (patrol.initial_phase + turn) % patrol.period
            tiles.add(patrol.positions[index])
        return tiles

    def enemy_tiles(self, defeated):
        """Tiles blocked by enemies that are still alive."""
        tiles = set()
        for enemy in self.enemies:
            if enemy.enemy_id not in defeated:
                tiles.add(enemy.position)
        return tiles

    def neighbors(self, tile, turn, defeated):
        """Tiles we can step to from `tile` at this turn, with the action to do it."""
        blocked = self.enemy_tiles(defeated)
        patrols_now = self.patrol_tiles(turn)
        patrols_next = self.patrol_tiles(turn + 1)

        result = []
        for d_row, d_col, action in MOVES:
            if action not in self.allowed:
                continue
            next_tile = Position(tile.row + d_row, tile.column + d_col)
            if not self.terrain.is_traversable(next_tile):
                continue
            if next_tile in blocked or next_tile in patrols_now or next_tile in patrols_next:
                continue
            result.append((next_tile, action))

        # With patrols, waiting can be smart (let the patrol pass).
        if self.patrols and WorldActionType.WAIT in self.allowed:
            if tile not in patrols_next:
                result.append((tile, WorldActionType.WAIT))
        return result


class Objective:
    """One optional job: collect an artifact or engage an enemy."""

    def __init__(self, kind, object_id, stand_at, action, extra_cost, value, route):
        self.kind = kind              # "artifact" or "enemy"
        self.object_id = object_id
        self.stand_at = stand_at      # tile where we do the action
        self.action = action          # the COLLECT or ENGAGE action
        self.extra_cost = extra_cost  # enemy penalty (0 for artifacts)
        self.value = value            # artifact points (0 for enemies)
        self.route = route            # actions to walk to stand_at


# ------------------------------------------------------------- DSA: BFS
def bfs(world, start, turn, defeated):
    """Breadth-First Search with a queue.

    Returns a dictionary {tile: list of actions} with the SHORTEST way from
    `start` to every tile we can reach. BFS visits tiles in order of distance,
    so the first time we reach a tile is the shortest way.

    With patrols, the same tile at a different turn counts as a new state.
    """
    use_turns = len(world.patrols) > 0

    def state_of(tile, t):
        if use_turns:
            return (tile, t)
        return tile

    shortest = {start: []}
    visited = {state_of(start, turn)}
    queue = deque()
    queue.append((start, turn, []))

    while queue:
        tile, t, actions = queue.popleft()
        if t >= world.last_turn:
            continue
        for next_tile, action in world.neighbors(tile, t, defeated):
            state = state_of(next_tile, t + 1)
            if state in visited:
                continue
            visited.add(state)
            new_actions = actions + [WorldAction(action)]
            if next_tile not in shortest:
                shortest[next_tile] = new_actions
            queue.append((next_tile, t + 1, new_actions))
    return shortest


class Planner:
    """Finds the best plan with DFS (and BFS for each walk)."""

    def __init__(self, world):
        self.world = world
        self.steps = 0
        self.best_actions = None
        self.best_score = 0
        self.best_cost = 0

    def make_plan(self, state):
        """Return the best list of actions, or [] if there is no way to finish."""
        self.dfs(
            tile=state.agent_position,
            turn=state.turn,
            collected=set(state.collected_artifact_ids),
            defeated=set(state.defeated_enemy_ids),
            cost=0,
            value=0,
            actions=[],
        )
        return self.best_actions or []

    # ---------------------------------------------------------- DSA: DFS
    def dfs(self, tile, turn, collected, defeated, cost, value, actions):
        """Depth-First Search with backtracking.

        At every step we have choices: leave now, or do one more objective.
        We go deep into one choice, then come back (backtrack) and try the next.
        """
        self.steps += 1
        if self.steps > MAX_STEPS:
            return
        world = self.world
        paths = bfs(world, tile, turn, defeated)

        # Choice 1: walk to the exit and leave. Remember it if it is the best so far.
        if world.exit in paths:
            walk = paths[world.exit]
            total_cost = cost + len(walk) + 1          # +1 for the EXIT action
            score = value - world.rate * total_cost
            if self.is_better(score, total_cost):
                self.best_actions = actions + walk + [WorldAction(WorldActionType.EXIT)]
                self.best_score = score
                self.best_cost = total_cost

        # Skip this branch if collecting everything left still cannot win.
        value_left = 0
        for artifact in world.artifacts:
            if artifact.artifact_id not in collected:
                value_left += artifact.value
        best_possible = value + value_left - world.rate * cost
        if self.best_actions is not None and best_possible <= self.best_score:
            return

        # Choice 2: do one objective, then search again from there.
        for objective in self.find_objectives(paths, turn, collected, defeated):
            new_collected = set(collected)
            new_defeated = set(defeated)
            if objective.kind == "artifact":
                new_collected.add(objective.object_id)
            else:
                new_defeated.add(objective.object_id)

            walk_length = len(objective.route)
            self.dfs(
                tile=objective.stand_at,
                turn=turn + walk_length + 1,
                collected=new_collected,
                defeated=new_defeated,
                cost=cost + walk_length + 1 + objective.extra_cost,
                value=value + objective.value,
                actions=actions + objective.route + [objective.action],
            )

    def is_better(self, score, cost):
        if self.best_actions is None:
            return True
        if score != self.best_score:
            return score > self.best_score
        return cost < self.best_cost

    def find_objectives(self, paths, turn, collected, defeated):
        """Objectives we can reach right now, nearest first."""
        world = self.world
        objectives = []

        if WorldActionType.COLLECT in world.allowed:
            for artifact in world.artifacts:
                if artifact.artifact_id in collected:
                    continue
                if artifact.position in paths:
                    route = paths[artifact.position]
                    objectives.append(Objective(
                        "artifact", artifact.artifact_id, artifact.position,
                        artifact.collect_action(), 0, artifact.value, route))

        if WorldActionType.ENGAGE in world.allowed:
            for enemy in world.enemies:
                if enemy.enemy_id in defeated:
                    continue
                stand_at = self.tile_next_to(paths, enemy.position)
                if stand_at is not None:
                    objectives.append(Objective(
                        "enemy", enemy.enemy_id, stand_at,
                        enemy.engage_action(), enemy.encounter_penalty, 0, paths[stand_at]))

        # Keep only objectives that fit in the turn limit and are safe from patrols.
        usable = []
        for objective in objectives:
            arrival = turn + len(objective.route)
            if arrival + 1 > world.last_turn:
                continue
            if objective.stand_at in world.patrol_tiles(arrival + 1):
                continue
            usable.append(objective)

        usable.sort(key=lambda objective: len(objective.route))
        return usable

    def tile_next_to(self, paths, target):
        """The reachable tile next to `target` that is closest to us."""
        best = None
        for d_row, d_col, _action in MOVES:
            tile = Position(target.row + d_row, target.column + d_col)
            if tile not in paths:
                continue
            if best is None or len(paths[tile]) < len(paths[best]):
                best = tile
        return best


# ------------------------------------------------------- OOP: the controller
class AgentController:
    """Makes a plan once, then plays it one action per turn."""

    def __init__(self):
        self.plan = []

    def choose_action(self, state, agent_id):
        # Make a new plan when we have none left.
        if not self.plan:
            planner = Planner(World(state))
            self.plan = planner.make_plan(state)

        if self.plan:
            return self.plan.pop(0)

        # No way to finish: wait if we may.
        if WorldActionType.WAIT in state.allowed_actions:
            return WorldAction.wait()
        raise ValueError("No route or valid action is available.")

    @staticmethod
    def _living_enemies(state: WorldSnapshot) -> list:
        """Return enemies that have not been defeated."""
        return [
            enemy
            for enemy in state.level.enemies
            if enemy.enemy_id not in state.defeated_enemy_ids
        ]

    @staticmethod
    def _collect_artifact_at_current_position(
        state: WorldSnapshot,
        allowed_actions: Set[WorldActionType],
    ) -> Optional[WorldAction]:
        """Collect an uncollected artifact on the current tile."""
        if WorldActionType.COLLECT not in allowed_actions:
            return None

        for artifact in state.level.artifacts:
            if (
                artifact.position == state.agent_position
                and artifact.artifact_id not in state.collected_artifact_ids
            ):
                return WorldAction(
                    WorldActionType.COLLECT,
                    target_id=artifact.artifact_id,
                )

        return None

    @staticmethod
    def _exit_at_exit_position(
        state: WorldSnapshot,
        allowed_actions: Set[WorldActionType],
    ) -> Optional[WorldAction]:
        """Exit explicitly when standing on the exit."""
        if (
            state.agent_position == state.exit_position
            and WorldActionType.EXIT in allowed_actions
        ):
            return WorldAction(WorldActionType.EXIT)

        return None

    @staticmethod
    def _move_to_nearest_reachable_artifact(
        state: WorldSnapshot,
        blocked_positions: Set[Position],
        allowed_actions: Set[WorldActionType],
    ) -> Optional[WorldAction]:
        """Move toward the closest artifact reachable without combat."""
        reachable_artifacts = []

        for artifact in state.level.artifacts:
            if artifact.artifact_id in state.collected_artifact_ids:
                continue

            route = _shortest_route(
                state,
                artifact.position,
                blocked_positions,
                allowed_actions,
            )

            if route is not None:
                action, distance = route
                reachable_artifacts.append((distance, action))

        if not reachable_artifacts:
            return None

        _, closest_action = min(
            reachable_artifacts,
            key=lambda item: item[0],
        )
        return closest_action

    def _move_to_artifact_by_engaging_enemy(
        self,
        state: WorldSnapshot,
        living_enemies: Iterable,
        blocked_positions: Set[Position],
        allowed_actions: Set[WorldActionType],
    ) -> Optional[WorldAction]:
        """Move toward or engage an enemy blocking an uncollected artifact."""
        remaining_artifacts = [
            artifact
            for artifact in state.level.artifacts
            if artifact.artifact_id not in state.collected_artifact_ids
        ]

        remaining_artifacts.sort(
            key=lambda artifact: state.agent_position.manhattan_distance(
                artifact.position
            )
        )

        for artifact in remaining_artifacts:
            action = self._plan_route_with_enemy(
                state,
                artifact.position,
                living_enemies,
                blocked_positions,
                allowed_actions,
            )
            if action is not None:
                return action

        return None

    def _move_to_exit_by_engaging_enemy(
        self,
        state: WorldSnapshot,
        living_enemies: Iterable,
        blocked_positions: Set[Position],
        allowed_actions: Set[WorldActionType],
    ) -> Optional[WorldAction]:
        """Move toward or engage an enemy blocking the exit."""
        return self._plan_route_with_enemy(
            state,
            state.exit_position,
            living_enemies,
            blocked_positions,
            allowed_actions,
        )

    def _plan_route_with_enemy(
        self,
        state: WorldSnapshot,
        goal: Position,
        living_enemies: Iterable,
        blocked_positions: Set[Position],
        allowed_actions: Set[WorldActionType],
    ) -> Optional[WorldAction]:
        """
        Find a route to a goal, or engage an enemy whose removal opens it.

        Returns None when no such route or enemy is available.
        """
        route = _shortest_route(
            state,
            goal,
            blocked_positions,
            allowed_actions,
        )
        if route is not None:
            action, _distance = route
            return action

        if WorldActionType.ENGAGE not in allowed_actions:
            return None

        for enemy in living_enemies:
            if not self._removing_enemy_opens_route(
                state,
                goal,
                enemy,
                living_enemies,
                blocked_positions,
                allowed_actions,
            ):
                continue

            action = self._move_to_enemy(
                state,
                enemy,
                blocked_positions,
                allowed_actions,
            )
            if action is not None:
                return action

        return None

    @staticmethod
    def _removing_enemy_opens_route(
        state: WorldSnapshot,
        goal: Position,
        enemy,
        living_enemies: Iterable,
        blocked_positions: Set[Position],
        allowed_actions: Set[WorldActionType],
    ) -> bool:
        """Check whether removing an enemy makes the goal reachable."""
        del blocked_positions  # Kept explicit in the public plan for clarity.

        other_blockers = {
            other.position
            for other in living_enemies
            if other.enemy_id != enemy.enemy_id
        }

        return _shortest_route(
            state,
            goal,
            other_blockers,
            allowed_actions,
        ) is not None

    def _move_to_enemy(
        self,
        state: WorldSnapshot,
        enemy,
        blocked_positions: Set[Position],
        allowed_actions: Set[WorldActionType],
    ) -> Optional[WorldAction]:
        """Engage an adjacent enemy or move toward an adjacent approach tile."""
        position = state.agent_position

        if position.manhattan_distance(enemy.position) == 1:
            return WorldAction(
                WorldActionType.ENGAGE,
                target_id=enemy.enemy_id,
            )

        approaches = []

        for row_delta, column_delta, _action_type in _MOVES:
            neighbor = Position(
                enemy.position.row + row_delta,
                enemy.position.column + column_delta,
            )

            if not state.terrain.is_traversable(neighbor):
                continue
            if neighbor in blocked_positions:
                continue

            route = _shortest_route(
                state,
                neighbor,
                blocked_positions,
                allowed_actions,
            )
            if route is not None:
                action, distance = route
                approaches.append((distance, action))

        if not approaches:
            return None

        _, shortest_action = min(
            approaches,
            key=lambda item: item[0],
        )
        return shortest_action
