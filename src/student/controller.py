"""Controller that finds the best route using BFS and DFS.

OOP part (classes):
    World            - facts about the map, artifacts, enemies, patrols
    RouteTree        - the TREE that BFS builds (every tile remembers its parent)
    Objective        - one optional job: an Artifact or Enemy + where to stand
    Planner          - builds the best plan
    AgentController  - plays the plan one action per turn

    COMPOSITION ("has-a"): AgentController has a plan made by a Planner,
    a Planner has a World, a World has Artifacts and Enemies, and an
    Objective has one Artifact or Enemy inside it.

DSA part (algorithms):
    bfs()            - Breadth-First Search (queue): shortest way from our tile
                       to every tile we can reach. It returns a RouteTree.
    RouteTree.actions_to()
                     - RECURSION: climbs the tree from a tile back to the root
    Planner.dfs()    - Depth-First Search with RECURSION and BACKTRACKING: tries
                       every order of objectives, then walks to the exit

The map is a GRAPH: tiles are vertices, a legal move is an edge. With patrols a
vertex is (tile, turn), like the "(room, has_key)" state in Module 7, section 10.

Score of a plan = artifact values - deduction_rate * total cost
(total cost = number of actions + enemy penalties). The highest score wins.

HOW ONE TURN WORKS (the big picture)
------------------------------------
    The workbench calls  AgentController.choose_action(state, agent_id)
    once every turn. On the FIRST call we have no plan yet, so:

      1. World(state)            reads the snapshot into simple lists/sets
      2. Planner(world)          gets ready to search
      3. planner.make_plan(...)  runs the DFS below and returns the best list
                                 of actions, for example
                                 [MOVE_EAST, MOVE_EAST, COLLECT, MOVE_SOUTH, EXIT]
      4. we return the first action of the list.

    On the next calls we just return the next action of the list.

HOW THE TWO SEARCHES WORK TOGETHER
----------------------------------
    BFS answers: "From where I stand now, what is the SHORTEST walk to every
                  tile?"  (one BFS = one RouteTree)
    DFS answers: "In which ORDER should I do the objectives (collect artifact
                  A, fight enemy G, collect B, ...) and when should I leave?"

    Every time the DFS stands on a new tile, it runs a new BFS from that tile.
    It uses the BFS answers to know how far each objective and the exit are.
"""
# deque = "double-ended queue". popleft() takes the FIRST item in O(1) time.
# (A normal list's pop(0) has to shift every other item, which is slow.)
from collections import deque

# Position        -> one tile: Position(row, column)
# WorldAction     -> one action we can send to the workbench
# WorldActionType -> the names of actions (MOVE_NORTH, COLLECT, ENGAGE, EXIT, WAIT...)
from src.api import Position, WorldAction, WorldActionType
from src.student.artifact import Artifact     # our own classes (see artifact.py)
from src.student.enemy import Enemy           # and enemy.py

# Each move as (row change, column change, action).
# Rows grow DOWNWARD, so north (up) is row - 1 and south (down) is row + 1.
#
#                 north (-1, 0)
#     west (0, -1)    [tile]    east (0, +1)
#                 south (+1, 0)
#
# The order of this list matters: BFS tries neighbors in this order, so when two
# routes are equally short, the one found first (north before south, ...) wins.
MOVES = [
    (-1, 0, WorldActionType.MOVE_NORTH),
    (1, 0, WorldActionType.MOVE_SOUTH),
    (0, -1, WorldActionType.MOVE_WEST),
    (0, 1, WorldActionType.MOVE_EAST),
]

# Safety limit: the DFS stops after this many calls, so planning always finishes
# well inside the workbench's 2-second limit, even on maps with many objects.
MAX_STEPS = 3000


# ---------------------------------------------------------------- OOP: World
class World:
    """Everything we need to know about the current snapshot."""

    def __init__(self, state):
        # `state` is the snapshot the workbench gives us. We copy the parts we
        # need into short names so the rest of the code is easier to read.
        level = state.level                     # the level: artifacts, enemies, patrols
        self.terrain = state.terrain            # the map (walls and floor)
        self.exit = state.exit_position         # the tile where we must EXIT
        self.allowed = state.allowed_actions    # actions this level allows
        self.rate = state.deduction_rate        # points lost per unit of cost
        self.patrols = level.patrols            # enemies that walk in a loop

        # COMPOSITION: the World has Artifact and Enemy objects.
        # Skip the ones that are already collected or defeated.
        self.artifacts = []
        for definition in level.artifacts:
            if definition.artifact_id not in state.collected_artifact_ids:
                # from_definition is a class method (a second constructor)
                self.artifacts.append(Artifact.from_definition(definition))

        # Patrols walk by themselves and cannot be engaged, so skip them here.
        # (list comprehension: builds a list of every patrol's enemy_id)
        patrol_ids = [patrol.enemy_id for patrol in self.patrols]
        self.enemies = []
        for definition in level.enemies:
            if definition.enemy_id in patrol_ids:
                continue                        # "continue" = skip to the next enemy
            if definition.enemy_id not in state.defeated_enemy_ids:
                self.enemies.append(Enemy.from_definition(definition))

        # POLYMORPHISM: one list that holds both Artifacts and Enemies.
        # The planner treats them the same way through their shared methods.
        self.things = self.artifacts + self.enemies     # "+" joins two lists

        # The last turn number where we may still act.
        # The level ends at max_turns, or earlier if it has a deadline.
        limit = state.max_turns
        if state.deadline_turn is not None:
            limit = min(limit, state.deadline_turn)     # the earlier of the two
        self.last_turn = limit - 1                      # turns are counted from 0

    def patrol_tiles(self, turn):
        """Tiles that patrols stand on at this turn."""
        # A patrol walks through its list of positions again and again.
        # The modulo (%) makes the index "wrap around" to 0 at the end.
        # Example: 4 positions (period 4), initial_phase 1:
        #     turn 0 -> index 1,  turn 1 -> index 2,  turn 2 -> index 3,
        #     turn 3 -> index 0,  turn 4 -> index 1, ...
        tiles = set()                       # a set: fast "is this tile in it?" checks
        for patrol in self.patrols:
            index = (patrol.initial_phase + turn) % patrol.period
            tiles.add(patrol.positions[index])
        return tiles

    def enemy_tiles(self, done):
        """Tiles blocked by enemies that we have not defeated yet."""
        # `done` holds the objects the plan has already used. An enemy in `done`
        # has been defeated in this plan, so its tile is free again.
        tiles = set()
        for enemy in self.enemies:
            if enemy not in done:
                tiles.add(enemy.position)
        return tiles

    def neighbors(self, tile, turn, done):
        """Tiles we can step to from `tile` at this turn, with the action to do it.
        (These are the EDGES of the graph.)"""
        # Work out the blocked tiles ONCE, before the loop.
        blocked = self.enemy_tiles(done)            # living enemies
        patrols_now = self.patrol_tiles(turn)       # where patrols are now
        patrols_next = self.patrol_tiles(turn + 1)  # where they will be next turn

        result = []                                 # list of (next tile, action)
        for d_row, d_col, action in MOVES:          # try north, south, west, east
            if action not in self.allowed:
                continue                            # this level forbids that move
            # The tile one step away in this direction.
            next_tile = Position(tile.row + d_row, tile.column + d_col)
            if not self.terrain.is_traversable(next_tile):
                continue                            # a wall, or outside the map
            # Do not walk into an enemy, and do not walk into a patrol now or
            # where it will be after this turn (we would bump into it).
            if next_tile in blocked or next_tile in patrols_now or next_tile in patrols_next:
                continue
            result.append((next_tile, action))      # this is a legal EDGE

        # With patrols, waiting can be smart (let the patrol pass).
        # WAIT is an edge from (tile, turn) to (same tile, turn + 1).
        if self.patrols and WorldActionType.WAIT in self.allowed:
            if tile not in patrols_next:            # only if no patrol walks onto us
                result.append((tile, WorldActionType.WAIT))
        return result


# ------------------------------------------------------------ DSA: TREE
class RouteTree:
    """The TREE that BFS builds (Module 7: "Recovering a path from BFS").

    The root is the tile where we start. Every other tile BFS reaches has exactly
    ONE parent: the tile we came from. Climbing from a tile up to the root, then
    reversing, gives the shortest route to that tile.

    A "state" is a tile, or (tile, turn) when there are patrols.

    Example (S = start, # = wall). BFS from S builds this tree:

        map:   S . .          tree:   S
               . # .                  |-- (1,0) by MOVE_SOUTH
               . . X                  |    '-- (2,0) by MOVE_SOUTH
                                      |         '-- (2,1) by MOVE_EAST
                                      |              '-- X (2,2) by MOVE_EAST
                                      '-- (0,1) by MOVE_EAST
                                           '-- (0,2) by MOVE_EAST
                                                '-- (1,2) by MOVE_SOUTH

    Every tile has ONE parent and there are no loops, so it is a TREE.
    """

    def __init__(self, root_state, root_tile):
        # ENCAPSULATION: private dictionaries, used only through the methods.
        # The root has no parent (None) and is 0 actions away from itself.
        self.__parent = {root_state: None}  # state -> (parent state, action)
        self.__depth = {root_state: 0}      # state -> number of actions from root
        self.__first = {root_tile: root_state}  # tile -> first state reaching it

    def contains(self, state):
        # True if BFS has already reached this state ("seen" check).
        # Looking up a key in a dictionary is O(1): very fast.
        return state in self.__parent

    def add(self, state, tile, parent_state, action):
        # Hang a new branch on the tree: `state` is a child of `parent_state`,
        # and `action` is the move that goes from the parent to the child.
        self.__parent[state] = (parent_state, action)
        # One more action than the parent needed.
        self.__depth[state] = self.__depth[parent_state] + 1
        # With patrols, the same tile can be reached at different turns
        # (different states). We remember only the FIRST one per tile.
        if tile not in self.__first:
            self.__first[tile] = state      # BFS: the first time is the shortest

    def can_reach(self, tile):
        # True if BFS reached this tile at all.
        return tile in self.__first

    def distance_to(self, tile):
        # How many actions the shortest route to this tile takes.
        return self.__depth[self.__first[tile]]

    def actions_to(self, tile):
        """The list of actions from the root to `tile`."""
        # Find the state that first reached this tile, then climb from it.
        return self.__climb(self.__first[tile])

    def __climb(self, state):
        """RECURSION: climb from `state` up to the root.

        Base case:      the root has no parent, so there are no actions.
        Recursive case: the actions to my parent, then the action into me.

        Example with the tree above, actions_to(X):
            __climb(X)          asks __climb((2,1))
              __climb((2,1))    asks __climb((2,0))
                __climb((2,0))  asks __climb((1,0))
                  __climb((1,0)) asks __climb(S)
                    __climb(S)   -> []                  (base case: the root)
                  (1,0) adds SOUTH -> [SOUTH]
                (2,0) adds SOUTH   -> [SOUTH, SOUTH]
              (2,1) adds EAST      -> [SOUTH, SOUTH, EAST]
            X adds EAST            -> [SOUTH, SOUTH, EAST, EAST]
        The calls go UP the tree; the list is built on the way BACK DOWN,
        so the actions come out in the right order (start -> X).
        """
        # The name starts with two underscores, so this method is private too.
        if self.__parent[state] is None:
            return []                                   # BASE CASE: we are at the root
        parent_state, action = self.__parent[state]     # unpack the (parent, action) pair
        actions = self.__climb(parent_state)            # RECURSIVE CASE: route to my parent
        actions.append(WorldAction(action))             # ...then the step into me
        return actions


# ------------------------------------------------------------- DSA: BFS
def bfs(world, start, turn, done):
    """Breadth-First Search with a queue.

    Returns a RouteTree with the SHORTEST way from `start` to every tile we can
    reach. BFS visits tiles in order of distance, so the first time we reach a
    tile is the shortest way.

    With patrols, the same tile at a different turn counts as a new state.

    How it works, step by step:
        1. Put the start in the queue. It is the root of the tree.
        2. Take the OLDEST item out of the queue (first in, first out).
        3. Look at each neighbor. If it is new, add it to the tree (its parent
           is the tile we just took out) and put it at the BACK of the queue.
        4. Repeat 2-3 until the queue is empty.

    Because the queue is first-in-first-out, all tiles 1 step away come out
    before any tile 2 steps away, then all 2-step tiles, and so on. That is why
    the first route BFS finds to a tile is always a shortest one.

    Example (the map in RouteTree's docstring, S at (0,0)):
        queue: [S]                  take S      -> add (1,0) and (0,1)
        queue: [(1,0), (0,1)]       take (1,0)  -> add (2,0)
        queue: [(0,1), (2,0)]       take (0,1)  -> add (0,2)
        queue: [(2,0), (0,2)]       take (2,0)  -> add (2,1)
        queue: [(0,2), (2,1)]       take (0,2)  -> add (1,2)
        queue: [(2,1), (1,2)]       take (2,1)  -> add (2,2)
        queue: [(1,2), (2,2)]       take (1,2)  -> (2,2) already seen, skip it
        queue: [(2,2)]              take (2,2)  -> nothing new
        queue: []                   done

    Running time: O(V + E) (every state and every edge is looked at once).
    """
    # Without patrols the map never changes, so the tile alone is enough.
    # With patrols, being on a tile at turn 3 is not the same as being there at
    # turn 4 (the patrol may have moved), so a state is (tile, turn). This is a
    # "state-space graph", like (room, has_key) in Module 7.
    use_turns = len(world.patrols) > 0

    def state_of(tile, t):
        # A small helper function written INSIDE bfs (a "nested function").
        # It can read use_turns from bfs.
        if use_turns:
            return (tile, t)
        return tile

    # The tree starts with only the root (where we stand now).
    tree = RouteTree(state_of(start, turn), start)
    queue = deque()                             # an empty FIFO queue
    queue.append((start, turn))                 # step 1: the start goes in first

    while queue:                                # an empty deque counts as False
        tile, t = queue.popleft()               # step 2: take the OLDEST item
        if t >= world.last_turn:
            continue                            # no turns left to move further
        for next_tile, action in world.neighbors(tile, t, done):   # step 3: every edge
            state = state_of(next_tile, t + 1)  # one move = one turn later
            if tree.contains(state):        # already seen
                continue                        # (an earlier route was as short or shorter)
            # NEW state: hang it on the tree under the tile we came from...
            tree.add(state, next_tile, state_of(tile, t), action)
            # ...and put it at the BACK of the queue to explore it later.
            queue.append((next_tile, t + 1))
    return tree                                 # every reachable tile + its route


# ------------------------------------------------------- OOP: Objective
class Objective:
    """One optional job.

    COMPOSITION: an Objective has-a map object (an Artifact or an Enemy) plus
    the tile where we stand and how many moves it takes to get there.
    """

    def __init__(self, thing, stand_at, walk_length):
        self.thing = thing                  # the Artifact or Enemy object
        self.stand_at = stand_at            # the tile where we stand to use it
        self.walk_length = walk_length      # moves needed to get to stand_at


# --------------------------------------------------------- OOP: Planner
class Planner:
    """Finds the best plan with DFS (and BFS for each walk)."""

    def __init__(self, world):
        self.world = world              # COMPOSITION: a Planner has a World
        self.steps = 0                  # how many times dfs() has been called
        # The best plan found so far (None = we have not found any plan yet).
        self.best_actions = None
        self.best_score = 0
        self.best_cost = 0

    def make_plan(self, state):
        """Return the best list of actions, or [] if there is no way to finish."""
        # Start the DFS from where the explorer stands right now, with
        # nothing done yet, no cost, no value and no actions.
        self.dfs(
            tile=state.agent_position,
            turn=state.turn,
            done=set(),                 # objects we already used in this plan
            cost=0,
            value=0,
            actions=[],
        )
        # "x or []" gives [] when x is None (no plan was found).
        return self.best_actions or []

    # ---------------------------------------------------------- DSA: DFS
    def dfs(self, tile, turn, done, cost, value, actions):
        """Depth-First Search with RECURSION and BACKTRACKING.

        At every step we have choices: leave now, or do one more objective.
        We go deep into one choice, then come back (backtrack) and try the next.

        The parameters describe "where we are" in the search:
            tile     where the explorer stands now (in this imagined plan)
            turn     the turn number at this point of the plan
            done     the set of objects already used (collected / defeated)
            cost     the cost so far (actions taken + enemy penalties)
            value    the points collected so far
            actions  the list of actions taken so far

        Example with two artifacts A and B. The calls form a SEARCH TREE:

            dfs(start, done={})                     -> try "exit now"
             |-- CHOOSE A: dfs(at A, done={A})      -> try "A, exit"
             |    '-- CHOOSE B: dfs(at B, {A,B})    -> try "A, B, exit"
             |        UN-CHOOSE B
             |   UN-CHOOSE A
             '-- CHOOSE B: dfs(at B, done={B})      -> try "B, exit"
                  '-- CHOOSE A: dfs(at A, {B,A})    -> try "B, A, exit"
                      UN-CHOOSE A
                 UN-CHOOSE B

        Every "try ... exit" is a complete plan. We keep the one with the best
        score. DFS goes DEEP first (A, then A-B) before it tries B.
        """
        # Count the calls; give up on deeper searching after MAX_STEPS.
        self.steps += 1
        if self.steps > MAX_STEPS:
            return
        world = self.world
        # BFS from the tile we stand on: the shortest walk to every tile,
        # with the enemies in `done` already defeated (their tiles are open).
        routes = bfs(world, tile, turn, done)

        # Choice 1: walk to the exit and leave. Remember it if it is the best so far.
        if routes.can_reach(world.exit):
            total_cost = cost + routes.distance_to(world.exit) + 1  # +1 for EXIT
            score = value - world.rate * total_cost
            if self.is_better(score, total_cost):
                # Build a NEW list: actions so far + walk to the exit + EXIT.
                # (Using "+" makes a copy. This matters, because `actions`
                # itself keeps changing while we backtrack.)
                self.best_actions = (actions + routes.actions_to(world.exit)
                                     + [WorldAction(WorldActionType.EXIT)])
                self.best_score = score
                self.best_cost = total_cost

        # Skip this branch if collecting everything left still cannot win.
        # (This is called PRUNING, or "branch and bound".) We imagine the best
        # possible future: every remaining artifact collected for FREE. If even
        # that dream cannot beat the best plan we already have, then no plan
        # below this point can either, so we stop here and save time.
        value_left = 0
        for thing in world.things:
            if thing not in done:
                value_left += thing.get_reward()    # POLYMORPHISM (enemy gives 0)
        best_possible = value + value_left - world.rate * cost
        if self.best_actions is not None and best_possible <= self.best_score:
            return                                  # prune: cut this branch off

        # Choice 2: do one objective, then search again from there.
        # BACKTRACKING pattern: CHOOSE -> EXPLORE -> UN-CHOOSE, for every option.
        for objective in self.find_objectives(routes, turn, done):
            thing = objective.thing                     # the Artifact or Enemy
            walk = routes.actions_to(objective.stand_at)  # shortest walk there (from BFS)
            size_before = len(actions)                  # remember the length to undo later

            # 1) CHOOSE: walk there and COLLECT / ENGAGE
            done.add(thing)                         # mark it as used
            actions.extend(walk)                    # add the walking moves
            actions.append(thing.get_action())      # POLYMORPHISM: COLLECT or ENGAGE

            # 2) EXPLORE: search deeper from the new tile (RECURSION)
            #    The walk takes len(walk) turns and the action takes 1 more turn.
            self.dfs(
                tile=objective.stand_at,
                turn=turn + len(walk) + 1,
                done=done,
                cost=cost + len(walk) + 1 + thing.get_cost(),   # + penalty if enemy
                value=value + thing.get_reward(),               # + points if artifact
                actions=actions,
            )

            # 3) UN-CHOOSE (BACKTRACK): undo step 1 before trying the next choice
            #    `done` and `actions` are SHARED by every dfs() call (they are
            #    the same objects), so we must put them back the way they were.
            done.remove(thing)                      # it is not used any more
            del actions[size_before:]               # delete everything we added

    def is_better(self, score, cost):
        # The first plan found is always "better" than having no plan.
        if self.best_actions is None:
            return True
        # A higher score wins.
        if score != self.best_score:
            return score > self.best_score
        # Same score: the cheaper (shorter) plan wins (tie-breaker).
        return cost < self.best_cost

    def find_objectives(self, routes, turn, done):
        """Objectives we can reach right now, nearest first."""
        world = self.world
        objectives = []

        # POLYMORPHISM: the same code works for Artifacts AND Enemies,
        # because both have get_action() and standing_spots().
        for thing in world.things:
            if thing in done:
                continue                    # already used in this plan
            if thing.get_action().action_type not in world.allowed:
                continue                    # this level forbids COLLECT / ENGAGE
            # Of the tiles where we could stand, take the nearest one BFS reached.
            stand_at = self.closest_spot(routes, thing.standing_spots())
            if stand_at is None:
                continue                    # we cannot get there at all

            # Keep it only if it fits in the turn limit and is safe from patrols.
            walk_length = routes.distance_to(stand_at)
            arrival = turn + walk_length            # the turn we arrive there
            if arrival + 1 > world.last_turn:       # +1 for the COLLECT / ENGAGE
                continue                            # not enough time left
            if stand_at in world.patrol_tiles(arrival + 1):
                continue                            # a patrol would walk onto us
            # COMPOSITION: wrap the thing, the tile and the distance together.
            objectives.append(Objective(thing, stand_at, walk_length))

        # Try the nearest objectives first. Good plans are found early, which
        # makes the pruning in dfs() cut away more branches.
        # (lambda = a tiny one-line function: "sort by walk_length")
        objectives.sort(key=lambda objective: objective.walk_length)
        return objectives

    def closest_spot(self, routes, spots):
        """The reachable tile from `spots` that is closest to us (or None)."""
        # A simple "find the minimum" loop.
        best = None
        for spot in spots:
            if not routes.can_reach(spot):
                continue                    # a wall, off the map, or unreachable
            if best is None or routes.distance_to(spot) < routes.distance_to(best):
                best = spot                 # nearer than the best so far
        return best


# ------------------------------------------------------- OOP: the controller
class AgentController:
    """Makes a plan once, then plays it one action per turn."""

    def __init__(self):
        self.plan = []          # COMPOSITION: the controller has a plan

    # The workbench calls this once per turn and expects ONE WorldAction back.
    def choose_action(self, state, agent_id):
        # Make a new plan when we have none left.
        if not self.plan:                       # an empty list counts as False
            planner = Planner(World(state))     # COMPOSITION: build the helpers
            self.plan = planner.make_plan(state)

        if self.plan:
            return self.plan.pop(0)             # take (and remove) the next action

        # No way to finish: wait if we may.
        if WorldActionType.WAIT in state.allowed_actions:
            return WorldAction.wait()
        raise ValueError("No route or valid action is available.")
