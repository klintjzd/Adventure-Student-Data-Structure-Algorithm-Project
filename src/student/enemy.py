"""Enemy: a static blocker on the map. The explorer can ENGAGE (fight) it.

OOP lessons in this file:
    INHERITANCE    Enemy -> MapObject -> Entity (multilevel). The parent
                   classes live in character.py. Artifact is Enemy's "sibling"
                   (both are children of MapObject = hierarchical inheritance).
    ENCAPSULATION  the penalty is private (self.__encounter_penalty), read-only.
    POLYMORPHISM   Enemy writes its own get_action, standing_spots,
                   get_reward, get_cost and describe (same names as Artifact,
                   different answers).

Game rules that shape this class:
    - An enemy's tile is BLOCKED: the explorer cannot walk onto it.
    - To fight it, the explorer stands on a tile NEXT TO it and sends ENGAGE.
    - Fighting earns no points but adds the encounter penalty to the cost.
    - After it is defeated, its tile is free to walk through.
"""
from src.api import Position, WorldAction, WorldActionType
from src.student.character import MapObject   # parent class (see character.py)


class Enemy(MapObject):                       # "(MapObject)" = inherits from MapObject
    """A static blocker on the map.

    INHERITANCE: Enemy is-a MapObject, and a MapObject is-an Entity.
    Both parent classes are written in character.py.
    """

    # The workbench requires this exact constructor: Enemy(enemy_id, position, encounter_penalty).
    def __init__(
        self,
        enemy_id: str,
        position: Position,
        encounter_penalty: int,
    ) -> None:
        # INHERITANCE: the parent classes store the id and the position.
        super().__init__(enemy_id, position)
        # ENCAPSULATION: private to Enemy (renamed _Enemy__encounter_penalty).
        self.__encounter_penalty = encounter_penalty

    @classmethod
    def from_definition(cls, definition):
        """Class method (another way to construct): build an Enemy from the
        EnemyDefinition inside a snapshot."""
        # cls is the class itself, so cls(...) is the same as Enemy(...).
        # Used in controller.py:   Enemy.from_definition(definition)
        return cls(definition.enemy_id, definition.position, definition.encounter_penalty)

    # Read-only properties that the workbench needs (no setters = encapsulation)
    @property
    def enemy_id(self) -> str:
        return self.get_id()                # the id is kept by Entity; ask its getter

    @property
    def encounter_penalty(self) -> int:
        return self.__encounter_penalty

    # POLYMORPHISM: Enemy's own answers to the abstract methods of MapObject

    def get_action(self) -> WorldAction:
        # The action that "uses" an enemy is ENGAGE (fight), aimed at this enemy.
        return WorldAction(WorldActionType.ENGAGE, target_id=self.enemy_id)

    def standing_spots(self):
        """We fight from a tile NEXT TO the enemy (north, south, west, east)."""
        # The four tiles around the enemy, in the same order as MOVES in
        # controller.py (north, south, west, east):
        #
        #                  (row-1, col)
        #     (row, col-1)    ENEMY     (row, col+1)
        #                  (row+1, col)
        #
        # Some of them may be walls or outside the map. That is fine: the
        # planner (closest_spot in controller.py) only keeps the ones that BFS
        # can actually reach, and picks the nearest.
        row = self.position.row
        column = self.position.column
        return [
            Position(row - 1, column),      # north: one row up
            Position(row + 1, column),      # south: one row down
            Position(row, column - 1),      # west: one column left
            Position(row, column + 1),      # east: one column right
        ]

    def get_reward(self):
        return 0                        # fighting gives no points

    def get_cost(self):
        # Fighting adds the penalty to the plan's cost. The planner compares:
        # "fight it (penalty)" vs "walk around it (extra moves)" and keeps the
        # cheaper plan.
        return self.encounter_penalty

    def describe(self):
        # Used by print(enemy) through Entity.__str__ (polymorphism).
        return f"Enemy '{self.enemy_id}' with penalty {self.encounter_penalty} at {self.position}"
