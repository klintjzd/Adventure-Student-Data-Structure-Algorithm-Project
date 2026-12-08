"""Artifact: a reward on the map that the explorer COLLECTS for points.

OOP lessons in this file:
    INHERITANCE    Artifact -> MapObject -> Entity (multilevel). The parent
                   classes live in character.py.
    ENCAPSULATION  the value is private (self.__value) and read-only.
    POLYMORPHISM   Artifact writes its own get_action, standing_spots,
                   get_reward, get_cost and describe. Enemy (enemy.py) has the
                   same method names with different answers.

Who uses this class:
    - controller.py: World turns every artifact in the snapshot into an
      Artifact object with Artifact.from_definition(...).
    - level_generator.py: creates new Artifact(...) objects for a new level.
"""
# Position        -> a (row, column) tile, from the workbench API
# WorldAction     -> one action the explorer can send (move, collect, ...)
# WorldActionType -> the list of action names (COLLECT, ENGAGE, MOVE_NORTH, ...)
from src.api import Position, WorldAction, WorldActionType
from src.student.character import MapObject   # parent class (see character.py)


class Artifact(MapObject):                    # "(MapObject)" = inherits from MapObject
    """A reward on the map.

    INHERITANCE: Artifact is-a MapObject, and a MapObject is-an Entity.
    Both parent classes are written in character.py.
    """

    # The workbench requires this exact constructor: Artifact(artifact_id, position, value).
    def __init__(
        self,
        artifact_id: str,
        position: Position,
        value: int,
    ) -> None:
        # INHERITANCE: MapObject.__init__ stores the position, and it calls
        # Entity.__init__, which stores the id. We do not repeat that code here.
        super().__init__(artifact_id, position)
        # ENCAPSULATION: only Artifact has a value, so only Artifact stores it.
        # Python renames it to _Artifact__value, so it is private to this class.
        self.__value = value

    @classmethod
    def from_definition(cls, definition):
        """Class method (another way to construct): build an Artifact from the
        ArtifactDefinition inside a snapshot."""
        # A @classmethod gets the CLASS itself as its first argument (cls),
        # not an object (self). So cls(...) here means the same as Artifact(...).
        # It is a second, handy constructor: the snapshot gives us an
        # ArtifactDefinition, and we copy its three fields into a new Artifact.
        # Used in controller.py:   Artifact.from_definition(definition)
        return cls(definition.artifact_id, definition.position, definition.value)

    # Read-only properties that the workbench needs (no setters = encapsulation)
    @property
    def artifact_id(self) -> str:
        return self.get_id()                # the id is kept by Entity; ask its getter

    @property
    def value(self) -> int:
        return self.__value                 # read-only: there is no value setter

    # POLYMORPHISM: Artifact's own answers to the abstract methods of MapObject.
    # The planner in controller.py calls these without knowing the class.

    def get_action(self) -> WorldAction:
        # The action that "uses" an artifact is COLLECT, aimed at this artifact.
        # target_id tells the workbench WHICH artifact we mean.
        return WorldAction(WorldActionType.COLLECT, target_id=self.artifact_id)

    def standing_spots(self):
        # To collect, the explorer must stand ON the artifact's own tile.
        # (A list with one tile; Enemy returns four tiles instead.)
        return [self.position]

    def get_reward(self):
        return self.value               # collecting gives points

    def get_cost(self):
        return 0                        # collecting has no penalty

    def describe(self):
        # Used by print(artifact) through Entity.__str__ (polymorphism).
        return f"Artifact '{self.artifact_id}' worth {self.value} points at {self.position}"
