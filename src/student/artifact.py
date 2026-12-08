from src.api import Position, WorldAction, WorldActionType


class Artifact:

    def __init__(
        self,
        artifact_id: str,
        position: Position,
        value: int,
    ) -> None:
        self._artifact_id = artifact_id
        self._position = position
        self._value = value

    @classmethod
    def from_definition(cls, definition):
        """Build an Artifact from the ArtifactDefinition inside a snapshot."""
        return cls(definition.artifact_id, definition.position, definition.value)

    @property
    def artifact_id(self) -> str:
        return self._artifact_id

    @property
    def position(self) -> Position:
        return self._position

    @property
    def value(self) -> int:
        return self._value

    def collect_action(self) -> WorldAction:
        """The action that collects this artifact."""
        return WorldAction(WorldActionType.COLLECT, target_id=self._artifact_id)
