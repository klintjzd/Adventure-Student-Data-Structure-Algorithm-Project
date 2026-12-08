from src.api import Position, WorldAction, WorldActionType


class Enemy:

    def __init__(
        self,
        enemy_id: str,
        position: Position,
        encounter_penalty: int,
    ) -> None:
        self._enemy_id = enemy_id
        self._position = position
        self._encounter_penalty = encounter_penalty

    @classmethod
    def from_definition(cls, definition):
        """Build an Enemy from the EnemyDefinition inside a snapshot."""
        return cls(definition.enemy_id, definition.position, definition.encounter_penalty)

    @property
    def enemy_id(self) -> str:
        return self._enemy_id

    @property
    def position(self) -> Position:
        return self._position

    @property
    def encounter_penalty(self) -> int:
        return self._encounter_penalty

    def engage_action(self) -> WorldAction:
        """The action that fights this enemy (must be next to it)."""
        return WorldAction(WorldActionType.ENGAGE, target_id=self._enemy_id)
