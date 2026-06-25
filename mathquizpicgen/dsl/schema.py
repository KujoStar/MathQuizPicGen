from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class DslEntity:
    id: str
    kind: str
    attrs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DslEntity":
        return cls(
            id=str(payload.get("id", "")),
            kind=str(payload.get("kind", "")),
            attrs=dict(payload.get("attrs", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "attrs": self.attrs}


@dataclass(slots=True)
class DslMeasurement:
    kind: str
    target: str
    value: Any = None
    unit: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DslMeasurement":
        return cls(
            kind=str(payload.get("kind", "")),
            target=str(payload.get("target", "")),
            value=payload.get("value"),
            unit=str(payload.get("unit", "")),
            attrs=dict(payload.get("attrs", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "value": self.value,
            "unit": self.unit,
            "attrs": self.attrs,
        }


@dataclass(slots=True)
class DslOperation:
    kind: str
    target: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DslOperation":
        return cls(
            kind=str(payload.get("kind", "")),
            target=str(payload.get("target", "")),
            params=dict(payload.get("params", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "target": self.target, "params": self.params}


@dataclass(slots=True)
class DslDiagram:
    intent: str
    entities: list[DslEntity] = field(default_factory=list)
    measurements: list[DslMeasurement] = field(default_factory=list)
    operations: list[DslOperation] = field(default_factory=list)
    display: list[str] = field(default_factory=list)
    source: str = "local"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DslDiagram":
        entities = [
            DslEntity.from_dict(item)
            for item in payload.get("entities", [])
            if isinstance(item, dict)
        ]
        operations = [
            DslOperation.from_dict(item)
            for item in payload.get("operations", [])
            if isinstance(item, dict)
        ]
        measurements = [
            DslMeasurement.from_dict(item)
            for item in payload.get("measurements", [])
            if isinstance(item, dict)
        ]
        display = [str(item) for item in payload.get("display", [])]
        return cls(
            intent=str(payload.get("intent", "")),
            entities=entities,
            measurements=measurements,
            operations=operations,
            display=display,
            source=str(payload.get("source", "local")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "source": self.source,
            "entities": [entity.to_dict() for entity in self.entities],
            "measurements": [measurement.to_dict() for measurement in self.measurements],
            "operations": [operation.to_dict() for operation in self.operations],
            "display": self.display,
        }

    def entity(self, entity_id: str) -> DslEntity | None:
        for entity in self.entities:
            if entity.id == entity_id:
                return entity
        return None
