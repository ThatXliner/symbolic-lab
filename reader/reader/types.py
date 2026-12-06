from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, eq=False)
class WorldInfo:
    """What a reader may know about a world: built by logicalmachine.worldinfo."""
    predicates: tuple[dict, ...]
    domains: dict[str, list[str]]
    atoms: tuple[str, ...]
    describe: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_dict(cls, d: dict) -> "WorldInfo":
        return cls(tuple(d["predicates"]), dict(d["domains"]), tuple(d["atoms"]),
                   tuple(tuple(x) for x in d.get("describe", ())))


@dataclass
class Context:
    info: WorldInfo
    world: object | None = None


@dataclass
class Reading:
    """Zero readings means "I can't read that"; two means genuinely ambiguous."""
    readings: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    closest: list[str] = field(default_factory=list)
