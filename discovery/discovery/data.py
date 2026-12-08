"""Tables of measurements whose columns carry units and precision.

A data file is CSV with `#` header lines:

    # source: where the numbers come from
    # units: a=AU, T=day, e=1
    # label: body
    # group: primary
    body,primary,a,T,e
    Mercury,Sun,0.3871,87.97,0.2056

Every cell's precision is half a unit in its last written digit, so `0.3871`
means 0.3871 ± 0.00005, unless a `# precision: a=0.5%` line states a relative
uncertainty for the column instead. Values are converted to SI.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .units import CURRENT, LENGTH, MASS, ONE, TIME, Dim

DATA_DIR = Path(__file__).parent / "data"

UNITS: dict[str, tuple[Dim, float]] = {
    "1": (ONE, 1.0),
    "m": (LENGTH, 1.0),
    "km": (LENGTH, 1e3),
    "AU": (LENGTH, 1.495978707e11),
    "s": (TIME, 1.0),
    "day": (TIME, 86400.0),
    "year": (TIME, 365.25 * 86400.0),
    "cm": (LENGTH, 1e-2),
    "mm": (LENGTH, 1e-3),
    "min": (TIME, 60.0),
    "hour": (TIME, 3600.0),
    "kg": (MASS, 1.0),
    "g": (MASS, 1e-3),
    "litre": (LENGTH ** 3, 1e-3),
    "m3": (LENGTH ** 3, 1.0),
    "Hz": (TIME ** -1, 1.0),
    "N": (MASS * LENGTH / TIME ** 2, 1.0),
    "Pa": (MASS / LENGTH / TIME ** 2, 1.0),
    "kPa": (MASS / LENGTH / TIME ** 2, 1e3),
    "J": (MASS * LENGTH ** 2 / TIME ** 2, 1.0),
    "W": (MASS * LENGTH ** 2 / TIME ** 3, 1.0),
    "A": (CURRENT, 1.0),
    "V": (MASS * LENGTH ** 2 / TIME ** 3 / CURRENT, 1.0),
    "ohm": (MASS * LENGTH ** 2 / TIME ** 3 / CURRENT ** 2, 1.0),
}


@dataclass
class Column:
    name: str
    dim: Dim
    values: list[float]
    precision: list[float]


@dataclass
class Dataset:
    name: str
    columns: dict[str, Column]
    labels: list[str]
    groups: list[str] | None = None
    source: str = ""
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, rows: list[int]) -> "Dataset":
        cols = {
            n: Column(c.name, c.dim, [c.values[i] for i in rows], [c.precision[i] for i in rows])
            for n, c in self.columns.items()
        }
        groups = None if self.groups is None else [self.groups[i] for i in rows]
        return Dataset(self.name, cols, [self.labels[i] for i in rows], groups, self.source)

    def concat(self, other: "Dataset", name: str) -> "Dataset":
        shared = [n for n in self.columns if n in other.columns]
        cols = {}
        for n in shared:
            a, b = self.columns[n], other.columns[n]
            if a.dim != b.dim:
                raise ValueError(f"column {n} has unit {a.dim} in one table and {b.dim} in the other")
            cols[n] = Column(n, a.dim, a.values + b.values, a.precision + b.precision)
        groups = (self.groups or [self.name] * len(self)) + (other.groups or [other.name] * len(other))
        return Dataset(name, cols, self.labels + other.labels, groups, f"{self.source}; {other.source}")


def _precision(text: str) -> float:
    text = text.strip().lower()
    mantissa, _, exp = text.partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals) * 10.0 ** int(exp or 0)


def load(name: str | Path) -> Dataset:
    path = Path(name)
    if not path.exists():
        path = DATA_DIR / f"{name}.csv"
    return parse(path.read_text(), path.stem)


def parse(text: str, name: str = "table") -> Dataset:
    """Read a table in the format above from a string."""
    meta: dict[str, str] = {}
    lines = []
    for raw in text.splitlines():
        if raw.startswith("#"):
            key, _, val = raw[1:].partition(":")
            meta[key.strip()] = val.strip()
        elif raw.strip():
            lines.append(raw)
    units = {k.strip(): v.strip() for k, v in (part.split("=") for part in meta.get("units", "").split(",") if part.strip())}
    if not units:
        raise ValueError("the table needs a `# units:` line, such as `# units: a=AU, T=day`")
    unknown = sorted(set(units.values()) - set(UNITS))
    if unknown:
        raise ValueError(f"unknown unit(s) {', '.join(unknown)}; known: {', '.join(UNITS)}")
    stated = {k.strip(): float(v.strip().rstrip("%")) / 100
              for k, v in (part.strip().split("=") for part in meta.get("precision", "").split(",") if part.strip())}
    reader = csv.DictReader(lines)
    rows = list(reader)
    missing = sorted(set(units) - set(reader.fieldnames or ()))
    if missing:
        raise ValueError(f"`# units:` names column(s) {', '.join(missing)}, which the table does not have")
    label = meta.get("label", reader.fieldnames[0])
    group = meta.get("group")
    columns = {}
    for col, unit in units.items():
        dim, scale = UNITS[unit]
        columns[col] = Column(
            col, dim,
            [float(r[col]) * scale for r in rows],
            [abs(float(r[col])) * stated[col] * scale if col in stated else _precision(r[col]) * scale for r in rows],
        )
    return Dataset(
        name=name,
        columns=columns,
        labels=[r[label] for r in rows],
        groups=[r[group] for r in rows] if group else None,
        source=meta.get("source", ""),
    )
