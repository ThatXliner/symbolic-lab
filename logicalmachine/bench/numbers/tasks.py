"""Track B tasks: real recorded outcomes turned into rows of observable atoms.

A task is a world structure with named number slots, the questions asked of
it, and a table of rows in which every atom the questions mention was
observed. Methods fill the slots; the scorer asks the questions and compares
the answers with what happened in held-out later years.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = json.loads((HERE / "splits.json").read_text())

Row = dict[str, bool]


@dataclass(frozen=True)
class Task:
    name: str
    place: str
    slots: dict[str, tuple[str, tuple[tuple[str, bool], ...]]]
    template: str
    questions: tuple[str, ...]
    train: tuple[Row, ...]
    held_out: tuple[Row, ...]

    def world(self, numbers: dict[str, str]) -> str:
        """The world text with each slot replaced by a number or annotation, such as `0.3` or `t(0.5)`."""
        return self.template.format(**numbers)


# Each slot: the head it sets, and the body literals under which it applies.
RAIN_SLOTS = {
    "p_winter": ("winter", ()),
    "p_ry_w": ("rain_yesterday", (("winter", True),)),
    "p_ry_nw": ("rain_yesterday", (("winter", False),)),
    "p_r_w_ry": ("rain", (("winter", True), ("rain_yesterday", True))),
    "p_r_w_nry": ("rain", (("winter", True), ("rain_yesterday", False))),
    "p_r_nw_ry": ("rain", (("winter", False), ("rain_yesterday", True))),
    "p_r_nw_nry": ("rain", (("winter", False), ("rain_yesterday", False))),
}
RAIN_TEMPLATE = """\
{p_winter}::winter.
{p_ry_w}::rain_yesterday :- winter.
{p_ry_nw}::rain_yesterday :- \\+ winter.
{p_r_w_ry}::rain :- winter, rain_yesterday.
{p_r_w_nry}::rain :- winter, \\+ rain_yesterday.
{p_r_nw_ry}::rain :- \\+ winter, rain_yesterday.
{p_r_nw_nry}::rain :- \\+ winter, \\+ rain_yesterday.
"""
RAIN_QUESTIONS = (
    "P(rain)",
    "P(rain | rain_yesterday)",
    "P(rain | not rain_yesterday)",
    "P(rain | winter)",
    "P(rain | not winter)",
    "P(rain | winter, rain_yesterday)",
    "P(rain | not winter, not rain_yesterday)",
    "P(rain_yesterday | rain)",
    "P(winter | rain)",
)
RAIN_DAY = 3  # tenths of a millimetre: the 0.01 inch threshold NOAA counts as a precipitation day


def rain_task(station: str) -> Task:
    path = HERE / "data" / "ghcn" / f"{station}.csv"
    lines = path.read_text().splitlines()
    place = next(line for line in lines if line.startswith("# source:")).split("(", 1)[1].split(")", 1)[0]
    days = [(r["date"], r["prcp"]) for r in csv.DictReader(line for line in lines if not line.startswith("#"))]
    rows: dict[bool, list[Row]] = {True: [], False: []}
    for (prev_date, prev), (date, today) in zip(days, days[1:]):
        if not prev or not today or not _consecutive(prev_date, date):
            continue
        row = {"winter": date[5:7] in ("12", "01", "02"), "rain_yesterday": int(prev) >= RAIN_DAY,
               "rain": int(today) >= RAIN_DAY}
        rows[int(date[:4]) <= SPLITS["train_last_year"]].append(row)
    return Task(f"rain/{station}", place, RAIN_SLOTS, RAIN_TEMPLATE, RAIN_QUESTIONS,
                tuple(rows[True]), tuple(rows[False]))


def _consecutive(a: str, b: str) -> bool:
    from datetime import date
    return (date.fromisoformat(b) - date.fromisoformat(a)).days == 1


def tasks(split: str) -> list[Task]:
    return [rain_task(s) for s in SPLITS["rain"][split]]
