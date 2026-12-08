"""Fetch daily rain and high temperature for the benchmark's weather stations.

NOAA GHCN-Daily is public domain. Each station's file keeps the date, the
day's precipitation in tenths of a millimetre, and the day's high in tenths of
a degree Celsius, for 1991-2024. Rerunning rebuilds the same files.

    python3 bench/numbers/fetch_ghcn.py
"""

from __future__ import annotations

import csv
import io
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "ghcn"
URL = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/{}.csv"
FIRST, LAST = 1991, 2024

STATIONS = {
    "USW00023272": "San Francisco downtown",
    "USW00024233": "Seattle-Tacoma airport",
    "USW00023183": "Phoenix Sky Harbor airport",
    "USW00012839": "Miami airport",
    "USW00094846": "Chicago O'Hare airport",
    "USW00094728": "New York Central Park",
    "USW00003017": "Denver airport",
    "USW00014739": "Boston Logan airport",
    "USW00012960": "Houston Bush airport",
    "USW00023174": "Los Angeles airport",
    "USW00013874": "Atlanta airport",
    "USW00014922": "Minneapolis-St Paul airport",
    "USW00024229": "Portland, Oregon airport",
    "USW00023169": "Las Vegas airport",
    "USW00012916": "New Orleans airport",
}


def fetch(station: str, name: str) -> int:
    with urllib.request.urlopen(URL.format(station), timeout=120) as r:
        rows = csv.DictReader(io.TextIOWrapper(r, encoding="utf-8"))
        kept = [(row["DATE"], row["PRCP"].strip(), row["TMAX"].strip() if "TMAX" in row else "")
                for row in rows if FIRST <= int(row["DATE"][:4]) <= LAST]
    with (OUT / f"{station}.csv").open("w") as f:
        f.write(f"# source: NOAA GHCN-Daily, station {station} ({name}), {URL.format(station)}\n")
        f.write("# licence: public domain (US government work)\n")
        f.write("# units: prcp in tenths of mm, tmax in tenths of degrees C; blank means not recorded\n")
        f.write("date,prcp,tmax\n")
        for d, p, t in kept:
            f.write(f"{d},{p},{t}\n")
    return len(kept)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for station, name in STATIONS.items():
        print(station, name, fetch(station, name), "days")
