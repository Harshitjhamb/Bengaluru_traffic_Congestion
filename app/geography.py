"""Coarse incident coverage and optional, independently provided station sites."""

from pathlib import Path

import numpy as np
import pandas as pd

# A demo envelope, not an administrative boundary. Also require nearby history.
SOUTH, NORTH, WEST, EAST = 12.80, 13.27, 77.30, 77.78
GRID = 200  # 0.005 degrees per cell, about 550 m in Bengaluru
MIN_COUNT = 5
COVERAGE_KM = 2.0
MISSING = {"", "none", "nan", "unknown", "no police station", "null", "n/a", "<na>"}
XY = ["latitude", "longitude"]


def haversine_km(lat1, lon1, lat2, lon2):
    a = (
        np.sin(np.radians(lat2 - lat1) / 2) ** 2
        + np.cos(np.radians(lat1))
        * np.cos(np.radians(lat2))
        * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    )
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def in_bounds(lat, lon):
    return (lat >= SOUTH) & (lat <= NORTH) & (lon >= WEST) & (lon <= EAST)


def common_label(series):
    clean = series.dropna().astype(str).str.strip()
    counts = clean[~clean.str.lower().isin(MISSING)].value_counts()
    if counts.empty or counts.iloc[0] < MIN_COUNT or counts.iloc[0] * 2 <= len(series):
        return None
    return str(counts.index[0])


def summarize_cells(frame):
    # Keep no addresses, exact GPS pairs, incident IDs or small-group labels.
    frame = frame[in_bounds(frame.latitude, frame.longitude)]
    keys = (frame[XY] * GRID).round().astype(int)
    cells = []
    for (y, x), rows in frame.groupby([keys.latitude, keys.longitude]):
        if len(rows) >= MIN_COUNT:
            cells.append(
                [
                    int(y),
                    int(x),
                    common_label(rows.police_station),
                    common_label(rows.corridor),
                ]
            )
    return cells


def lookup(cells, lat, lon):
    if not in_bounds(lat, lon) or not cells:
        raise ValueError("Enter a location inside the Bengaluru demo area.")
    coords = np.array([row[:2] for row in cells], dtype=float) / GRID
    distances = haversine_km(lat, lon, coords[:, 0], coords[:, 1])
    nearby = np.flatnonzero(distances <= COVERAGE_KM)
    if not len(nearby):
        raise ValueError("Too little historical coverage here. Try a nearby hotspot.")
    order = nearby[np.argsort(distances[nearby])]

    def closest_label(column):
        return next((cells[i][column] for i in order if cells[i][column]), None)

    return closest_label(2), closest_label(3)


def read_stations(path: Path):
    """Only operator-supplied station sites can support a distance claim."""
    if not path.exists():
        return None
    sites = pd.read_csv(path, usecols=["police_station", *XY])
    sites[XY] = sites[XY].apply(pd.to_numeric, errors="coerce")
    names = sites.police_station.astype("string").str.strip()
    if (
        sites.empty
        or sites.isna().any().any()
        or names.str.lower().isin(MISSING).any()
        or not in_bounds(sites.latitude, sites.longitude).all()
    ):
        raise ValueError("Check the names and coordinates in the station directory.")
    sites["police_station"] = names
    return sites


def station_hint(lat, lon, historical, sites):
    if sites is None:
        if historical:
            return historical, "Historical area match. Confirm jurisdiction.", None
        return "Unassigned", "No reliable local station match.", None
    d = haversine_km(lat, lon, sites.latitude.to_numpy(), sites.longitude.to_numpy())
    i = int(np.argmin(d))
    km = round(float(d[i]), 2)
    return (
        str(sites.iloc[i].police_station),
        f"{km:.2f} km straight-line to listed site",
        km,
    )
