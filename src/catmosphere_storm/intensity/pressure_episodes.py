"""Identify contiguous, open-ocean TS-strength stretches of an existing storm track.

This is a *training-data* segmentation, not a cyclone genesis/track segmentation.
Indices refer to the original full interpolated track. Consecutive pressure
regression rows require three consecutive eligible points within the same run.
"""

from __future__ import annotations
import numpy as np
from src.catmosphere_storm.geospatial.geography import is_land
from src.catmosphere_storm.common.siena_utils import TS_THRESHOLD_MS


def identify_pressure_episodes(
    lat,
    lon,
    wind_ms,
    pressure_hpa,
    time_days,
    *,
    nature=None,
    threshold_ms=TS_THRESHOLD_MS,
    interval_days=0.125,
    tolerance_days=0.002,
    min_points=3,
):
    """Return (on_land, eligible_point, episode_id, eligible_row).

    `episode_id` is local to the parent storm; -1 means not part of an
    eligible oceanic TS episode of length >= min_points. The row flag is
    indexed by the *central* point of the triple (j-1, j, j+1).
    Only successfully collocated finite coordinates are classified using
    OSM. Unresolvable coordinates are excluded, never guessed to be ocean.
    """
    lat, lon, wind_ms, pressure_hpa, time_days = [
        np.asarray(v, dtype=float) for v in (lat, lon, wind_ms, pressure_hpa, time_days)
    ]
    if any(v.ndim != 1 for v in (lat, lon, wind_ms, pressure_hpa, time_days)):
        raise ValueError("Pressure episode inputs must be 1D")
    n = len(lat)
    if any(len(v) != n for v in (lon, wind_ms, pressure_hpa, time_days)):
        raise ValueError("Pressure episode arrays must have equal length")

    valid_pos = np.isfinite(lat) & np.isfinite(lon) & (lat >= -90) & (lat <= 90)
    on_land = np.zeros(n, dtype=bool)
    if valid_pos.any():
        on_land[valid_pos] = is_land(lat[valid_pos], lon[valid_pos])
    good = (
        valid_pos
        & ~on_land
        & np.isfinite(wind_ms)
        & (wind_ms >= threshold_ms)
        & np.isfinite(pressure_hpa)
        & (pressure_hpa > 0)
        & np.isfinite(time_days)
    )
    if nature is not None:
        nature = np.asarray(nature).astype("U")

        if len(nature) != n:
            raise ValueError("Invalid nature array length")

        good &= nature == "TS"
    raw_ids = np.full(n, -1, dtype=np.int32)
    run = -1
    for i in range(n):
        if not good[i]:
            continue
        if (
            i == 0
            or not good[i - 1]
            or not np.isclose(
                time_days[i] - time_days[i - 1],
                interval_days,
                rtol=0.0,
                atol=tolerance_days,
            )
        ):
            run += 1
        raw_ids[i] = run

    ids = np.full(n, -1, dtype=np.int32)
    new_id = 0
    for k in range(run + 1):
        members = np.flatnonzero(raw_ids == k)
        if len(members) >= min_points:
            ids[members] = new_id
            new_id += 1

    eligible_row = np.zeros(n, dtype=bool)
    if n >= 3:
        eligible_row[1:-1] = (
            (ids[1:-1] >= 0) & (ids[:-2] == ids[1:-1]) & (ids[2:] == ids[1:-1])
        )
    return on_land, good, ids, eligible_row
