"""Read STORM/CATMOSPHERE output and convert to CLIMADA TCTracks.

Accepted numeric TXT schemas: legacy 13 columns, 15 columns with environmental
pressure, and 20 columns with climate-scenario provenance. New 16/21-column
files append the is_et flag.  Where present,
``<filename>.columns.json`` must match the column count and base-field order.
"""

from pathlib import Path
import datetime as dt
import json

import numpy as np
import pandas as pd
import xarray as xr
from climada.hazard import TCTracks
from climada.util import ureg

STORM_1MIN_WIND_FACTOR = 0.88

# Internal column names, in physical TXT order, not alphabetical order.
STORM_BASE_COLUMNS = [
    "year",
    "time_start",
    "tc_num",
    "time_delta",
    "basin",
    "lat",
    "lon",
    "pres",
    "wind",
    "rmw",
    "category",
    "landfall",
    "dist_to_land",
]
STORM_EXTRA_COLUMNS = ["pressure_env", "ref_year"]
STORM_SCENARIO_COLUMNS = [
    "global_scenario_id",
    "historical_environment_season",
    "forecast_base_year",
    "ensemble_member",
    "future_historical_season",
]
STORM_COLUMNS_13 = STORM_BASE_COLUMNS
STORM_COLUMNS_15 = STORM_COLUMNS_13 + STORM_EXTRA_COLUMNS
STORM_COLUMNS_20 = STORM_COLUMNS_15 + STORM_SCENARIO_COLUMNS

# This is the generator's authoritative sidecar schema (not Pandas column names).
_GENERATOR_COLUMNS = [
    "synthetic_year_local",
    "genesis_month",
    "storm_number",
    "track_step",
    "basin_index",
    "latitude",
    "longitude",
    "pressure_hpa",
    "wind_ms",
    "rmax",
    "category",
    "landfall_flag",
    "distance_to_coast",
    "penv_hpa",
    "environment_month_source_year",
    "global_scenario_id",
    "historical_environment_season",
    "forecast_base_year",
    "ensemble_member",
    "future_historical_season",
]


def _n_columns(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return len(line.split(","))
    raise ValueError(f"Empty STORM TXT file: {path}")


def read_storm_table(path: str | Path) -> pd.DataFrame:
    """Strictly load 13/15/20-column legacy and 16/21-column ET-aware TXT.

    Raises for unknown or mismatched layouts rather than allowing Pandas to
    silently move leftmost columns into a MultiIndex.
    """
    path = Path(path)
    width = _n_columns(path)
    schemas = {
        13: STORM_COLUMNS_13,
        15: STORM_COLUMNS_15,
        20: STORM_COLUMNS_20,
        16: STORM_COLUMNS_15 + ["is_et"],
        21: STORM_COLUMNS_20 + ["is_et"],
    }
    if width not in schemas:
        raise ValueError(
            f"{path.name}: {width} columns; expected 13, 15, 16, 20 or 21. "
            "Inspect the TXT and its .columns.json sidecar."
        )

    sidecar = Path(str(path) + ".columns.json")
    if sidecar.exists():
        with sidecar.open(encoding="utf-8") as f:
            provided_schema = json.load(f)
        if len(provided_schema) != width:
            raise ValueError(
                f"{path.name}: {width} TXT columns but "
                f"{len(provided_schema)} sidecar entries"
            )
        expected_schema = {
            20: _GENERATOR_COLUMNS,
            16: _GENERATOR_COLUMNS[:15] + ["is_et"],
            21: _GENERATOR_COLUMNS + ["is_et"],
        }.get(width)
        if expected_schema is not None and provided_schema != expected_schema:
            raise ValueError(
                f"{sidecar.name}: unrecognized column ordering. "
                "Update the reader instead of silently shifting columns."
            )

    # index_col=False prevents implicit index reconstruction; exact width is
    # checked above, and all values should be numeric from np.savetxt.
    df = pd.read_csv(path, header=None, names=schemas[width], index_col=False)
    if len(df.columns) != width:
        raise ValueError(f"Invalid or inconsistent STORM file: {path}")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if width == 20 and df.isna().any().any():
        raise ValueError(f"Invalid or inconsistent STORM file: {path}")
    if "is_et" in df:
        if not df["is_et"].isin([0, 1]).all():
            raise ValueError("Invalid ET flag")
        et = df["is_et"] == 1
        if df.loc[~et].isna().any().any():
            raise ValueError("Missing values in tropical rows")
        if not df.loc[et, ["pres", "wind", "rmw"]].isna().all().all():
            raise ValueError("ET endpoints must not contain simulated intensity/size")
        groups = df.groupby(["year", "tc_num"], sort=False)
        last_step = groups["time_delta"].transform("max")
        if (et & (df["time_delta"] != last_step)).any() or groups["is_et"].sum().gt(
            1
        ).any():
            raise ValueError("ET marker must be the unique final fix of its storm")
    return df


def from_simulations_storm_mod(path, years=None) -> TCTracks:
    """Create tropical CLIMADA tracks, excluding terminal ET marker rows.

    Years are synthetic scenario labels, not actual historical years. For
    forecast output, the 20-column metadata is retained on each track.
    Wind is converted from model 10-minute m/s to 1-minute knots.
    """
    basins = ["EP", "NA", "NI", "SI", "SP", "WP"]
    tracks_df = read_storm_table(path)
    if "is_et" in tracks_df:
        tracks_df = tracks_df.loc[tracks_df["is_et"] == 0].copy()
    if years is not None:
        tracks_df = tracks_df[tracks_df["year"].isin(years)].copy()

    # Keep one physical point per simulated storm/step; guard against any
    # accidentally repeated steps without discarding other storms.
    tracks_df = tracks_df.sort_values(
        ["year", "tc_num", "time_delta"], kind="stable"
    ).drop_duplicates(subset=["year", "tc_num", "time_delta"])

    tracks_df["rmw"] *= (1 * ureg.kilometer).to(ureg.nautical_mile).magnitude
    tracks_df["wind"] *= (1 * ureg.meter / ureg.second).to(ureg.knot).magnitude
    tracks_df["wind"] /= STORM_1MIN_WIND_FACTOR

    tracks_df["time"] = (
        pd.to_datetime(
            {
                "year": np.full(len(tracks_df), 1980),
                "month": tracks_df["time_start"].astype(int).to_numpy(),
                "day": np.ones(len(tracks_df), dtype=int),
            }
        ).to_numpy()
        + pd.to_timedelta(3 * tracks_df["time_delta"], unit="h").to_numpy()
    )

    fname = Path(path).name
    tracks = []
    for (year, tc_num), group in tracks_df.groupby(["year", "tc_num"], sort=True):
        year, tc_num = int(year), int(tc_num)
        group = group.sort_values("time_delta", kind="stable")
        numeric_basin = group["basin"].to_numpy(dtype=int)
        if np.any((numeric_basin < 0) | (numeric_basin >= len(basins))):
            raise ValueError(f"Invalid basin code for {fname}, storm {year}/{tc_num}")
        meta = {
            "max_sustained_wind_unit": "kn",
            "central_pressure_unit": "mb",
            "name": f"{fname}-{year}-{tc_num}",
            "sid": f"{fname}-{year}-{tc_num}",
            "orig_event_flag": False,  # Synthetic STORM output, not observations
            "data_provider": "STORM",
            "id_no": year * 1000 + tc_num,
            "category": int(group["category"].max()),
            "synthetic_year_local": year,
            "storm_number": tc_num,
        }
        if "ensemble_member" in group:
            meta.update(
                {key: int(group.iloc[0][key]) for key in STORM_SCENARIO_COLUMNS}
            )
        variables = {
            "time_step": ("time", np.full(len(group), 3, dtype=int)),
            "max_sustained_wind": ("time", group["wind"].to_numpy()),
            "central_pressure": ("time", group["pres"].to_numpy()),
            "radius_max_wind": ("time", group["rmw"].to_numpy()),
            "environmental_pressure": (
                "time",
                group["pressure_env"].to_numpy()
                if "pressure_env" in group
                else np.full(len(group), np.nan),
            ),
            "basin": ("time", np.asarray(basins)[numeric_basin].astype("<U2")),
        }
        tracks.append(
            xr.Dataset(
                variables,
                coords={
                    "time": ("time", group["time"].to_numpy()),
                    "lat": ("time", group["lat"].to_numpy()),
                    "lon": ("time", group["lon"].to_numpy()),
                },
                attrs=meta,
            )
        )
    return TCTracks(tracks)


def add_p_env(path_to_file: str | Path, tracks: TCTracks) -> TCTracks:
    """Attach MSLP to externally-created tracks, matching physical storm keys.

    Tracks produced by ``from_simulations_storm_mod`` already include MSLP;
    for those, this function is a no-op. Unlike the old row-counter logic, it
    cannot attach pressure from a different storm after filtering or grouping.
    """
    if all(
        "environmental_pressure" in ds
        and np.isfinite(ds["environmental_pressure"].values).all()
        for ds in tracks.data
    ):
        return tracks
    raw = read_storm_table(path_to_file)
    if "is_et" in raw:
        raw = raw.loc[raw["is_et"] == 0].copy()
    if "pressure_env" not in raw:
        raise ValueError("File has no environmental pressure column")
    lookup = {
        (int(yr), int(n)): sub.sort_values("time_delta")
        for (yr, n), sub in raw.groupby(["year", "tc_num"])
    }
    for ds in tracks.data:
        if (
            "environmental_pressure" in ds
            and np.isfinite(ds["environmental_pressure"].values).all()
        ):
            continue
        key = (int(ds.attrs["synthetic_year_local"]), int(ds.attrs["storm_number"]))
        sub = lookup[key]
        if len(sub) != ds.sizes["time"]:
            raise ValueError(f"Length mismatch for storm {key}")
        ds["environmental_pressure"] = ("time", sub["pressure_env"].to_numpy())
    return tracks
