# -*- coding: utf-8 -*-
"""
Master program for pooled SIENA-IH-STORM preprocessing.

Fixes applied:
  Fix 1: Phase-specific VWS and RH600 climatologies
  Fix 2: Thermodynamic PI fields (replaces empirical SST-based MPI)
  C4 Fix: Season-level ENSO phase assignment (prevents Poisson double-counting)
"""

import os
import sys
import xarray as xr
import numpy as np
import pandas as pd
import catmosphere_storm.observations.preprocessing as preprocessing
import catmosphere_storm.track.coefficients as coefficients
import catmosphere_storm.intensity.environmental as environmental
import catmosphere_storm.genesis.genesis_matrix as genesis_matrix
import catmosphere_storm.common.import_data as import_data
from catmosphere_storm.common.siena_utils import load_climate_index_table, count_phase_months
from catmosphere_storm.diagnostics.validate_twopn import validate_residuals
from catmosphere_storm.geospatial.geography import require_geography
from catmosphere_storm.intensity.decay import (
    extract_landfall_episodes,
    fit_decay_model,
    save_decay_parameters,
    DEFAULT_DECAY_PARAMETERS_PATH,
)
from catmosphere_storm.intensity.et_transition import (
    extract_transition_episodes,
    fit_et_transition,
    save_et_transitions,
    DEFAULT_ET_TRANSITION_PATH,
)
from catmosphere_storm.paths import INPUT_FILE

__location__ = os.path.realpath(os.getcwd())  # TEMP FIX FOR MASTER FOLDER?
dir_path = __location__


(
    period,
    climate_index,
    threshold,
    idx_basin,
    months,
    mpi_bounds,
    months_for_coef_MPI,
    months_for_coef_PRESS,
    generation_phase,
    genesis_weighting,
) = import_data.input_data(INPUT_FILE)

require_geography()  # Fail before hours of preprocessing if mask files are missing
TC_file = "IBTrACS." + str(period[0]) + "_" + str(period[1]) + "v04r01_harmonized.nc"
print("********************************")
data = xr.open_dataset(os.path.join(__location__, TC_file), decode_times=False)

df1 = data.to_dataframe()[
    [
        "lat",
        "lon",
        "sid",
        "season",
        "number",
        "basin",
        "subbasin",
        "name",
        "iso_time",
        "global_wind_10min",
        "global_pressure",
        "track_type",
        "main_track_sid",
        "signed_dist2land",
        "landfall",
        "global_nature",
        "global_rmw",
    ]
]


df1 = df1.loc[df1["global_wind_10min"] >= preprocessing.TS_THRESHOLD_MS]

years = np.unique(data.season.values)

print(
    "Number of years:",
    len(years),
    "from",
    years[0],
    "to",
    years[-1],
)

preprocessing.extract_data(data, period[1])
print("extract_data done")


# Fit the ET transition component
print("*********************************")
et_intervals = extract_transition_episodes(
    data,
    basins=["NA", "WP", "SI", "SP"],
    base_dir=__location__,
    max_gap_hours=6,
    first_episode_only=True,
)

missing = et_intervals[["SST", "VWS"]].isna().any(axis=1)

print("Excluded intervals:", missing.sum())
print("Excluded ET events:", et_intervals.loc[missing, "et_transition"].sum())

et_params = fit_et_transition(et_intervals.loc[~missing])
save_et_transitions(et_params, DEFAULT_ET_TRANSITION_PATH)

print("ET transition fitted basinwide")

# Fit STORM-L against the SAME IBTrACS dataset used for other coefficients.
# The precomputed land-fraction NetCDF must exist before this step.
print("********************************")
print("Fitting STORM-L landfall-decay coefficients")
landfall_episodes = extract_landfall_episodes(ibtracs = data, min_steps = 2, max_hours = 120)
decay_basins = ["EP", "NA", "NI", "SI", "SP", "WP"]
decay_parameters = fit_decay_model(landfall_episodes, decay_basins)
save_decay_parameters(decay_parameters, DEFAULT_DECAY_PARAMETERS_PATH)
print(f"STORM-L parameters saved to {DEFAULT_DECAY_PARAMETERS_PATH}")
data.close()

# ============================================================================
# Load ONI / climate index table
# ============================================================================
print("********************************")
oni_table = load_climate_index_table(os.path.join(__location__, "climate_index.csv"))

# ============================================================================
# C4 FIX: Count active-season months per ENSO phase (exposure denominator)
# ============================================================================
print("********************************")
phase_month_counts = count_phase_months(oni_table, months, threshold=abs(threshold))
basin_names = ["EP", "NA", "NI", "SI", "SP", "WP"]
for idx in range(6):
    L = len(months[idx])
    pmc = phase_month_counts[idx]
    total = sum(pmc.values())
    print(
        f"  {basin_names[idx]} (L={L}): "
        f"LN={pmc[0]} months ({pmc[0] / L:.1f} yr-equiv), "
        f"NEU={pmc[1]} months ({pmc[1] / L:.1f} yr-equiv), "
        f"EN={pmc[2]} months ({pmc[2] / L:.1f} yr-equiv), "
        f"total={total} (expected={L * len(np.unique(oni_table['year']))})"
    )


# Historical exposure period
n_years = period[1] - period[0] + 1
nyear = [n_years] * 6

# Climate index is still needed for legacy genesis statistics,
# but not for selecting pressure-model environmental fields.
oni_table = load_climate_index_table(os.path.join(__location__, "climate_index.csv"))

# Restrict phase exposure to the same calibration period.
oni_table = oni_table.loc[oni_table["year"].between(period[0], period[1])].copy()

phase_month_counts = count_phase_months(
    oni_table,
    months,
    threshold=abs(threshold),
)

# Verify that every active month has a phase classification.
for idx in range(6):
    expected = n_years * len(months[idx])
    actual = sum(phase_month_counts[idx].values())

    if actual != expected:
        raise ValueError(
            f"Basin {idx}: expected {expected} climate-index months, found {actual}"
        )

preprocessing.TC_variables(
    nyear,
    months,
    oni_table=oni_table,
    phase_month_counts=phase_month_counts,
    require_actual_environment=True,
)

print("TC variables and pressure observations generated")


print("********************************")
coefficients.track_coefficients()
print("track_coefficients done")

print("********************************")
environmental.wind_pressure_relationship(idx_basin, months)
print("wind_pressure_relationship done")

# The new M0 pressure backend uses year-month thermodynamic PI and requires
# valid fields; legacy MPI/climatological fallback products are generated
# only when STORM_PRESSURE_BACKEND=legacy.
# Same backend must be used at fitting and simulation time.
PRESSURE_BACKEND = os.environ.get("STORM_PRESSURE_BACKEND", "m0_student_ar1").lower()
if PRESSURE_BACKEND == "m0_student_ar1":
    print("********************************")
    environmental.pressure_coefficient(idx_basin)
    print("M0 basin-specific Student-t AR(1) pressure models fitted")
elif PRESSURE_BACKEND == "legacy":
    print("********************************")
    environmental.calculate_MPI_fields(
        idx_basin, months, months_for_coef_MPI, mpi_bounds
    )
    environmental.pressure_coefficients(idx_basin, months, months_for_coef_PRESS)
    print("Legacy 5-degree pressure models fitted")
else:
    raise ValueError(f"Unknown STORM_PRESSURE_BACKEND={PRESSURE_BACKEND!r}")


print("********************************")
if genesis_weighting != "GLM":
    genesis_matrix.Change_genesis_locations(idx_basin, months, genesis_weighting)
else:
    print("genesis_matrix fitting using GLM weighting")
    genesis_matrix.genesis_glm_fitting(idx_basin, months, period)
print("genesis_matrix done")

if PRESSURE_BACKEND == "legacy":
    print("********************************")
    validate_residuals()
    print("legacy two-piece-normal residuals validated")
else:
    print("Legacy two-piece-normal diagnostics skipped for M0 Student-t AR(1)")

