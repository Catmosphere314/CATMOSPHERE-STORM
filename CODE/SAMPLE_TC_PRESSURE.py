# -*- coding: utf-8 -*-
"""
@author: Mathys Baldacchino, mathys.baldacchino@catmosphere.fr

For more information of the inspired model, please see
Bloemendaal, N., Haigh, I.D., de Moel, H. et al.
Generation of a global synthetic tropical cyclone hazard dataset using STORM.
Sci Data 7, 40 (2020). https://doi.org/10.1038/s41597-020-0381-2

This is the CATMOSPHERE-STORM module for simulation of the TC pressure

Copyright (C) 2026 Mathys Baldacchino. All versions released under GNU General Public License v3.0

Performance notes:
  - coastal_basemap_data.npy loaded ONCE into module-level cache
    (was: loaded from disk on every non-landfall timestep — 18MB × ~5000 reads)
  - Monthly environmental fields cached by (stem, month, phase) key
    (was: np.loadtxt re-parsing 721×1440 text every storm)
  - RMAX_PRESSURE.npy loaded once into module-level cache
  - Grid index lookups replaced with O(1) arithmetic on regular grids
    (was: np.abs(array - val).argmin() creating temporary arrays)
  ET V1: tests a terminal ET hazard and adds an is_et output flag.
"""

import numpy as np
from CODE.SELECT_BASIN import Basins_WMO
from math import radians, cos, sin, asin, sqrt
from CODE.SAMPLE_RMAX import Add_Rmax
from scipy.stats import truncnorm
from collections import OrderedDict
from scipy.spatial import cKDTree
import math
import hashlib
import warnings
import sys
import os
from functools import lru_cache
from CODE.decay import (
    predict_storm_l,
    load_decay_parameters,
    WEIGHTS_PRESENT_FUTURE,
    DEFAULT_DECAY_PARAMETERS_PATH,
)
from CODE.land_fraction import get_land_fraction
from CODE.et_transition import ETTransitionPredictor, load_et_transitions

__location__ = os.path.realpath(os.getcwd())
dir_path = __location__

import random
from CODE.siena_utils import (
    normalize_phase,
    phase_code,
    load_monthly_field,
    load_field_with_year_fallback,
    TS_THRESHOLD_MS,
)

# ==========================================================================
# MODULE-LEVEL CACHES — loaded once, reused across all calls
# ==========================================================================


@lru_cache(maxsize=1)
def _get_storm_l_parameters():
    """Read the calibrated coefficients once per worker process."""
    return load_decay_parameters(DEFAULT_DECAY_PARAMETERS_PATH)


# Track model uses 3-hour steps. Historical calibration uses observed dt.
_SYNTHETIC_STEP_HOURS = 3.0
_ET_BASINS = ("NA", "WP", "SI", "SP")


@lru_cache(maxsize=1)
def _get_et_predictor():
    """Load the fitted JSON once per worker."""
    return ETTransitionPredictor(load_et_transitions())


def _new_et_rng(basin, year, storm_number):
    """Dedicated, deterministic RNG without consuming global/M0 draws."""
    state = np.random.get_state()
    h = hashlib.blake2b(digest_size=16, person=b"STORM-ET")
    h.update(state[1].tobytes())
    h.update(f"{state[2]}:{basin}:{year}:{storm_number}".encode())
    return np.random.default_rng(int.from_bytes(h.digest(), "little"))


def _append_et_endpoint(
    TC_data,
    *,
    year,
    month,
    storm_number,
    step,
    basin_idx,
    lat,
    lon,
    landfall,
    Penv_field,
    env_year,
):
    """Record the first ET fix, without simulating post-tropical intensity."""
    j, k = _lat_to_idx(lat), _lon_to_idx(lon)
    penv = float(Penv_field[j, k])
    distance = 0.0 if landfall == 1 else distance_from_coast(lon, lat)
    TC_data.append(
        [
            year,
            month,
            storm_number,
            step,
            basin_idx,
            lat,
            lon,
            np.nan,
            np.nan,
            np.nan,
            -1,
            landfall,
            round(distance, 1),
            round(penv, 1) if np.isfinite(penv) else np.nan,
            int(env_year) if env_year is not None else -1,
            1,  # is_et
        ]
    )


def _get_pressure_backend():
    backend = os.environ.get("STORM_PRESSURE_BACKEND", "m0_student_ar1").lower()
    if backend not in {"m0_student_ar1", "legacy"}:
        raise ValueError(f"Unknown STORM_PRESSURE_BACKEND={backend!r}")
    return backend


@lru_cache(maxsize=6)
def _get_m0_model(basin):
    """One trusted calibrated model per basin and worker process."""
    from CODE.environmental import PressureModel

    model_path = os.path.join(
        dir_path, "pressure_models", f"{basin}_pressure_model.joblib"
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Missing M0 model: {model_path}. Run MASTER_preprocessing first."
        )
    return PressureModel.load(model_path)


from scipy.spatial import cKDTree

_COASTAL_TREE = None


def _get_coastal_tree():
    """Load coastal points once and build KD-tree once per process."""
    global _COASTAL_TREE
    if _COASTAL_TREE is None:
        fpath = os.path.join(dir_path, "coastal_basemap_data.npy")
        D = np.load(fpath, allow_pickle=True, encoding="latin1").tolist()
        coords = np.column_stack(
            (
                np.asarray(D["lons"], dtype=np.float64),
                np.asarray(D["lats"], dtype=np.float64),
            )
        )
        _COASTAL_TREE = cKDTree(coords)
    return _COASTAL_TREE


def distance_from_coast(lon, lat, degree_in_km=111.12):
    """
    Distance to nearest coastal point using KD-tree.
    Same metric as before: nearest point in lon/lat degree space,
    then scaled by degree_in_km.
    """
    if lon > 180.0:
        lon -= 360.0
    tree = _get_coastal_tree()
    dist_deg, _ = tree.query((lon, lat), k=1)
    return float(dist_deg * degree_in_km)


def distance_from_coast_batch(lons, lats, degree_in_km=111.12):
    """
    Vectorized nearest-coast distance for many points at once.

    Parameters
    ----------
    lons, lats : array-like of same length
        Longitude and latitude arrays.
    degree_in_km : float
        Conversion factor from degree distance to km.

    Returns
    -------
    np.ndarray
        Distance-to-coast in km for each point.
    """
    lons = np.asarray(lons, dtype=np.float64).copy()
    lats = np.asarray(lats, dtype=np.float64)

    # Keep same longitude convention as scalar version
    lons[lons > 180.0] -= 360.0

    pts = np.column_stack((lons, lats))
    tree = _get_coastal_tree()
    dist_deg, _ = tree.query(pts, k=1)
    return dist_deg * degree_in_km


# Cache 2: Monthly environmental fields keyed by (stem, month, phase_str, env_year)
# Original code called np.loadtxt (text parsing of 721×1440 grids) per storm.
# Multiple storms in the same month re-parsed the same file - FIFO logic for cache limit
_FIELD_CACHE = OrderedDict()
_FIELD_CACHE_MAXSIZE = 48


def _load_field_cached(stem, month, phase=None, env_year=None, strict_year=False):
    """Cache a monthly field; strict_year never hides missing selected years.

    In M0 year-resampled mode we prohibit climatological substitution of an
    unavailable historical/SEAS5 field. Legacy mode preserves its fallback.
    """
    key = (stem, month, normalize_phase(phase), env_year, bool(strict_year))
    if key in _FIELD_CACHE:
        _FIELD_CACHE.move_to_end(key)  # mark as recently used
        return _FIELD_CACHE[key]

    # Load from disk. Strict mode is intentionally not inside try/except.
    if strict_year and env_year is not None:
        _stem = stem.replace("Monthly_mean_", "")
        file_path = os.path.join(
            dir_path, "env_yearly", f"{_stem}_{env_year}_{month}.npy"
        )
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"M0 selected environmental field missing: {file_path}"
            )
        val = np.load(file_path)
    else:
        try:
            if env_year is not None:
                _stem = stem.replace("Monthly_mean_", "")
                val = load_field_with_year_fallback(
                    dir_path, _stem, month, phase=phase, env_year=env_year
                )
            else:
                val = load_monthly_field(dir_path, stem, month, phase=phase)
        except Exception:
            val = None

    _FIELD_CACHE[key] = val
    # Evict oldest entries if over capacity
    while len(_FIELD_CACHE) > _FIELD_CACHE_MAXSIZE:
        _FIELD_CACHE.popitem(last=False)  # pop oldest (LRU)

    return val


# Cache 3: Precomputed regular-grid index functions
# The MSLP/PI/VWS/RH fields are on a regular 0.25° grid: lat from 90 to -90
# (721 points), lon from 0 to 359.75 (1440 points).
# Instead of np.abs(array - val).argmin() per timestep, compute the index directly.
_LAT_GRID_STEP = 180.0 / 720.0  # 0.25 degrees
_LON_GRID_STEP = 360.0 / 1440.0  # 0.25 degrees


def _lat_to_idx(lat):
    """Convert latitude to grid index. Grid runs from 90 (idx=0) to -90 (idx=720)."""
    return int(round((90.0 - lat) / _LAT_GRID_STEP))


def _lon_to_idx(lon):
    """Convert longitude to grid index. Grid runs from 0 (idx=0) to 359.75 (idx=1439)."""
    lon = lon % 360.0
    return int(round(lon / _LON_GRID_STEP)) % 1440


# Basin boundaries — avoids calling Basins_WMO (which triggers unnecessary
# Poisson draws and file loads just to return static coordinates)
_BASIN_BOUNDS = {
    "EP": (5, 60, 180, 285),
    "NA": (5, 60, 255, 360),
    "NI": (5, 60, 30, 100),
    "SI": (-60, -5, 10, 135),
    "SP": (-60, -5, 135, 240),
    "WP": (5, 60, 100, 180),
}

_BASIN_IDX = {"EP": 0, "NA": 1, "NI": 2, "SI": 3, "SP": 4, "WP": 5}


# ==========================================================================
# SAMPLING FUNCTIONS (unchanged physics)
# ==========================================================================
def _safe_sigma(val, fallback=1.0):
    """Sanitize a sigma value: must be finite and positive.
    max(NaN, 0.1) returns NaN in Python — explicit check needed."""
    val = float(val)
    if not np.isfinite(val) or val <= 0:
        return fallback
    return val


def _sample_twopn(mu, std_neg, std_pos):
    """
    Sample from a two-piece normal distribution.
    (John 1982, Commun. Stat. Theory Methods 11(8), 879-885)
    """
    std_neg = _safe_sigma(abs(std_neg))
    std_pos = _safe_sigma(abs(std_pos))

    u = np.random.random()
    p_left = std_neg / (std_neg + std_pos)
    if u < p_left:
        return mu - abs(np.random.normal(0, std_neg))
    else:
        return mu + abs(np.random.normal(0, std_pos))


def _sample_truncated_twopn(mu, std_neg, std_pos, lower, upper):
    """
    Sample from a truncated two-piece normal distribution.
    Uses scipy.stats.truncnorm for proper truncated sampling.
    """
    std_neg = _safe_sigma(abs(std_neg))
    std_pos = _safe_sigma(abs(std_pos))

    if not np.isfinite(mu) or not np.isfinite(lower) or not np.isfinite(upper):
        return float(np.clip(np.random.normal(0, 1.0), lower, upper))

    mu_clamped = np.clip(mu, lower, upper)

    u = np.random.random()
    p_left = std_neg / (std_neg + std_pos)

    if u < p_left:
        sigma = std_neg
        a_tn = (lower - mu_clamped) / sigma
        b_tn = 0.0
    else:
        sigma = std_pos
        a_tn = 0.0
        b_tn = (upper - mu_clamped) / sigma

    if a_tn >= b_tn:
        return float(mu_clamped)

    draw = truncnorm.rvs(a_tn, b_tn, loc=mu_clamped, scale=sigma)
    return float(np.clip(draw, lower, upper))


# ==========================================================================
# PHYSICS FUNCTIONS (unchanged)
# ==========================================================================


def Calculate_Vmax_old(Penv, Pc, coef):
    [a, b] = coef
    Vmax10 = a * (Penv - Pc) ** b
    return Vmax10


def Calculate_Vmax(Penv, Pc, lat, coef):
    """New function to convert Pressure deficit to Vmax."""
    [a, b_pressure, b_lat] = coef
    Vmax10 = a * (Penv - Pc) ** b_pressure * np.exp(b_lat * (np.abs(lat) - 20) / 10)
    return Vmax10


def Calculate_Pressure_old(Vmax10, Penv, coef):
    [a, b] = coef
    Pc = Penv - (Vmax10 / a) ** (1.0 / b)
    return Pc


def Calculate_Pressure(Vmax10, Penv, lat, coef):
    """Invert function for Vmax to pressure"""
    [a, b_pressure, b_lat] = coef
    Pc = Penv - ((Vmax10 / a) * np.exp(-b_lat * (np.abs(lat) - 20) / 10)) ** (
        1 / b_pressure
    )
    return Pc


def TC_Category(V):
    if V >= 15.8 and V < 29.0:
        cat = 0
    elif V >= 29.0 and V < 37.6:
        cat = 1
    elif V >= 37.6 and V < 43.4:
        cat = 2
    elif V >= 43.4 and V < 51.1:
        cat = 3
    elif V >= 51.1 and V < 61.6:
        cat = 4
    elif V >= 61.6:
        cat = 5
    else:
        cat = -1
    return cat


def find_index_pressure(basin, lat, lon, lat0, lon0, lon1):
    base = 5
    latindex = np.floor(float(lat - lat0) / base)
    lonindex = np.floor(float(lon - lon0) / base)
    maxlon = (lon1 - lon0) / 5.0
    ind = latindex * maxlon + lonindex
    return ind


def PRESSURE_JAMES_MASON(
    dp,
    pres,
    a,
    b,
    c,
    d,
    mpi,
    vws=0.0,
    rh=0.0,
    phase=None,
    c_vws=0.0,
    c_rh=0.0,
    c_en=0.0,
    c_ln=0.0,
):
    if pres < mpi:
        presmpi = 0
    else:
        presmpi = pres - mpi
    phase_effect = c_en if phase == 2 else c_ln if phase == 0 else 0.0
    y = a + b * dp + c * np.exp(-d * presmpi) + c_vws * vws + c_rh * rh + phase_effect
    return y


def haversine(lat1, lon1, lat2, lon2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = abs(lon1 - lon2)
    dlat = abs(lat2 - lat1)
    A1 = sin(dlat / 2) ** 2.0 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2.0
    C2 = 2.0 * asin(sqrt(A1))
    r = 6371.0
    km = C2 * r
    return km


def add_parameters_to_TC_data(
    pressure_list,
    wind_list,
    latfull,
    lonfull,
    year,
    storm_number,
    month,
    basin,
    landfallfull,
    lijst,
    TC_data,
    idx,
    Penv_field=None,
    env_year=None,
):
    """
    Assemble per-timestep TC output rows.

    Output columns (0-indexed):
        0  year
        1  month
        2  storm_number
        3  timestep
        4  basin_idx
        5  lat
        6  lon
        7  central_pressure (hPa)
        8  max_wind (m/s, 10-min sustained)
        9  rmax (km)
       10  category (Saffir-Simpson, -1 if sub-TS)
       11  landfall (1=over land, 0=over ocean)
       12  dist_to_coast (km)
       13  penv (hPa) — environmental pressure at (lat, lon)
       14  env_year — historical year used for environmental fields (-1 if N/A)
       15  is_et (0=tropical, 1=terminal ET marker)
    """
    x = min(len(landfallfull), len(lijst))
    if x == 0:
        return TC_data
    rmax_list = Add_Rmax(pressure_list)

    _env_year_val = int(env_year) if env_year is not None else -1

    # Convert once
    lat_arr = np.asarray(latfull[:x], dtype=np.float64)
    lon_arr = np.asarray(lonfull[:x], dtype=np.float64)
    land_arr = np.asarray(landfallfull[:x], dtype=np.float64)
    wind_arr = np.asarray(wind_list[:x], dtype=np.float64)

    # ---------------------------------------------------------
    # 1) Batch distance-to-coast computation
    # ---------------------------------------------------------
    dist_arr = np.zeros(x, dtype=np.float64)

    ocean_mask = land_arr != 1.0
    if np.any(ocean_mask):
        dist_arr[ocean_mask] = distance_from_coast_batch(
            lon_arr[ocean_mask],
            lat_arr[ocean_mask],
        )

    # ---------------------------------------------------------
    # 2) Precompute Penv for all points
    # ---------------------------------------------------------
    penv_arr = np.full(x, -1.0, dtype=np.float64)

    if Penv_field is not None:
        lat_idx = np.rint((90.0 - lat_arr) / _LAT_GRID_STEP).astype(np.int32)
        lon_idx = np.rint((lon_arr % 360.0) / _LON_GRID_STEP).astype(np.int32) % 1440

        valid = (
            (lat_idx >= 0)
            & (lat_idx < Penv_field.shape[0])
            & (lon_idx >= 0)
            & (lon_idx < Penv_field.shape[1])
        )

        if np.any(valid):
            vals = Penv_field[lat_idx[valid], lon_idx[valid]]
            finite = np.isfinite(vals)
            penv_arr_valid = np.full(vals.shape, -1.0, dtype=np.float64)
            penv_arr_valid[finite] = np.round(vals[finite], 1)
            penv_arr[valid] = penv_arr_valid

    # ---------------------------------------------------------
    # 3) Precompute categories
    # ---------------------------------------------------------
    category_arr = np.array([TC_Category(v) for v in wind_arr], dtype=np.int32)

    # ---------------------------------------------------------
    # 4) Append rows
    # ---------------------------------------------------------
    for l in range(x):
        TC_data.append(
            [
                year,
                month,
                storm_number,
                l,
                idx,
                lat_arr[l],
                lon_arr[l],
                round(pressure_list[l], 1),
                round(wind_list[l], 1),
                round(rmax_list[l], 1),
                int(category_arr[l]),
                land_arr[l],
                round(float(dist_arr[l]), 1),
                round(float(penv_arr[l]), 1),
                _env_year_val,
                0,  # is_et
            ]
        )

    return TC_data


# ==========================================================================
# HELPER: extract row coefficients (avoids duplicated if/elif blocks)
# ==========================================================================


def _unpack_pressure_row(row):
    """
    Unpack a coefficient row into (c0,c1,c2,c3, EPmu, EPstd_neg, EPstd_pos,
    mpi, c_vws, c_rh, c_en, c_ln) regardless of row length.
    """
    if len(row) >= 12:
        c0, c1, c2, c3, EPmu, EPstd_neg, EPstd_pos, mpi = row[:8]
        c_vws, c_rh, c_en, c_ln = row[8:12]
    elif len(row) >= 11:
        c0, c1, c2, c3, EPmu, EPstd, mpi = row[:7]
        EPstd_neg = EPstd_pos = EPstd
        c_vws, c_rh, c_en, c_ln = row[7:11]
    else:
        c0, c1, c2, c3, EPmu, EPstd, mpi = row[:7]
        EPstd_neg = EPstd_pos = EPstd
        c_vws, c_rh, c_en, c_ln = 0.0, 0.0, 0.0, 0.0
    return c0, c1, c2, c3, EPmu, EPstd_neg, EPstd_pos, mpi, c_vws, c_rh, c_en, c_ln


# ==========================================================================
# MAIN GENERATION FUNCTION
# ==========================================================================


def TC_pressure(
    basin,
    latlist,
    lonlist,
    landfalllist,
    year,
    storms,
    monthlist,
    TC_data,
    phase=None,
    month_phases=None,
    env_years=None,
    enable_et=True,
):
    """
    Calculate TC pressure along synthetic tracks.

    Parameters
    ----------
    env_years : dict {month: year} or None
        If set, each storm uses the historical year assigned to its genesis
        month for loading environmental fields (VWS/RH/PI/MSLP).
        M0/ET require year-specific fields when a source year is selected.
    enable_et : bool
        Sample the fitted hazard on eligible TS-strength intervals.
        The output always includes a final numeric is_et flag.
    """
    idx = _BASIN_IDX[basin]
    lat0, lat1, lon0, lon1 = _BASIN_BOUNDS[basin]
    # Both forecast and historical generation enter through TC_pressure.
    # Never open the JSON for each timestep or simulated year.
    land_decay_params = _get_storm_l_parameters()[basin]

    phase = normalize_phase(phase)
    # ph_code = phase_code(phase) if phase is not None else 1

    # These .npy files are small and loaded once per TC_pressure call
    # (once per year). Acceptable cost — not the bottleneck.
    backend = _get_pressure_backend()
    m0_model = _get_m0_model(basin) if backend == "m0_student_ar1" else None
    et_model = None
    if enable_et and basin in _ET_BASINS:
        predictor = _get_et_predictor()
        if basin in predictor.basins:
            et_model = predictor
        else:
            warnings.warn(
                f"ET model not fitted for {basin}; ET disabled", RuntimeWarning
            )
    missing_et_sst = 0
    missing_et_sst_land = 0
    JM_pressure = (
        np.load(
            os.path.join(__location__, "COEFFICIENTS_JM_PRESSURE.npy"),
            allow_pickle=True,
        ).item()
        if backend == "legacy"
        else None
    )
    Genpres = np.load(
        os.path.join(__location__, "DP0_PRES_GENESIS.npy"), allow_pickle=True
    ).item()
    WPR_coefficients = np.load(
        os.path.join(__location__, "COEFFICIENTS_WPR_PER_MONTH.npy"), allow_pickle=True
    ).item()
    Genwind = np.load(
        os.path.join(__location__, "GENESIS_WIND.npy"), allow_pickle=True
    ).item()

    intlist = [5, 3, 2, 5, 5, 5]
    int_thres = intlist[idx]
    wind_threshold = TS_THRESHOLD_MS

    for storm_number, month, latfull, lonfull, landfallfull in zip(
        range(0, int(storms)), monthlist, latlist, lonlist, landfalllist
    ):
        i = 0
        vmax = 0
        count = 0
        p = np.nan
        pressure_list, wind_list = [], []
        et_rng = (
            _new_et_rng(basin, year, storm_number) if et_model is not None else None
        )
        decay_state = None  # per-storm landfall episode, reset after re-entry
        # Independent innovation state and RNG per physical cyclone.
        previous_m0_error = None
        m0_rng = (
            np.random.default_rng(int(np.random.randint(0, 2**32 - 1)))
            if backend == "m0_student_ar1"
            else None
        )
        # Precompute exposure on the track (one vectorized lookup per storm).
        # Keep the existing binary center-over-land flag as the V1 trigger.
        landfrac_track = (
            np.asarray(get_land_fraction(latfull, lonfull), dtype=float)
            if any(int(flag) == 1 for flag in landfallfull)
            else None
        )
        if landfrac_track is not None and (
            not np.all(np.isfinite(landfrac_track))
            or np.any((landfrac_track < 0) | (landfrac_track > 1))
        ):
            raise ValueError("Invalid land-fraction values for synthetic track")
        # FIX: Track consecutive genesis resets to detect infinite loops.
        # The original code resets i=0 when p < p_threshold or isnan(p),
        # which re-samples genesis at latfull[0]. If that location always
        # produces bad pressure (e.g., low Penv + high sampled wind),
        # the loop never terminates. Cap at MAX_GENESIS_RETRIES and skip.
        _genesis_retries = 0
        MAX_GENESIS_RETRIES = 50

        # OPTIMIZATION: Load environmental fields via cache.
        # Original called np.loadtxt per storm — now each unique
        # (stem, month, phase, env_year) is parsed once and reused.
        env_year = env_years.get(month) if env_years else None
        effective_phase = phase
        if month_phases is not None and month in month_phases:
            effective_phase = normalize_phase(month_phases[month])
        ph_code = phase_code(effective_phase) if effective_phase is not None else 1

        strict_year = (
            backend == "m0_student_ar1" or et_model is not None
        ) and env_year is not None
        Penv_field = _load_field_cached(
            "Monthly_mean_MSLP",
            month,
            phase=effective_phase,
            env_year=env_year,
            strict_year=strict_year,
        )
        PI_field = _load_field_cached(
            "Monthly_mean_PI",
            month,
            phase=effective_phase,
            env_year=env_year,
            strict_year=strict_year,
        )
        VWS_field = _load_field_cached(
            "Monthly_mean_VWS",
            month,
            phase=effective_phase,
            env_year=env_year,
            strict_year=strict_year,
        )
        RH_field = _load_field_cached(
            "Monthly_mean_RH600",
            month,
            phase=effective_phase,
            env_year=env_year,
            strict_year=strict_year,
        )

        SST_field = None
        if et_model is not None:
            SST_field = _load_field_cached(
                "Monthly_mean_SST",
                month,
                phase=effective_phase,
                env_year=env_year,
                strict_year=strict_year,
            )
            for field_name, field in (("SST", SST_field), ("VWS", VWS_field)):
                if field is None or field.shape != (721, 1440):
                    raise ValueError(
                        f"ET {field_name} missing or invalid grid: "
                        f"{basin} {env_year=} {month=}; expected (721,1440)"
                    )

        constants_pressure = (
            np.asarray(JM_pressure[idx][month]) if backend == "legacy" else None
        )
        coef = np.asarray(WPR_coefficients[idx][month])

        # This is only an extreme numerical safeguard, NOT a monthly PI floor.
        # Do not silently use climatological 5-degree PI minima for M0.
        if backend == "legacy":
            mpi_col = 7 if constants_pressure.shape[1] >= 12 else 6
            p_threshold = min(constants_pressure[:, mpi_col]) - 10.0
        else:
            p_threshold = 500.0
            missing = [
                key
                for key, field in (
                    ("MSLP", Penv_field),
                    ("PI", PI_field),
                    ("VWS", VWS_field),
                    ("RH600", RH_field),
                )
                if field is None
            ]
            if missing:
                raise FileNotFoundError(
                    f"{basin} {env_year=} {month=}: missing fields for M0: {missing}"
                )
            for label, field in (
                ("MSLP", Penv_field),
                ("PI", PI_field),
                ("VWS", VWS_field),
                ("RH600", RH_field),
            ):
                if field.shape != (721, 1440):
                    raise ValueError(
                        f"{label} {env_year=} {month=}: expected "
                        f"(721,1440) grid, got {field.shape}"
                    )

        EP = Genpres[idx][month]

        while i < len(latfull):
            lat, lon, landfall = latfull[i], lonfull[i], landfallfull[i]

            # OPTIMIZATION: O(1) index lookup on regular grid
            # Original: np.abs(np.linspace(90,-90,721) - lat).argmin()
            # which allocated a 721-element array every timestep.
            lat_dummy = _lat_to_idx(lat)
            lon_dummy = _lon_to_idx(lon)

            # Test the interval (i-1 -> i), using covariates at i-1.
            # An out-of-basin next fix is a competing exit (existing convention).
            if (
                et_model is not None
                and i > 0
                and np.isfinite(p)
                and p >= p_threshold
                and vmax >= wind_threshold
                and lat0 <= lat <= lat1
                and lon0 <= lon <= lon1
            ):
                prev_lat, prev_lon = latfull[i - 1], lonfull[i - 1]
                j, k = _lat_to_idx(prev_lat), _lon_to_idx(prev_lon)
                sst = float(SST_field[j, k])
                vws = float(VWS_field[j, k])
                if not np.isfinite(sst):
                    # Same complete-case support as ET fitting. Do not invent SST.
                    if landfallfull[i - 1] == 1:
                        missing_et_sst_land += 1
                    else:
                        missing_et_sst += 1
                elif not np.isfinite(vws):
                    raise ValueError(
                        f"Invalid ET VWS at ({prev_lat}, {prev_lon}), "
                        f"{basin} {env_year=} {month=}"
                    )
                else:
                    theta = et_model.probability(
                        basin=basin,
                        lat=float(prev_lat),
                        sst=sst,
                        vws=vws,
                        dt_hours=_SYNTHETIC_STEP_HOURS,
                    )
                    if et_rng.random() < theta:
                        TC_data = add_parameters_to_TC_data(
                            pressure_list,
                            wind_list,
                            latfull,
                            lonfull,
                            year,
                            storm_number,
                            month,
                            basin,
                            landfallfull,
                            pressure_list,
                            TC_data,
                            idx,
                            Penv_field=Penv_field,
                            env_year=env_year,
                        )
                        _append_et_endpoint(
                            TC_data,
                            year=year,
                            month=month,
                            storm_number=storm_number,
                            step=i,
                            basin_idx=idx,
                            lat=lat,
                            lon=lon,
                            landfall=landfall,
                            Penv_field=Penv_field,
                            env_year=env_year,
                        )
                        break  # no tropical pressure/decay/RMW update at i

            Penv = Penv_field[lat_dummy, lon_dummy]

            if backend == "m0_student_ar1" and not (np.isfinite(Penv) and Penv > 0):
                print(lat_dummy, lon_dummy)
                print(Penv)
                print(Penv_field)
                import matplotlib.pyplot as plt

                plt.imshow(Penv_field)
                plt.savefig(
                    "/home/mbaldacchino/data/Penv_field.png",
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.show()
                raise ValueError(f"Invalid MSLP at ({lat}, {lon}), month={month}")

            if lat0 <= lat <= lat1 and lon0 <= lon <= lon1:
                if (p < p_threshold) | math.isnan(p):
                    _genesis_retries += 1
                    if _genesis_retries > MAX_GENESIS_RETRIES:
                        # This storm's genesis location consistently produces
                        # invalid pressure. Skip it rather than loop forever.
                        break
                    i = 0
                    vmax = 0

                if i == 0:
                    vmax = random.choice(Genwind[idx][month])
                    p = Calculate_Pressure(vmax, Penv, lat, coef)

                    pressure_list = []
                    wind_list = []
                    decay_state = None
                    previous_m0_error = None

                    [Pmu, Pstd, DP0mu, DP0std, dpmin, dpmax] = EP
                    dp0 = np.random.normal(DP0mu, DP0std)
                    # M0 uses the sign of the historically calibrated initial
                    # tendency; legacy preserves its forced-intensification rule.
                    dp1 = float(dp0) if backend == "m0_student_ar1" else -abs(dp0)

                    pressure_list.append(p)
                    wind_list.append(vmax)
                    i = i + 1
                    # Genesis is already saved at index 0. Do not advance its
                    # wind/pressure a second time using the same position.
                    continue

                if landfall == 1:
                    # Initialize at the LAST offshore position; persist v0 and
                    # the reference location for the entire inland episode.
                    if decay_state is None:
                        decay_state = {
                            "v0_ms": float(wind_list[-1]),
                            "ref_lat": float(latfull[i - 1]),
                            "ref_lon": float(lonfull[i - 1]),
                            "T_l_hours": 0.0,
                            "L_prev": float(landfrac_track[i - 1]),
                        }
                        # Genesis over land has no offshore calibration anchor;
                        # the genesis point is used as the fallback reference.

                    L_current = float(landfrac_track[i])
                    Lbar = (
                        WEIGHTS_PRESENT_FUTURE[0] * decay_state["L_prev"]
                        + WEIGHTS_PRESENT_FUTURE[1] * L_current
                    )
                    decay_state["T_l_hours"] += _SYNTHETIC_STEP_HOURS * Lbar
                    decay_state["L_prev"] = L_current

                    D_km = haversine(
                        decay_state["ref_lat"], decay_state["ref_lon"], lat, lon
                    )
                    next_wind = float(
                        predict_storm_l(
                            decay_state["v0_ms"],
                            decay_state["T_l_hours"],
                            D_km,
                            land_decay_params,
                        )
                    )

                    # Consistent with the legacy generator: do not append the
                    # first sub-tropical-storm observation; terminate the track.
                    if not np.isfinite(next_wind):
                        raise ValueError("Nonfinite STORM-L wind prediction")
                    if next_wind < wind_threshold:
                        TC_data = add_parameters_to_TC_data(
                            pressure_list,
                            wind_list,
                            latfull,
                            lonfull,
                            year,
                            storm_number,
                            month,
                            basin,
                            landfallfull,
                            pressure_list,
                            TC_data,
                            idx,
                            Penv_field=Penv_field,
                            env_year=env_year,
                        )
                        break

                    next_p = float(Calculate_Pressure(next_wind, Penv, lat, coef))
                    if not np.isfinite(next_p):
                        raise ValueError("Nonfinite STORM-L pressure conversion")
                    next_p = round(next_p, 1)
                    dp1 = next_p - p  # allow ocean re-entry without stale dp1
                    p = next_p
                    vmax = next_wind
                    pressure_list.append(p)
                    wind_list.append(vmax)
                    i += 1

                else:  # no landfall
                    if decay_state is not None and backend == "m0_student_ar1":
                        # Offshore re-entry starts a new oceanic pressure episode;
                        # neither innovations nor inland pressure tendency carry over.
                        previous_m0_error = None
                        dp1 = 0.0
                    decay_state = None  # new landfall creates a new episode
                    if (p < p_threshold) | math.isnan(p):
                        print("No landfall", p, p_threshold)
                        _genesis_retries += 1
                        if _genesis_retries > MAX_GENESIS_RETRIES:
                            break
                        i = 0
                        vmax = 0

                    elif (vmax < wind_threshold or p > Penv) and i > 3:
                        TC_data = add_parameters_to_TC_data(
                            pressure_list,
                            wind_list,
                            latfull,
                            lonfull,
                            year,
                            storm_number,
                            month,
                            basin,
                            landfallfull,
                            pressure_list,
                            TC_data,
                            idx,
                            Penv_field=Penv_field,
                            env_year=env_year,
                        )
                        i = 1000000000000000

                    else:
                        if backend == "m0_student_ar1":
                            mpi = float(PI_field[lat_dummy, lon_dummy])
                            vws = float(VWS_field[lat_dummy, lon_dummy])
                            rh = float(RH_field[lat_dummy, lon_dummy])
                            if not (
                                np.isfinite(mpi)
                                and mpi > 0
                                and np.isfinite(vws)
                                and np.isfinite(rh)
                            ):
                                raise ValueError(
                                    f"Invalid M0 environment at {basin} ({lat}, {lon}), "
                                    f"month={month}, env_year={env_year}"
                                )
                            y = m0_model.predict_step(dp1, p, mpi, vws, rh)
                            previous_m0_error = m0_model.sample_residual(
                                m0_rng, previous=previous_m0_error
                            )
                            dp0 = y + previous_m0_error
                        else:
                            ind = int(
                                find_index_pressure(basin, lat, lon, lat0, lon0, lon1)
                            )
                            row = constants_pressure[ind]
                            (
                                c0,
                                c1,
                                c2,
                                c3,
                                EPmu,
                                EPstd_neg,
                                EPstd_pos,
                                mpi,
                                c_vws,
                                c_rh,
                                c_en,
                                c_ln,
                            ) = _unpack_pressure_row(row)
                            if PI_field is not None:
                                pi_val = float(PI_field[lat_dummy, lon_dummy])
                                if np.isfinite(pi_val) and pi_val > 0:
                                    mpi = pi_val
                            vws = (
                                float(VWS_field[lat_dummy, lon_dummy])
                                if VWS_field is not None
                                else 0.0
                            )
                            rh = (
                                float(RH_field[lat_dummy, lon_dummy])
                                if RH_field is not None
                                else 0.0
                            )
                            y = PRESSURE_JAMES_MASON(
                                dp1,
                                p,
                                c0,
                                c1,
                                c2,
                                c3,
                                mpi,
                                vws=vws,
                                rh=rh,
                                phase=ph_code,
                                c_vws=c_vws,
                                c_rh=c_rh,
                                c_en=c_en,
                                c_ln=c_ln,
                            )
                            dp0 = _sample_truncated_twopn(
                                y + EPmu, EPstd_neg, EPstd_pos, dpmin, dpmax
                            )
                            if p < mpi:
                                if dp0 < 0:
                                    if count < 5:
                                        count += 1
                                    else:
                                        dp0 = abs(dp0)
                            else:
                                count = 0
                            if i < int_thres:
                                dp0 = -1.0 * np.abs(dp0)
                        p = round(dp0 + p, 1)
                        dp1 = dp0

                        if vmax < wind_threshold or p > Penv:
                            TC_data = add_parameters_to_TC_data(
                                pressure_list,
                                wind_list,
                                latfull,
                                lonfull,
                                year,
                                storm_number,
                                month,
                                basin,
                                landfallfull,
                                pressure_list,
                                TC_data,
                                idx,
                                Penv_field=Penv_field,
                                env_year=env_year,
                            )
                            i = 10000000000000000000000000000000

                        else:
                            pressure_list.append(p)
                            vmax = Calculate_Vmax(Penv, p, lat, coef)
                            vmax = round(vmax, 1)
                            wind_list.append(vmax)
                            i = i + 1

            else:
                TC_data = add_parameters_to_TC_data(
                    pressure_list,
                    wind_list,
                    latfull,
                    lonfull,
                    year,
                    storm_number,
                    month,
                    basin,
                    landfallfull,
                    pressure_list,
                    TC_data,
                    idx,
                    Penv_field=Penv_field,
                    env_year=env_year,
                )
                i = 100000000000000000.0

        if i == len(latfull):
            TC_data = add_parameters_to_TC_data(
                pressure_list,
                wind_list,
                latfull,
                lonfull,
                year,
                storm_number,
                month,
                basin,
                landfallfull,
                pressure_list,
                TC_data,
                idx,
                Penv_field=Penv_field,
                env_year=env_year,
            )

    if missing_et_sst or missing_et_sst_land:
        warnings.warn(
            f"{basin} year={year}: ET hazard skipped for missing SST at "
            f"{missing_et_sst} offshore and {missing_et_sst_land} inland intervals",
            RuntimeWarning,
        )
    return TC_data
