# -*- coding: utf-8 -*-
"""
Created on Wed Sep 22 11:50:17 2021
This is the script for generating the genesis matrices in Python 3 (with Cartopy)
"""

import numpy as np
import os
import sys
from src.catmosphere_storm.geospatial.geography import is_land as osm_is_land
import pandas as pd
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
from src.catmosphere_storm.common.siena_utils import load_monthly_field, load_field_with_year_fallback
from scipy.ndimage import zoom


# Genesis-prior validity masks for environmental genesis fields.
# These do NOT redefine the basin boxes used elsewhere.
# They only limit where GPI is allowed to place genesis probability mass.
GPI_GENESIS_LAT_BOUNDS = {
    "NA": (5.0, 40.0),
    "EP": (5.0, 40.0),
    "NI": (5.0, 40.0),
    "WP": (5.0, 40.0),
    "SI": (-40.0, -5.0),
    "SP": (-40.0, -5.0),
}

# Optional stricter sensitivity config.
GPI_GENESIS_LAT_BOUNDS_STRICT = {
    **GPI_GENESIS_LAT_BOUNDS,
    "NA": (5.0, 35.0),
}


def basin_cell_centers(basin, rows, cols):
    lat0, lat1, lon0, lon1 = BOUNDARIES_BASINS(basin)

    dlat = (lat1 - lat0) / rows
    dlon = (lon1 - lon0) / cols

    # Grid is stored north-to-south.
    lat = lat1 - (np.arange(rows) + 0.5) * dlat
    lon = lon0 + (np.arange(cols) + 0.5) * dlon

    LON, LAT = np.meshgrid(lon, lat)
    return LAT, LON


__location__ = os.path.realpath(os.getcwd())  # TEMP FIX?
dir_path = __location__
# No Natural Earth polygon union or 0.1-degree legacy mask at import time.
# All genesis spatial filtering uses the shared OpenStreetMap 0.01-degree mask.


def BOUNDARIES_BASINS(idx):
    if idx == "EP":  # Eastern Pacific
        lat0, lat1, lon0, lon1 = 5, 60, 180, 285
    if idx == "NA":  # North Atlantic
        lat0, lat1, lon0, lon1 = 5, 60, 255, 360
    if idx == "NI":  # North Indian
        lat0, lat1, lon0, lon1 = 5, 60, 30, 100
    if idx == "SI":  # South Indian
        lat0, lat1, lon0, lon1 = -60, -5, 10, 135
    if idx == "SP":  # South Pacific
        lat0, lat1, lon0, lon1 = -60, -5, 135, 240
    if idx == "WP":  # Western Pacific
        lat0, lat1, lon0, lon1 = 5, 60, 100, 180

    return lat0, lat1, lon0, lon1


OCEAN_FRAC_THRESHOLD = 0.2


def _genesis_ocean_mask_1deg(basin, shape):
    """Preserve the legacy <XX%-land rule for each 1-degree genesis bin.

    A 10x10 sub-cell sample is sufficient for this coarse probability mask;
    the final genesis coordinates and every simulated track lookup use the
    underlying OpenStreetMap 0.01-degree binary classifier directly.
    """
    rows, cols = shape
    lat0, lat1, lon0, lon1 = BOUNDARIES_BASINS(basin)
    lat_centres = lat1 - (
        np.arange(rows)[:, None] + (np.arange(10)[None, :] + 0.5) / 10
    )
    lon_centres = lon0 + (
        np.arange(cols)[:, None] + (np.arange(10)[None, :] + 0.5) / 10
    )
    LAT, LON = np.meshgrid(lat_centres.ravel(), lon_centres.ravel(), indexing="ij")
    covered = osm_is_land(LAT, LON).reshape(rows, 10, cols, 10).mean(axis=(1, 3))
    ocean = covered < OCEAN_FRAC_THRESHOLD

    lats = lat1 - (np.arange(rows) + 0.5)
    lons = lon0 + (np.arange(cols) + 0.5)
    LON, LAT = np.meshgrid(lons, lats)

    # Preserve NA/EP genesis exclusion across Central America.
    if basin == "NA":
        lat_isthmus = 16.0 - 0.571 * (LON - 268.0)
        pacific_side = (LON >= 255.0) & (LON < 285.0) & (LAT < lat_isthmus)
        ocean &= ~pacific_side
    elif basin == "EP":
        lat_isthmus = 16.0 - 0.571 * (LON - 268.0)
        atlantic_side = (LON >= 255.0) & (LON < 285.0) & (LAT >= lat_isthmus)
        ocean &= ~atlantic_side
    return ocean


def create_5deg_grid(locations, month, basin):
    step = 5.0

    lat0, lat1, lon0, lon1 = BOUNDARIES_BASINS(basin)
    if basin == "NA":
        lonspace = np.linspace(lon0, 360.0, int(abs(lon0 - 360.0) / step) + 1)
    else:
        lonspace = np.linspace(lon0, lon1, int(abs(lon0 - lon1) / step) + 1)

    latspace = np.linspace(lat0, lat1, int(abs(lat0 - lat1) / step) + 1)

    lat_list = [
        locations[month][i][0]
        for i in range(len(locations[month]))
        if (
            lat0 <= locations[month][i][0] <= lat1
            and lon0 <= locations[month][i][1] <= lon1
        )
    ]
    lon_list = [
        locations[month][i][1]
        for i in range(len(locations[month]))
        if (
            lat0 <= locations[month][i][0] <= lat1
            and lon0 <= locations[month][i][1] <= lon1
        )
    ]

    df = pd.DataFrame({"Latitude": lat_list, "Longitude": lon_list})

    to_bin = lambda x: np.floor(x / step) * step
    df["latbin"] = df.Latitude.map(to_bin)
    df["lonbin"] = df.Longitude.map(to_bin)
    groups = df.groupby(["latbin", "lonbin"])
    count_df = pd.DataFrame({"count": groups.size()}).reset_index()
    counts = count_df["count"]
    latbin = groups.count().index.get_level_values("latbin")
    lonbin = groups.count().index.get_level_values("lonbin")
    count_matrix = np.zeros((len(latspace), int(abs(lon0 - lon1) / step) + 1))

    for lat, lon, count in zip(latbin, lonbin, counts):
        i = latspace.tolist().index(lat)
        j = lonspace.tolist().index(lon)
        count_matrix[i, j] = count

    return count_matrix


def create_1deg_grid(delta_count_matrix, basin, month):
    step = 5.0

    lat0, lat1, lon0, lon1 = BOUNDARIES_BASINS(basin)

    latspace = np.linspace(lat0, lat1, int(abs(lat0 - lat1) / step) + 1)
    lonspace = np.linspace(lon0, lon1, int(abs(lon0 - lon1) / step) + 1)

    xg = int(abs(lon1 - lon0))
    yg = int(abs(lat1 - lat0))
    xgrid, ygrid = np.mgrid[lon0 : lon1 : complex(0, xg), lat0 : lat1 : complex(0, yg)]
    points = []
    for i in range(len(lonspace)):
        for j in range(len(latspace)):
            points.append((lonspace[i], latspace[j]))

    values = np.reshape(delta_count_matrix.T, int(len(lonspace)) * int(len(latspace)))
    grid = griddata(points, values, (xgrid, ygrid), method="cubic")
    grid = np.transpose(grid)
    grid = np.flipud(grid)
    grid[grid < 0] = 0

    # OpenStreetMap-derived 1-degree ocean admissibility; mask local genesis weights.
    ocean = _genesis_ocean_mask_1deg(basin, grid.shape)
    grid[~ocean] = 0.0

    # ---- FIX: replace any remaining NaN with 0 ----
    grid = np.nan_to_num(grid, nan=0.0)

    plt.imshow(grid)
    plt.savefig("matrix" + str(basin) + str(month) + ".jpg", format="jpg")
    plt.close()

    return grid


def Change_genesis_locations_STORM():
    monthsall = {
        "EP": [6, 7, 8, 9, 10, 11],
        "NA": [6, 7, 8, 9, 10, 11],
        "NI": [4, 5, 6, 9, 10, 11],
        "SI": [1, 2, 3, 4, 11, 12],
        "SP": [1, 2, 3, 4, 11, 12],
        "WP": [5, 6, 7, 8, 9, 10, 11],
    }
    locations = np.load(
        os.path.join(__location__, "GEN_LOC.npy"), allow_pickle=True, encoding="latin1"
    ).item()

    for basin, idx in zip(["EP", "NA", "NI", "SI", "SP", "WP"], range(0, 6)):
        for month in monthsall[basin]:
            matrix_dict = create_5deg_grid(locations[idx], month, basin)
            genesis_grids = create_1deg_grid(matrix_dict, basin, month)
            np.savetxt(
                os.path.join(
                    __location__, "GRID_GENESIS_MATRIX_{}_{}.txt".format(idx, month)
                ),
                genesis_grids,
            )


# ---- FIX: Minimum genesis count threshold for phase-specific grids ----
MIN_GENESIS_FOR_PHASE_GRID = 5


def build_environmental_genesis_factor(basin, month, phase=None):
    """
    Build an environmental genesis favorability grid based on PI, VWS, and RH.

    Follows the Genesis Potential Index (GPI) logic of Camargo et al. (2007,
    doi:10.1175/JCLI4282.1) and Emanuel & Nolan (2004). The multiplicative
    form captures ENSO-driven spatial shifts in genesis far better than sparse
    observational counts alone.

    The environmental factor is:
        E = PI_term * VWS_term * RH_term

    where:
        PI_term  = clip((PI_ref - PI) / PI_scale, 0, ...)   [lower PI = more intense ceiling = favorable]
        VWS_term = exp(-alpha * VWS)                         [low shear = favorable]
        RH_term  = clip(RH / RH_ref, 0.2, 2.0)              [high RH = favorable]


    Returns a normalized 1-degree grid matching the basin dimensions,
    or None if no environmental fields are available.
    """

    lat0, lat1, lon0, lon1 = BOUNDARIES_BASINS(basin)
    xg = int(abs(lon1 - lon0))
    yg = int(abs(lat1 - lat0))

    # Try to load environmental fields
    has_any = False
    pi_field = vws_field = rh_field = None

    phase_str = phase if phase is not None else None

    # Load PI (thermodynamic or empirical)
    try:
        pi_global = load_monthly_field(
            __location__, "Monthly_mean_PI", month, phase=phase_str
        )
        # Extract basin region — PI is on global SST grid (721 x 1440, 0.25deg)
        lat_grid = np.linspace(90, -90, pi_global.shape[0])
        lon_grid = np.linspace(0, 359.75, pi_global.shape[1])
        lat_0i = np.abs(lat_grid - lat1).argmin()
        lat_1i = np.abs(lat_grid - lat0).argmin()
        lon_0i = np.abs(lon_grid - lon0).argmin()
        lon_1i = np.abs(lon_grid - lon1).argmin()
        pi_basin = pi_global[lat_0i:lat_1i, lon_0i:lon_1i]
        # Resample to 1-degree grid

        if pi_basin.shape[0] > 0 and pi_basin.shape[1] > 0:
            zy = yg / pi_basin.shape[0]
            zx = xg / pi_basin.shape[1]
            pi_field = zoom(pi_basin, (zy, zx), order=1)
            has_any = True
    except Exception:
        pass

    # Load VWS
    try:
        vws_global = load_monthly_field(
            __location__, "Monthly_mean_VWS", month, phase=phase_str
        )
        lat_grid = np.linspace(90, -90, vws_global.shape[0])
        lon_grid = np.linspace(0, 359.75, vws_global.shape[1])
        lat_0i = np.abs(lat_grid - lat1).argmin()
        lat_1i = np.abs(lat_grid - lat0).argmin()
        lon_0i = np.abs(lon_grid - lon0).argmin()
        lon_1i = np.abs(lon_grid - lon1).argmin()
        vws_basin = vws_global[lat_0i:lat_1i, lon_0i:lon_1i]
        if vws_basin.shape[0] > 0 and vws_basin.shape[1] > 0:
            zy = yg / vws_basin.shape[0]
            zx = xg / vws_basin.shape[1]
            vws_field = zoom(vws_basin, (zy, zx), order=1)
            has_any = True
    except Exception:
        pass

    # Load RH600
    try:
        rh_global = load_monthly_field(
            __location__, "Monthly_mean_RH600", month, phase=phase_str
        )
        lat_grid = np.linspace(90, -90, rh_global.shape[0])
        lon_grid = np.linspace(0, 359.75, rh_global.shape[1])
        lat_0i = np.abs(lat_grid - lat1).argmin()
        lat_1i = np.abs(lat_grid - lat0).argmin()
        lon_0i = np.abs(lon_grid - lon0).argmin()
        lon_1i = np.abs(lon_grid - lon1).argmin()
        rh_basin = rh_global[lat_0i:lat_1i, lon_0i:lon_1i]
        if rh_basin.shape[0] > 0 and rh_basin.shape[1] > 0:
            zy = yg / rh_basin.shape[0]
            zx = xg / rh_basin.shape[1]
            rh_field = zoom(rh_basin, (zy, zx), order=1)
            has_any = True
    except Exception:
        pass

    if not has_any:
        return None

    # Build environmental factor
    env = np.ones((yg, xg))

    if pi_field is not None:
        # PI is minimum central pressure — lower = more intense ceiling = more favorable
        # Normalize: favorable where PI is low (< ~980 hPa)
        pi_field = np.nan_to_num(pi_field, nan=1020.0)
        pi_term = np.clip((1020.0 - pi_field) / 60.0, 0.0, 3.0)
        # Ensure shape match
        pi_term = pi_term[: env.shape[0], : env.shape[1]]
        env[: pi_term.shape[0], : pi_term.shape[1]] *= pi_term

    if vws_field is not None:
        vws_field = np.nan_to_num(vws_field, nan=15.0)
        vws_term = np.exp(-0.10 * np.maximum(vws_field, 0.0))
        vws_term = vws_term[: env.shape[0], : env.shape[1]]
        env[: vws_term.shape[0], : vws_term.shape[1]] *= vws_term

    if rh_field is not None:
        rh_field = np.nan_to_num(rh_field, nan=50.0)
        # RH can be in fraction (0-1) or percent (0-100)
        if np.nanmax(rh_field) < 2.0:
            rh_field = rh_field * 100.0
        rh_term = np.clip(rh_field / 60.0, 0.2, 2.5)
        rh_term = rh_term[: env.shape[0], : env.shape[1]]
        env[: rh_term.shape[0], : rh_term.shape[1]] *= rh_term

    env = np.nan_to_num(env, nan=0.0, posinf=0.0, neginf=0.0)
    env[env < 0] = 0.0

    # Normalize
    s = env.sum()
    if s > 0:
        env = env / s

    return env


def _blend_genesis_with_env(genesis, env, label="", dump_dir=None):
    """
    Additive blend of observed genesis density with environmental (GPI) field.

    Pure multiplication zeros out GPI-favorable cells that lack observed genesis
    in 40 years — exactly the tail events a 10,000-year catalog must capture.
    Pure replacement ignores observational constraints and places genesis wherever
    the thermodynamics are favorable, including regions where synoptic-scale
    organization never occurs.

    The additive blend:
        final = (1 - w) * obs_normalized + w * env_normalized

    preserves the observed core while allowing genesis at unsampled but
    environmentally favorable locations.  The mixing weight w is computed
    adaptively as the fraction of GPI-favorable cells that have no observed
    genesis — larger when observations are sparse (NI, phase-specific grids),
    smaller when dense (NA pooled).

    Total genesis mass is preserved so the Poisson storm count is unaffected.

    Parameters
    ----------
    genesis : 2D array, observed genesis density (1-deg grid, possibly sparse)
    env : 2D array, environmental field (GPI or custom), same grid, normalized
    label : str, for logging
    dump_dir : str, Path, or None
        If provided, save inputs, outputs, and metadata to this directory:
            empirical.npy   the observed grid (post-cleaning)
            gpi.npy         the environmental/GPI grid (post-cleaning)
            blended.npy     the final mass-restored output
            metadata.json   {label, w, coverage, n_favorable, n_covered,
                             threshold, obs_nonzero, original_mass,
                             w_min, w_max, favorable_pct}
        Filenames are prefixed by `label` (sanitized) so multiple calls
        do not overwrite each other. Useful for verifying that the blend
        is doing what you expect on real data — load the four files and
        inspect the spatial structure.

    Returns
    -------
    blended : 2D array, same shape as genesis, with original total mass preserved
    """
    import json as _json
    from pathlib import Path as _Path

    rows = min(genesis.shape[0], env.shape[0])
    cols = min(genesis.shape[1], env.shape[1])
    obs = genesis[:rows, :cols].copy()
    gpi = env[:rows, :cols].copy()

    gpi = np.nan_to_num(gpi, nan=0.0)
    gpi[gpi < 0] = 0.0
    obs = np.nan_to_num(obs, nan=0.0)
    obs[obs < 0] = 0.0

    # Build a sanitized prefix early so we can also dump in the
    # early-exit branches below (no-blend cases are still informative).
    def _do_dump(blended_array, w_val, coverage_val, n_fav, n_cov, threshold_val, note):
        if dump_dir is None:
            return
        d = _Path(dump_dir)
        d.mkdir(parents=True, exist_ok=True)
        # Sanitize label: replace path-unfriendly chars
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
        prefix = f"{safe}__" if safe else ""
        np.save(d / f"{prefix}empirical.npy", obs)
        np.save(d / f"{prefix}gpi.npy", gpi)
        np.save(d / f"{prefix}blended.npy", blended_array)
        meta = {
            "label": label,
            "w": float(w_val) if w_val is not None else None,
            "coverage": float(coverage_val) if coverage_val is not None else None,
            "n_favorable": int(n_fav),
            "n_covered": int(n_cov),
            "favorable_threshold": float(threshold_val)
            if threshold_val is not None
            else None,
            "obs_nonzero": int((obs > 0).sum()),
            "obs_total_mass": float(obs.sum()),
            "gpi_total_mass": float(gpi.sum()),
            "favorable_pct_of_nonzero_gpi": 25.0,
            "w_min": 0.05,
            "w_max": 0.50,
            "shape": list(obs.shape),
            "note": note,
        }
        with open(d / f"{prefix}metadata.json", "w") as f:
            _json.dump(meta, f, indent=2)

    original_mass = obs.sum()
    if original_mass <= 0 or gpi.sum() <= 0:
        _do_dump(genesis, None, None, 0, 0, None, "no-op: empty obs or gpi")
        return genesis  # nothing to blend

    # Adaptive mixing weight: fraction of GPI-favorable cells unsampled by obs.
    # "Favorable" = top 75% of nonzero GPI cells (bottom 25% are marginal).
    gpi_nonzero = gpi[gpi > 0]
    if len(gpi_nonzero) < 5:
        _do_dump(
            genesis,
            None,
            None,
            len(gpi_nonzero),
            0,
            None,
            "no-op: too few nonzero GPI cells",
        )
        return genesis

    threshold = np.percentile(gpi_nonzero, 25)
    favorable_mask = gpi >= threshold
    observed_mask = obs > 0
    n_favorable = favorable_mask.sum()
    n_covered = (favorable_mask & observed_mask).sum()
    coverage = n_covered / n_favorable if n_favorable > 0 else 1.0

    # w = fraction of favorable space not covered by observations
    # Clamp to [0.05, 0.40] — at least 5% GPI contribution (even dense basins
    # have unsampled tail events), at most 40% (observations should dominate)
    w = np.clip(1.0 - coverage, 0.05, 0.50)

    # Normalize each component to unit sum before blending
    obs_norm = obs / obs.sum()
    gpi_norm = gpi / gpi.sum()

    blended = (1.0 - w) * obs_norm + w * gpi_norm
    blended = np.nan_to_num(blended, nan=0.0)
    blended[blended < 0] = 0.0

    # Restore original total mass
    if blended.sum() > 0:
        blended = blended * (original_mass / blended.sum())

    # Write back into full-size grid
    result = genesis.copy()
    result[:rows, :cols] = blended

    print(
        f"  {label}: w={w:.3f} (coverage={coverage:.3f}), "
        f"obs_nonzero={int(observed_mask.sum())}, "
        f"gpi_favorable={int(n_favorable)}"
    )

    _do_dump(
        result[:rows, :cols],
        w,
        coverage,
        int(n_favorable),
        int(n_covered),
        threshold,
        "ok",
    )

    return result


def Change_genesis_locations(idx_basin, months, genesis_weighting):

    basin_name = ["EP", "NA", "NI", "SI", "SP", "WP"]
    monthsall = {
        "EP": months[0],
        "NA": months[1],
        "NI": months[2],
        "SI": months[3],
        "SP": months[4],
        "WP": months[5],
    }
    genesis_mode = genesis_weighting

    locations = np.load(
        os.path.join(__location__, "GEN_LOC.npy"), allow_pickle=True, encoding="latin1"
    ).item()
    locations_phase = None
    phase_path = os.path.join(__location__, "GEN_LOC_PHASE.npy")
    if os.path.exists(phase_path):
        locations_phase = np.load(
            phase_path, allow_pickle=True, encoding="latin1"
        ).item()

    for ii in range(len(idx_basin)):
        idx = idx_basin[ii]
        basin = basin_name[idx]
        for month in monthsall[basin]:
            print("genesis grid for basin ", basin, "and month ", month)
            env_weight = None

            matrix_dict = create_5deg_grid(locations[idx], month, basin)
            genesis_grids = create_1deg_grid(matrix_dict, basin, month)
            genesis_empirical = np.array(genesis_grids, copy=True)

            np.savetxt(
                os.path.join(
                    __location__,
                    "GRID_GENESIS_EMPIRICAL_MATRIX_{}_{}.txt".format(idx, month),
                ),
                genesis_empirical,
            )

            if genesis_mode == "GPI-MIX":
                env_weight = compute_gpi_field(basin, month, phase=None)
                np.savetxt(
                    os.path.join(
                        __location__, "GRID_GPIMIX_MATRIX_{}_{}.txt".format(idx, month)
                    ),
                    env_weight,
                )
            elif genesis_mode == "GPI":
                genesis_grids = compute_gpi_field(basin, month, phase=None)
                np.savetxt(
                    os.path.join(
                        __location__, "GRID_GPI_MATRIX_{}_{}.txt".format(idx, month)
                    ),
                    genesis_grids,
                )
            elif genesis_mode != "EMPIRICAL":
                env_weight = build_environmental_genesis_factor(
                    basin, month, phase=None
                )
                np.savetxt(
                    os.path.join(
                        __location__, "GRID_ENVPI_MATRIX_{}_{}.txt".format(idx, month)
                    ),
                    env_weight,
                )

            # Additive blend: observed genesis + environmental prior
            if env_weight is not None:
                _dump_dir = os.environ.get("SIENA_BLEND_DUMP_DIR")
                genesis_grids = _blend_genesis_with_env(
                    genesis_grids,
                    env_weight,
                    label=f"pooled_{basin}_{month}",
                    dump_dir=_dump_dir,
                )

            np.savetxt(
                os.path.join(
                    __location__, "GRID_GENESIS_MATRIX_{}_{}.txt".format(idx, month)
                ),
                genesis_grids,
            )
            if locations_phase is not None:
                for phase in ["LN", "NEU", "EN"]:
                    phase_locs = locations_phase[idx][month].get(phase, [])

                    # ---- FIX: skip phase grid if too few genesis events ----
                    if len(phase_locs) < MIN_GENESIS_FOR_PHASE_GRID:
                        print(
                            f"  Skipping phase grid {basin}/{month}/{phase}: "
                            f"only {len(phase_locs)} events (min={MIN_GENESIS_FOR_PHASE_GRID})"
                        )
                        stale = os.path.join(
                            __location__,
                            "GRID_GENESIS_MATRIX_{}_{}_{}.txt".format(
                                idx, month, phase
                            ),
                        )
                        if os.path.exists(stale):
                            os.remove(stale)
                        continue

                    try:
                        phase_loc = {idx: {month: phase_locs}}
                        matrix_dict_phase = create_5deg_grid(
                            phase_loc[idx], month, basin
                        )
                        genesis_phase = create_1deg_grid(
                            matrix_dict_phase, basin, month
                        )
                        genesis_phase_empirical = np.array(genesis_phase, copy=True)
                        np.savetxt(
                            os.path.join(
                                __location__,
                                "GRID_GENESIS_EMPIRICAL_MATRIX_{}_{}_{}.txt".format(
                                    idx, month, phase
                                ),
                            ),
                            genesis_phase_empirical,
                        )

                        # Load phase-specific environmental weighting
                        env_phase = None
                        if genesis_mode == "GPI-MIX":
                            env_phase = compute_gpi_field(basin, month, phase=phase)
                        elif genesis_mode == "GPI":
                            genesis_phase = compute_gpi_field(basin, month, phase=phase)
                        elif genesis_mode != "EMPIRICAL":
                            env_phase = build_environmental_genesis_factor(
                                basin, month, phase=phase
                            )

                        # Additive blend: observed phase genesis + phase-specific GPI
                        if env_phase is not None:
                            _dump_dir = os.environ.get("SIENA_BLEND_DUMP_DIR")
                            genesis_phase = _blend_genesis_with_env(
                                genesis_phase,
                                env_phase,
                                label=f"phase_{phase}_{basin}_{month}",
                                dump_dir=_dump_dir,
                            )

                        np.savetxt(
                            os.path.join(
                                __location__,
                                "GRID_GENESIS_MATRIX_{}_{}_{}.txt".format(
                                    idx, month, phase
                                ),
                            ),
                            genesis_phase,
                        )
                    except Exception as e:
                        print(f"  Phase grid failed for {basin}/{month}/{phase}: {e}")
                        stale = os.path.join(
                            __location__,
                            "GRID_GENESIS_MATRIX_{}_{}_{}.txt".format(
                                idx, month, phase
                            ),
                        )
                        if os.path.exists(stale):
                            os.remove(stale)


##########################
#    GPI = Genesis Potential Intensity
##########################


def compute_gpi_field(basin, month, phase=None, env_year=None):
    """
        Compute the Genesis Potential Index following Emanuel & Nolan (2004)
        and Camargo et al. (2007, J. Climate, 20, 4819-4834).

        GPI = |10⁵ η|^(3/2) · (H/50)³ · (Vpot/70)³ · (1 + 0.1·VWS)⁻²

        Returns a 1-degree grid matching the basin dimensions, or None
        if required fields are missing.

    *Emanuel, K. A., & Nolan, D. S. (2004). Tropical cyclone activity and the global climate system.
        Preprints, 26th Conf. on Hurricanes and Tropical Meteorology, Miami, FL, Amer. Meteor. Soc., 240–241.
    *Camargo, S. J., Emanuel, K. A., & Sobel, A. H. (2007). Use of a Genesis Potential Index to Diagnose
        ENSO Effects on Tropical Cyclone Genesis. J. Climate, 20, 4819–4834. doi:10.1175/JCLI4282.1
    *Tippett, M. K., Camargo, S. J., & Sobel, A. H. (2011). A Poisson Regression Index for Tropical Cyclone
      Genesis and the Role of Large-Scale Vorticity in Genesis. J. Climate, 24, 2335–2357.

    Reference 3 is important because Tippett et al. (2011) showed that the vorticity term dominates
      GPI variability in the WP during ENSO — this directly supports why your current implementation
        (without vorticity) misses the primary mechanism.
    """

    lat0, lat1, lon0, lon1 = BOUNDARIES_BASINS(basin)
    xg = int(abs(lon1 - lon0))  # 1-degree grid
    yg = int(abs(lat1 - lat0))
    phase_str = phase if phase is not None else None

    # --- Load fields ---
    try:
        vort_global = load_field_with_year_fallback(
            __location__, "VORT850", month, phase=phase_str, env_year=env_year
        )
    except Exception:
        print(f"  GPI: Missing VORT850 for month={month}, phase={phase_str}")
        return None

    try:
        rh_global = load_field_with_year_fallback(
            __location__, "RH600", month, phase=phase_str, env_year=env_year
        )
    except Exception:
        print(f"  GPI: Missing RH600 for month={month}, phase={phase_str}")
        return None

    try:
        vpot_global = load_field_with_year_fallback(
            __location__, "VMAX_PI", month, phase=phase_str, env_year=env_year
        )
    except Exception:
        print(f"  GPI: Missing VMAX_PI for month={month}, phase={phase_str}")
        return None

    try:
        vws_global = load_field_with_year_fallback(
            __location__, "VWS", month, phase=phase_str, env_year=env_year
        )
    except Exception:
        print(f"  GPI: Missing VWS for month={month}, phase={phase_str}")
        return None

    # --- Extract basin region and resample to 1-degree ---
    def _extract_and_resample(field_global, target_rows, target_cols):
        """Extract basin sub-region from a global field, resample to target grid."""
        nlat, nlon = field_global.shape
        lat_grid = np.linspace(90, -90, nlat)
        lon_grid = np.linspace(0, 360 * (nlon - 1) / nlon, nlon)
        lat_0i = np.abs(lat_grid - lat1).argmin()
        lat_1i = np.abs(lat_grid - lat0).argmin()
        lon_0i = np.abs(lon_grid - lon0).argmin()
        lon_1i = np.abs(lon_grid - lon1).argmin()
        sub = field_global[lat_0i:lat_1i, lon_0i:lon_1i]
        if sub.shape[0] == 0 or sub.shape[1] == 0:
            return None
        zy = target_rows / sub.shape[0]
        zx = target_cols / sub.shape[1]
        return zoom(sub, (zy, zx), order=1)

    vort = _extract_and_resample(vort_global, yg, xg)
    rh = _extract_and_resample(rh_global, yg, xg)
    vpot = _extract_and_resample(vpot_global, yg, xg)
    vws = _extract_and_resample(vws_global, yg, xg)

    if any(f is None for f in [vort, rh, vpot, vws]):
        return None

    # --- Compute GPI ---
    # Absolute vorticity = relative vorticity + Coriolis
    lat_1d = np.linspace(lat1, lat0, yg)  # top to bottom
    f_coriolis = 2.0 * 7.2921e-5 * np.sin(np.deg2rad(lat_1d))
    f_2d = f_coriolis[:, None] * np.ones((yg, xg))
    eta = np.abs(vort + f_2d)
    # eta = np.maximum(eta, 2e-6)  # floor near equator
    # Replace line 687-688 with:
    eta = np.minimum(eta, 5e-5)  # Tippett 2011 clipping
    eta = np.maximum(eta, 1e-7)  # avoid zero

    # RH handling (could be fraction or %)
    rh = np.nan_to_num(rh, nan=50.0)
    if np.nanmax(rh) < 2.0:
        rh = rh * 100.0

    vpot = np.nan_to_num(vpot, nan=0.0)
    vws = np.nan_to_num(vws, nan=15.0)

    # GPI = |10⁵ η|^1.5 · (H/50)³ · (Vpot/70)³ · (1 + 0.1·VWS)⁻²
    vort_term = (1e5 * eta) ** 1.5
    rh_term = (np.clip(rh, 1.0, 100.0) / 50.0) ** 3
    pi_term = (np.clip(vpot, 0.0, 120.0) / 70.0) ** 3
    shear_term = (1.0 + 0.1 * np.clip(vws, 0.0, 50.0)) ** (-2)

    LAT, LON = basin_cell_centers(basin, yg, xg)

    gpi = vort_term * rh_term * pi_term * shear_term
    gpi = np.nan_to_num(gpi, nan=0.0, posinf=0.0, neginf=0.0)
    gpi[gpi < 0] = 0.0

    # Apply land/ocean mask before this if you have it available here.

    lat_bounds = GPI_GENESIS_LAT_BOUNDS.get(basin)
    if lat_bounds is not None:
        lat_min, lat_max = lat_bounds
        gpi[(LAT < lat_min) | (LAT > lat_max)] = 0.0

    ocean = _genesis_ocean_mask_1deg(basin, gpi.shape)
    gpi[~ocean] = 0.0

    s = gpi.sum()
    if s <= 0:
        return None

    return gpi / s


##################################################
# ####   GLM    FITTING   ####
##################################################
from src.catmosphere_storm.genesis import genesis_dataset as gd
from pathlib import Path


START_YEAR = int(os.environ.get("STORM_GENESIS_FIRST_YEAR", "1980"))
END_YEAR = int(os.environ.get("STORM_GENESIS_LAST_YEAR", "2025"))

from src.catmosphere_storm.intensity.environmental import BASIN_NAMES
from src.catmosphere_storm.genesis import genesis_matrix as gm
import statsmodels.api as sm
import statsmodels.formula.api as smf


def _formula_for_basin(basin: str, soft_regions: dict) -> str:
    terms = [f"w_{r}" for r in soft_regions[basin] if r != gd.REGION_REFERENCE[basin]]
    if basin == "NA":
        return (
            "genesis_count ~ C(month) + z_pi + z_rh600 + z_vws + z_eta_clip "
            + (" + " + " + ".join(terms) if terms else "")
            + " + rsst"
        )
    if basin == "WP":
        return (
            "genesis_count ~ z_pi + z_rh600 + z_vws + z_eta_clip"
            + (" + " + " + ".join(terms) if terms else "")
            + " + z_eio_dynamic"
        )
    if basin == "EP":
        return "genesis_count ~ z_pi + z_rh600 + z_vws + z_eta_clip + rsst_bis" + (
            " + " + " + ".join(terms) if terms else ""
        )
    if basin == "NI":
        return "genesis_count ~ C(ni_season) + C(region) + z_eta_clip + z_vws + z_rh600 + z_pi"
    if basin == "SI":
        return "genesis_count ~ z_pi + z_rh600 + z_vws + z_eta_clip " + (
            " + " + " + ".join(terms) if terms else ""
        )
    if basin == "SP":
        return (
            "genesis_count ~ z_pi:w_central_south_pacific + z_pi:w_eastern_south_pacific"
            " + z_vws + z_eta_clip + w_eastern_south_pacific + z_pi"
            " + roni_ond_standardized:w_eastern_south_pacific"
        )
    raise ValueError(basin)


from pathlib import Path
import statsmodels.api as sm
import joblib


def genesis_glm_fitting(
    idx_basin, months, period: tuple, *, save_prepared: bool = True
):
    """
    Fit a Poisson regression model for each basin using the preprocessed data.

    Parameters
    ----------
    idx_basin : list of int
        Indices of basins to process (0=EP, 1=NA, 2=NI, 3=SI, 4=SP, 5=WP).
    months : list of list of int
        List of months for each basin to include in the model fitting.
    save_prepared : bool, optional
        If True, save the fitted models and related data to disk for later use in sampling.

    Returns
    -------
    dict
        A dictionary containing the fitted models, training and testing datasets,
        scalers, and soft region weights for each basin.


    Notes
    -------
        Save the fitted models and related data to disk for later use in the sampling
    """

    basins = [BASIN_NAMES[i] for i in idx_basin]

    config_basins = {
        b: gd.GenesisConfig(
            basin=b,
            start_year=period[0],
            end_year=period[1],
            first_test_year=period[1] + 1,  # production fit: use ALL historical years
        )
        for b in basins
    }

    genesis_all = gd.load_first_ts_genesis(Path(__location__), basins)
    coarse_exposure = {basin: gd.build_osm_exposure(basin) for basin in basins}

    # Genesis boundaries are narrower than full storm/track boundaries by design.
    # Never compare against gm._genesis_ocean_mask_1deg(basin, shape): it uses
    # BOUNDARIES_BASINS (track bounds), so those grid rows represent other latitudes.

    for basin, ex in coarse_exposure.items():
        assert ex.attrs["coarse_max_land_fraction"] == gd.MAX_GENESIS_COARSE_LAND_FRAC
        assert ex.attrs["genesis_bounds"] == list(config_basins[basin].bounds)
        assert ex.eligible_area_km2.min().item() >= 0
        assert not bool((ex.eligible_fraction > ex.raw_ocean_fraction + 1e-5).any())
        print(
            f"{basin}: {ex.sizes['latitude']}x{ex.sizes['longitude']}; "
            f"{int(ex.ocean_valid.sum())} valid cells; "
            f"{ex.eligible_area_km2.sum().item():,.0f} eligible km²; "
            f"OSM SHA {ex.attrs['osm_sha256'][:12]}"
        )

    event_audit, genesis = gd.audit_genesis(genesis_all, coarse_exposure, config_basins)

    env_1deg = {}
    for basin, cfg in config_basins.items():
        print("Loading", basin, "...", flush=True)
        env_1deg[basin] = gd.load_basin_environment(
            os.path.join(__location__, "env_yearly"),
            cfg,
        )

    climate_extra = {b: None for b in basins}
    for basin in ("NA", "EP"):
        if basin in basins:
            yearly_sst = gd.yearly_relative_sst(
                os.path.join(__location__, "env_yearly"), config_basins[basin]
            )
            climate_extra[basin] = gd.na_ep_climate_monthly(
                yearly_sst, config_basins[basin]
            )
    if "WP" in basins:
        climate_extra["WP"] = gd.wp_eio_dynamic(
            os.path.join(__location__, "Monthly_mean_SST.nc"), config_basins["WP"]
        )
    if "SP" in basins:
        from src.catmosphere_storm.genesis.genesis_complementary import sp_roni_from_proxy

        sp_mode = os.environ.get("STORM_SP_RONI_MODE", "era5_proxy").strip().lower()
        if sp_mode not in ("official", "calibrated_proxy", "era5_proxy"):
            raise ValueError(f"Invalid STORM_SP_RONI_MODE={sp_mode!r}")
        if sp_mode == "era5_proxy":
            climate_extra["SP"] = sp_roni_from_proxy(__location__, config_basins["SP"])
        else:
            climate_extra["SP"] = gd.sp_roni_monthly(
                os.path.join(__location__, "roni.csv"), config_basins["SP"]
            )

    model_df = {}
    for basin, cfg in config_basins.items():
        df = gd.build_model_table(
            env_1deg[basin],
            coarse_exposure[basin],
            genesis[basin],
            cfg,
            extra=climate_extra[basin],
        )
        model_df[basin] = df

    train, test, scalers, soft_regions = {}, {}, {}, {}
    for basin, cfg in config_basins.items():
        df = model_df[basin]
        if basin in ("NA", "WP", "EP", "SI", "SP"):
            df, soft_regions[basin] = gd.smooth_region_weights(
                df, coarse_exposure[basin], cfg, sigma=3.0
            )
        else:
            soft_regions[basin] = []
        model_df[basin] = df
        train[basin], test[basin], scalers[basin] = gd.standardize_train_test(df, cfg)

    formulas = {basin: _formula_for_basin(basin, soft_regions) for basin in basins}
    for basin, form in formulas.items():
        print(basin, "->", form)

    models = {}
    for basin in basins:
        models[basin] = smf.glm(
            formula=formulas[basin],
            data=train[basin],
            family=sm.families.Poisson(),
            offset=train[basin].log_exposure,
        ).fit()

    if save_prepared:
        target = Path(__location__) / "genesis_prepared"
        target.mkdir(parents=True, exist_ok=True)

        for basin in basins:
            model = models[basin]
            # With a free intercept Poisson MLE must match the training total.
            n_pred = gd.predict_cell_counts(model, train[basin]).sum()
            n_obs = train[basin].genesis_count.sum()
            if not np.isclose(n_pred, n_obs, rtol=1e-5, atol=1e-3):
                raise AssertionError(
                    f"{basin}: training calibration {n_pred} != {n_obs}"
                )

            model.save(target / f"glm_{basin}.pkl")
            reg_fields = {}
            if basin in ("NA", "WP", "EP", "SI", "SP"):
                reg_fields, _ = gd.static_region_weights(
                    coarse_exposure[basin], config_basins[basin], sigma=3.0
                )
            np.savez_compressed(
                target / f"regional_weights_{basin}.npz",
                **reg_fields,
            )
            meta = {
                "scalers": scalers[basin],
                "formula": formulas[basin],
                "active_months": list(config_basins[basin].active_months),
                "genesis_bounds": list(config_basins[basin].bounds),
                "eta_clip": gd.ETA_CLIP[basin],
                "region_sigma": 3.0,
                "osm_sha256": coarse_exposure[basin].attrs["osm_sha256"],
                "fit_period": [int(period[0]), int(period[1])],
                "area_unit_km2": config_basins[basin].area_unit_km2,
                "reference_month_days": config_basins[basin].reference_month_days,
            }
            if basin in ("WP", "SP"):
                from src.catmosphere_storm.genesis.genesis_complementary import load_reference

                monthly_ref = load_reference(__location__)
                # if monthly_ref["historical_period"] != [int(period[0]), int(period[1])]:
                #     raise ValueError(
                #         "Monthly climate reference historical period does not match GLM fitting period; rerun MASTER_climatology"
                #     )
                if basin == "WP":
                    meta["eio_monthly_climatology"] = monthly_ref[
                        "eio_monthly_climatology"
                    ]
                if basin == "SP":
                    meta["roni_mode"] = sp_mode
                    meta["roni_variance_factor"] = monthly_ref["roni_variance_factor"]
                    meta["roni_proxy_to_official"] = monthly_ref[
                        "roni_proxy_to_official"
                    ]
                    if (
                        sp_mode == "calibrated_proxy"
                        and monthly_ref["roni_proxy_to_official"] is None
                    ):
                        raise ValueError(
                            "SP calibrated_proxy requested but no overlap with roni.csv"
                        )
                    print(f"[GLM SP] fitted RONI source: {sp_mode}")
            meta["monthly_component_version"] = 2
            joblib.dump(meta, target / f"metadata_{basin}.joblib")
            coarse_exposure[basin].to_netcdf(
                target / f"osm_genesis_exposure_{basin}_1deg.nc"
            )
        print("Saved:", target)
    return models
