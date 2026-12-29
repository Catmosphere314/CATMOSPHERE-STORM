"""Precompute and query a global, radius-averaged land fraction.

The global generator uses a fast spherical, area-weighted raster approximation:
source grid-cell centres inside a geodesic circle are included, and each
cell is weighted by its spherical area. Its spatial accuracy is limited by
THE INPUT land-sea mask (not the output sampling resolution).

`make_land_fraction` retains a much slower local LAEA/Shapely method for
spot-checking coastal samples against the raster approximation.

Output coordinates: latitude increasing (south to north), longitude in
[0, 360), cyclic at 360. Output is a NetCDF file with a float32 field.
"""

from __future__ import annotations

from functools import lru_cache
import warnings
import numpy as np
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0088


def _cell_edges(
    x: np.ndarray, *, clip: tuple[float, float] | None = None
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError(
            "Coordinate must be a strictly increasing one-dimensional grid"
        )
    edges = np.r_[
        x[0] - (x[1] - x[0]) / 2, (x[1:] + x[:-1]) / 2, x[-1] + (x[-1] - x[-2]) / 2
    ]
    if clip is not None:
        edges = np.clip(edges, *clip)
    return edges



def _window_sum(
    prefix: np.ndarray,
    grid_lon: np.ndarray,
    target_lon: np.ndarray,
    halfwidth_deg: float,
) -> np.ndarray:
    """Fast cyclic sum of regular longitude cells in a window around targets."""
    if halfwidth_deg >= 180.0 - 1e-8:
        return np.full(target_lon.shape, prefix[-1], dtype=np.float64)
    left = (target_lon - halfwidth_deg) % 360
    right = (target_lon + halfwidth_deg) % 360
    a = np.searchsorted(grid_lon, left, side="left")
    b = np.searchsorted(grid_lon, right, side="right")
    return prefix[b] - prefix[a] + np.where(b < a, prefix[-1], 0.0)


def _compute_area_weighted(
    lat_in: np.ndarray,
    lon_in: np.ndarray,
    mask: np.ndarray,
    lat_out: np.ndarray,
    lon_out: np.ndarray,
    radius_km: float,
) -> np.ndarray:
    """Spherical-cap area-weighted convolution, sampled on regular output grid.

    Includes input CELL CENTRES inside the great-circle circle; source cell
    area is weighted using sin(latitude_edge). No Shapely per output point.
    """
    if radius_km <= 0 or radius_km > 3000:
        raise ValueError("radius_km must be in (0, 3000]")
    if np.nanmax(np.diff(lat_in)) > 0.3 or 360 / len(lon_in) > 0.3:
        warnings.warn(
            "Coarse input land mask may yield inaccurate small-island and coastline fractions",
            stacklevel=2,
        )
    theta = radius_km / EARTH_RADIUS_KM
    cos_theta = np.cos(theta)
    lat_edges = np.deg2rad(_cell_edges(lat_in, clip=(-90.0, 90.0)))
    area_weight = np.diff(np.sin(lat_edges))
    lat_radians = np.deg2rad(lat_in)
    sin_lat, cos_lat = np.sin(lat_radians), np.cos(lat_radians)
    out = np.empty((len(lat_out), len(lon_out)), dtype=np.float32)

    @lru_cache(maxsize=128)
    def cumulative_for_row(j: int):
        row = mask[j]
        valid = np.isfinite(row)
        land = np.where(valid, row, 0).astype(np.float64)
        return (
            np.r_[0, np.cumsum(land)],
            np.r_[0, np.cumsum(valid.astype(np.float64))],
        )

    lat_radius = np.rad2deg(theta)
    for i, phi_deg in enumerate(lat_out):
        phi = np.deg2rad(phi_deg)
        # Indices of source cell centres within latitudinal extent of disc.
        lo = np.searchsorted(lat_in, phi_deg - lat_radius, side="left")
        hi = np.searchsorted(lat_in, phi_deg + lat_radius, side="right")
        land_area = np.zeros(len(lon_out), dtype=np.float64)
        valid_area = np.zeros(len(lon_out), dtype=np.float64)
        sin_p, cos_p = np.sin(phi), np.cos(phi)
        for j in range(lo, hi):
            denom = cos_p * cos_lat[j]
            if abs(denom) < 1e-12:
                halfwidth = 180.0 if (sin_p * sin_lat[j]) >= cos_theta else -1.0
            else:
                c = (cos_theta - sin_p * sin_lat[j]) / denom
                if c >= 1.0:
                    continue
                halfwidth = 180.0 if c <= -1 else np.rad2deg(np.arccos(c))
            if halfwidth < 0:
                continue
            pref_land, pref_valid = cumulative_for_row(j)
            w = area_weight[j]
            land_area += w * _window_sum(pref_land, lon_in, lon_out, halfwidth)
            valid_area += w * _window_sum(pref_valid, lon_in, lon_out, halfwidth)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[i] = np.where(valid_area > 0, land_area / valid_area, np.nan)
    # Due to floating point summation, very small excursions outside [0,1]
    return np.clip(out, 0, 1)




def _spherical_xyz(lat, lon):
    """Convert latitude/longitude to unit-sphere coordinates."""
    phi = np.deg2rad(lat)
    lam = np.deg2rad(lon)

    return np.column_stack(
        [
            np.cos(phi) * np.cos(lam),
            np.cos(phi) * np.sin(lam),
            np.sin(phi),
        ]
    )


def _compute_distance_to_land(
    lat_in: np.ndarray,
    lon_in: np.ndarray,
    mask: np.ndarray,
    lat_out: np.ndarray,
    lon_out: np.ndarray,
    signed: bool = True,
    threshold: float = 0.5,
    block_rows: int = 32,
    workers: int = -1,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Compute distance to land on a spherical Earth.

    Distances are computed to the nearest source cell centre
    belonging to the opposite surface type.

    Args:
    lat_in, lon_in : np.ndarray
        Source grid coordinates. Latitude must be ascending, and longitude must be regular and globally periodic,
        without a duplicated endpoint.
    mask : np.ndarray
        Source land mask: 0 = water, 1 = land. Fractional masks are classified using threshold.
    lat_out, lon_out : np.ndarray
        Output grid coordinates in degrees.
    signed : bool
        False: zero inland, positive offshore.
        True: negative inland, positive offshore.
    threshold : float
        Minimum mask value classified as land.
    block_rows : int
        Number of output latitude rows processed together.
    workers : int
        Number of KDTree query workers (-1 = all cores).
    out : np.ndarray or None
        allow to directly write to the memory-mapped array.


    Returns
    -------
    np.ndarray
        Distance in kilometres, float32, with dimensions
        (len(lat_out), len(lon_out)).
    """
    lat_in = np.asarray(lat_in)
    lon_in = np.asarray(lon_in)
    lat_out = np.asarray(lat_out)
    lon_out = np.asarray(lon_out)
    mask = np.asarray(mask)

    if mask.shape != (len(lat_in), len(lon_in)):
        raise ValueError("Mask shape does not match source grid")

    if np.any(np.diff(lat_in) <= 0):
        raise ValueError("lat_in must be strictly increasing")

    dlon = 360.0 / len(lon_in)

    if not np.allclose(np.diff(lon_in), dlon):
        raise ValueError("lon_in must be regular and periodic")

    if block_rows < 1:
        raise ValueError("block_rows must be positive")

    valid = np.isfinite(mask)
    land = valid & (mask >= threshold)

    shape = (len(lat_out), len(lon_out))

    if out is None:
        out = np.full(shape, np.nan, dtype=np.float32)
    else:
        if out.shape != shape:
            raise ValueError("Output array shape mismatch")
        if not np.issubdtype(out.dtype, np.floating):
            raise ValueError("Output array must have a floating dtype")

        out.fill(np.nan)

    # Determine which source raster cells contain output points.
    lat_edges = 0.5 * (lat_in[:-1] + lat_in[1:])

    lat_idx = np.searchsorted(lat_edges, lat_out)

    lon_idx = np.floor(((lon_out - lon_in[0]) % 360.0) / dlon + 0.5).astype(
        np.int64
    ) % len(lon_in)

    def query_surface(target_mask, query_land, sign):
        """Query distances to one surface type."""
        j, k = np.nonzero(target_mask)
        if len(j) == 0:
            return

        tree = cKDTree(_spherical_xyz(lat_in[j], lon_in[k]))
        del j, k

        for start in range(0, len(lat_out), block_rows):
            stop = min(start + block_rows, len(lat_out))
            block_mask = mask[
                np.ix_(
                    lat_idx[start:stop],
                    lon_idx,
                )
            ]

            selection = np.isfinite(block_mask) & (
                (block_mask >= threshold) == query_land
            )
            r, c = np.nonzero(selection)

            if len(r) == 0:
                continue

            xyz = _spherical_xyz(
                lat_out[start + r],
                lon_out[c],
            )

            chord, _ = tree.query(
                xyz,
                k=1,
                workers=workers,
            )

            distance = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))
            out[start + r, c] = (sign * distance).astype(np.float32)

    # Offshore: distance to nearest land cell centre.
    query_surface(
        target_mask=land,
        query_land=False,
        sign=1.0,
    )

    if signed:
        # Inland: negative distance to nearest water cell centre.
        query_surface(
            target_mask=valid & ~land,
            query_land=True,
            sign=-1.0,
        )
    else:
        # Unsigned distance is zero over land.
        for i, j in enumerate(lat_idx):
            out[i, land[j, lon_idx]] = 0.0

    return out

