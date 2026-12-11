"""Environmental grids for coordinate awareness."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator


GLOBAL_LATITUDES = np.arange(90.0, -90.25, -0.25)

GLOBAL_LONGITUDES = np.arange(0.0, 360.0, 0.25)

GLOBAL_GRID_SHAPE = (721, 1440)


# =========================================================================
# Regridding
# =========================================================================


def regrid_to_025(field, src_lats, src_lons, dst_lats=None, dst_lons=None):
    """Bilinear interpolation on a global periodic longitude grid."""

    if dst_lats is None:
        dst_lats = np.arange(90, -90.25, -0.25)
    if dst_lons is None:
        dst_lons = np.arange(0, 360, 0.25)

    field = np.asarray(field)
    src_lats = np.asarray(src_lats, dtype=float)
    src_lons = np.asarray(src_lons, dtype=float) % 360

    # Ascending latitude for RegularGridInterpolator
    if src_lats[0] > src_lats[-1]:
        src_lats = src_lats[::-1]
        field = field[::-1, :]

    # Sort longitude and remove a duplicate 0/360 endpoint
    order = np.argsort(src_lons)
    src_lons = src_lons[order]
    field = field[:, order]

    src_lons, unique_idx = np.unique(src_lons, return_index=True)
    field = field[:, unique_idx]

    # Only use periodic extension for full-longitude coverage
    gaps = np.diff(np.r_[src_lons, src_lons[0] + 360])
    if gaps.max() > 1.5 * np.median(gaps):
        raise ValueError("Source longitude grid is not globally continuous")

    # Extend periodically across the 0/360 boundary
    lon_ext = np.r_[
        src_lons[-1] - 360,
        src_lons,
        src_lons[0] + 360,
    ]
    field_ext = np.concatenate(
        [field[:, -1:], field, field[:, :1]],
        axis=1,
    )

    interpolator = RegularGridInterpolator(
        (src_lats, lon_ext),
        field_ext,
        bounds_error=False,
        fill_value=np.nan,
    )

    lat_grid, lon_grid = np.meshgrid(dst_lats, dst_lons, indexing="ij")

    return interpolator((lat_grid, lon_grid % 360))
