"""Reassemble the raw GLM climate predictor from chosen monthly environments.

Inputs are small SST-derived monthly components saved *before* aggregation.
NA, EP: same July--October day-weighted index in all basin genesis months.
WP: month-dependent three-month trailing EIO anomaly.
SP: OND series of the season BEGINNING in Oct (applies through next Jun).

SP modes: 'official' is an exact historical-only match to the GLM trained on
roni.csv; 'calibrated_proxy' uses exact history whenever possible and an
ERA5-to-official calibrated transfer for hybrids; 'era5_proxy' always uses
an ERA5-defined index and MUST be paired with a GLM refitted on that index.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Mapping
import calendar
import json

import numpy as np

MONTHLY_STEMS = {
    "NA": "RSST_MONTH_NA",
    "EP": "RSST_BIS_MONTH_EP",
    "WP": "EIO_ANOM_MONTH_WP",
    "SP": "RONI_REL_MONTH_SP",
}


def component_path(root: str | Path, basin: str, year_id: int, month: int) -> Path:
    return (
        Path(root)
        / "complementary_features_env_years"
        / f"{MONTHLY_STEMS[basin]}_{int(year_id)}_{int(month)}.npy"
    )


@lru_cache(maxsize=10000)
def _read_component(path_str: str) -> float:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Missing monthly GLM climate component: {path}")
    arr = np.load(path, allow_pickle=False)
    if arr.size != 1 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid scalar monthly component: {path}")
    # Refuse files from the obsolete PRE-aggregated scheme if a provenance
    # marker exists, while supporting hand-written numeric fixtures in tests.
    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("component_version") != 2:
            raise ValueError(
                f"Outdated component: {path}; regenerate with MASTER_climatology"
            )
    return float(arr.item())


def load_component(root: str | Path, basin: str, year_id: int, month: int) -> float:
    return _read_component(str(component_path(root, basin, year_id, month)))


def assemble_index(
    root: str | Path,
    basin: str,
    month: int,
    env_years: Mapping[int, int],
    *,
    sp_mode: str = "era5_proxy", # to check
    reference: Mapping | None = None,
    roni_variance_factor: float | None = None,
) -> float | None:
    """Assemble RAW, *not standardized*, model predictor for one target month.

    Note: env_years must include extra months not necessarily in the active
    genesis season (JASO for NA/EP, trailing months for WP, OND for SP).
    """
    month = int(month)
    if not 1 <= month <= 12:
        raise ValueError(month)
    if basin in ("NI", "SI"):
        return None
    if basin not in MONTHLY_STEMS:
        raise ValueError(basin)

    if basin in ("NA", "EP"):
        months = (7, 8, 9, 10)
        weights = [calendar.monthrange(2001, m)[1] for m in months]
    elif basin == "WP":
        months = tuple(((month - lag - 1) % 12) + 1 for lag in (2, 1, 0))
        weights = (1, 1, 1)
    else:
        months = (10, 11, 12)
        weights = (1, 1, 1)
        if sp_mode not in ("official", "calibrated_proxy", "era5_proxy"):
            raise ValueError(f"Unknown SP RONI mode: {sp_mode}")

    selected = []
    for m in months:
        year = env_years.get(m, env_years.get(str(m)))
        if year is None:
            raise KeyError(
                f"{basin}: missing year for monthly climate index component {m}"
            )
        selected.append(int(year))

    if basin == "SP":
        if reference is None:
            from src.catmosphere_storm.genesis.genesis_complementary import load_reference

            reference = load_reference(root)
        official = reference.get("roni_official_ond", {})
        if (
            sp_mode in ("official", "calibrated_proxy")
            and len(set(selected)) == 1
            and str(selected[0]) in official
        ):
            return float(official[str(selected[0])])
        if sp_mode == "official":
            raise ValueError(
                "SP original GLM uses official OND RONI, unavailable for a hybrid "
                "forecast/historical OND. Set STORM_SP_RONI_MODE=calibrated_proxy "
                "during preprocessing and refit metadata, or fit SP on era5_proxy. "
                f"OND selected years: {selected}"
            )

    values = np.array(
        [load_component(root, basin, yr, m) for yr, m in zip(selected, months)],
        dtype=np.float64,
    )
    result = float(np.average(values, weights=weights))
    if basin == "SP":
        scale = (
            roni_variance_factor
            if roni_variance_factor is not None
            else reference.get("roni_variance_factor")
        )
        if scale is None or not np.isfinite(scale) or float(scale) <= 0:
            raise ValueError("SP: missing ERA5 RONI variance adjustment")
        result *= float(scale)
        if sp_mode == "calibrated_proxy":
            fit = reference.get("roni_proxy_to_official")
            if fit is None or fit.get("n_years", 0) < 10:
                raise ValueError(
                    "SP: cannot use calibrated hybrid RONI without calibration against roni.csv"
                )
            result = float(fit["intercept"] + fit["slope"] * result)
    if not np.isfinite(result):
        raise ValueError(f"Non-finite {basin} climate index after scenario assembly")
    return result
