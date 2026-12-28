"""Reproducible, basin-coherent climate scenario selection for CATMOSPHERE V1.

This module is deliberately independent of GenesisGLMSampler and the downstream
storm model. Swap `select_continuation_season` to introduce a PCA or analogue
selection method without modifying the simulation worker.

A 'season_year' is the calendar year in which the basin season BEGINS.
NA/EP/WP/NI use a January start, SI uses September, SP uses October.
The cross-calendar convention is a choice and should be checked against each
basin's final fitted genesis-month list before production use.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

SEASON_START_MONTH = {
    "NA": 1,
    "EP": 1,
    "WP": 1,
    "NI": 1,
    "SI": 9,
    "SP": 10,
}

BASIC_FIELDS = ("VMAX_PI", "RH600", "VWS", "VORT850", "SST", "MSLP", "PI")


def source_calendar_year(season_year: int, month: int, basin: str) -> int:
    """Actual year for a source month within a coherent basin season."""
    if basin not in SEASON_START_MONTH:
        raise ValueError(f"Unknown basin: {basin}")
    if not 1 <= int(month) <= 12:
        raise ValueError(f"Invalid month: {month}")
    return int(season_year) + int(int(month) < SEASON_START_MONTH[basin])


def coherent_env_years(
    season_year: int, basin: str, months: Sequence[int]
) -> dict[int, int]:
    """Dictionary compatible with TC_movement / TC_pressure env_years."""
    return {int(m): source_calendar_year(season_year, m, basin) for m in months}


def scenario_id(loop_index: int, local_year: int, years_per_loop: int) -> int:
    """Same synthetic climate ID across all basins for one run."""
    if (
        min(loop_index, local_year) < 0
        or years_per_loop < 1
        or local_year >= years_per_loop
    ):
        raise ValueError("Invalid loop/year indices")
    return int(loop_index) * int(years_per_loop) + int(local_year)


def independent_seed(seed: int, *parts: object) -> int:
    """Stable across processes (unlike Python's randomized hash())."""
    b = "|".join(map(str, (int(seed), *parts))).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "big")


def climate_rng(
    global_seed: int, sid: int, member: int | None = None
) -> np.random.Generator:
    """Shared across basins, distinct across synthetic years/forecast members."""
    return np.random.default_rng(independent_seed(global_seed, "climate", sid, member))


def storm_seed(
    global_seed: int, sid: int, basin: str, member: int | None = None
) -> int:
    """Independent within-basin storm/track random stream."""
    return independent_seed(global_seed, "storm", sid, basin, member) % (2**32)


def uniformly_select_year(candidates: Sequence[int], rng: np.random.Generator) -> int:
    eligible = sorted(set(map(int, candidates)))
    if not eligible:
        raise ValueError("Empty eligible historical season pool")
    return int(eligible[int(rng.integers(len(eligible)))])


@dataclass(frozen=True)
class ContinuationContext:
    """Future selector can inspect member forecast/observed climate summary."""

    member_id: int | None = None
    init_date: str | None = None
    # Add e.g. PCA vector, endpoint fields, covariance/normalization references
    # to the V2 selector implementation. The V1 uniform policy ignores them.


def select_continuation_season(
    candidates: Sequence[int],
    context: ContinuationContext,
    rng: np.random.Generator,
    *,
    method: str = "uniform",
) -> int:
    """Stable API for V1 uniform / later PCA analogue selection."""
    if method == "uniform":
        return uniformly_select_year(candidates, rng)
    raise NotImplementedError(
        f"Unknown continuation method {method!r}; implement it here, not in MASTER_storm_parallel"
    )


def build_forecast_mapping(
    forecast_cfg: Mapping,
    basin: str,
    required_months: Sequence[int],
    continuation_season: int,
) -> tuple[dict[int, int], dict[int, str]]:
    """Combine observed, member forecast and coherent historical continuation.

    Requires a time-aware config with `lead_months` and `forecast_env_year`,
    as saved by the companion MASTER_forecast_fields patch. Calendar-year
    interpretation is basin-aware; this prevents Jan/Feb 2027 from being
    confused with Jan/Feb 2026 observed months for a Sep 2026 forecast.

    `season_year_by_basin` may override the forecast target season-year (e.g.
    SP at March 2026 is the Oct 2025--Jun 2026 season). By default the
    target is the initialization calendar year: suitable for Sep/Oct 2026
    targeting the 2026-27 southern season, and for any NA annual season.
    """
    for key in ("init_date", "base_year", "lead_months", "forecast_env_year"):
        if key not in forecast_cfg:
            raise ValueError(
                f"Forecast config missing {key!r}; regenerate it using "
                "the time-aware MASTER_forecast_fields patch"
            )
    base_year = int(forecast_cfg["base_year"])
    init_date = str(forecast_cfg["init_date"])
    init_month = int(init_date[5:7])
    init_year = int(init_date[:4])
    if init_year != base_year:
        raise ValueError("base_year and init_date disagree")
    n_leads = int(forecast_cfg["lead_months"])
    if not 1 <= n_leads <= 12:
        raise ValueError("Forecast horizon must be 1 to 12 calendar months")
    requested_sy = forecast_cfg.get("season_year_by_basin", {})
    target_season_year = int(requested_sy.get(basin, base_year))
    init_ordinal = init_year * 12 + init_month - 1
    years = coherent_env_years(continuation_season, basin, required_months)
    sources = {int(m): "historical" for m in required_months}
    for month in required_months:
        m = int(month)
        target_year = source_calendar_year(target_season_year, m, basin)
        target_ordinal = target_year * 12 + m - 1
        if target_ordinal < init_ordinal:
            source = "observed"
            years[m] = target_year
        elif target_ordinal < init_ordinal + n_leads:
            source = "forecast"
            years[m] = int(forecast_cfg["forecast_env_year"])
        else:
            source = "historical"
        sources[m] = source
    return years, sources


def candidate_years_from_files(
    root: str | Path,
    basins_months: Mapping[str, Sequence[int]],
    start: int,
    end: int,
    *,
    required_stems: Sequence[str] = BASIC_FIELDS,
    require_monthly_components: bool = False,
) -> list[int]:
    """Common historical season pool supported by ALL requested basins.

    Checks gridded genesis fields. In the monthly-GLM path it also verifies
    SST-derived index components for all required months, including the March
    and April precursors of the WP May EIO predictor.
    """
    if end < start:
        raise ValueError("end year precedes start year")
    env = Path(root) / "env_yearly"
    common = []
    for sy in range(int(start), int(end) + 1):
        ok = all(
            (env / f"{stem}_{source_calendar_year(sy, m, b)}_{m}.npy").is_file()
            for b, months in basins_months.items()
            for m in months
            for stem in required_stems
        )
        # WP EIO's first active month needs two prior monthly SST anomalies.
        # Validate March and April even though genesis itself starts in May.
        if ok and "WP" in basins_months:
            for m in (3, 4):
                src_year = source_calendar_year(sy, m, "WP")
                if not (env / f"SST_{src_year}_{m}.npy").is_file():
                    ok = False
                    break
        if ok and require_monthly_components:
            from src.catmosphere_storm.climate.seasonal_index_assembly import component_path

            for b, active in basins_months.items():
                if b in ("NA", "EP"):
                    needed = (7, 8, 9, 10)
                elif b == "WP":
                    needed = tuple(
                        sorted(
                            {
                                lag_month
                                for m in active
                                for lag_month in (
                                    ((m - 3) % 12) + 1,
                                    ((m - 2) % 12) + 1,
                                    m,
                                )
                            }
                        )
                    )
                elif b == "SP":
                    needed = (10, 11, 12)
                else:
                    needed = ()
                for m in needed:
                    year = source_calendar_year(sy, m, b)
                    if not component_path(root, b, year, m).is_file():
                        ok = False
                        break
                if not ok:
                    break
        if ok:
            common.append(sy)
    if not common:
        raise ValueError(
            f"No common complete historical season in {start}..{end}. "
            "Check env_yearly source files and cross-year season boundaries."
        )
    return common


def scenario_provenance(
    *,
    scenario: int,
    basin: str,
    env_years: Mapping[int, int],
    source_types: Mapping[int, str],
    environment_season: int | None,
    continuation_season: int | None = None,
    member: int | None = None,
    base_year: int | None = None,
    selector: str = "uniform",
) -> dict:
    """JSON-serializable per-synthetic-year manifest, including zero-storm years."""
    label = (
        f"HIST_env{int(environment_season)}_scenario{int(scenario)}"
        if environment_season is not None
        else f"FCST_{int(base_year)}_m{int(member)}_tail{int(continuation_season)}_scenario{int(scenario)}"
    )
    return {
        "scenario_id": int(scenario),
        "scenario_label": label,
        "basin": basin,
        "environment_season": environment_season,
        "continuation_season": continuation_season,
        "forecast_base_year": base_year,
        "ensemble_member": member,
        "continuation_selector": selector,
        "env_years": {str(k): int(v) for k, v in sorted(env_years.items())},
        "sources": {str(k): str(v) for k, v in sorted(source_types.items())},
    }
