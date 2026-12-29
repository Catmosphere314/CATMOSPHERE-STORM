# -*- coding: utf-8 -*-
"""
SIENA-IH-STORM parallel generation entry point.

Parallelizes across (basin, phase, loop_index) combinations using
multiprocessing. Each worker is fully independent: reads shared
coefficient files (read-only) and writes its own output file.

Usage examples:
    # 10,000 years for NA La Nina, using 10 parallel loops of 1000 years each
    python MASTER_storm.py --phase LN --basins NA --years 1000 --loop 10 --workers 10

    # All 3 phases for NA, 10k years each, 50 workers
    python MASTER_storm.py --phase ALL --basins NA --years 1000 --loop 10 --workers 50

    # Full run: 3 phases x 2 basins x 10 loops = 60 jobs across 50 workers
    python MASTER_storm.py --phase ALL --basins NA WP --years 1000 --loop 10 --workers 50
"""

import argparse
import numpy as np
import os
import time
import multiprocessing as mp
from functools import partial
from catmosphere_storm.climate.season_scenarios import independent_seed
from catmosphere_storm.paths import DATA_ROOT
from pathlib import Path

def _write_scenario_sidecars(outpath, scenario_records, genesis_mode):
    """Save scenarios even when no storms formed; never change 15 base columns."""
    import json

    schema = [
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
        "is_et",
    ]

    if genesis_mode != "GLM":
        schema = schema[:15] + ["is_et"]

    with open(outpath + ".columns.json", "w") as f:
        json.dump(schema, f, indent=2)
    with open(outpath + ".scenarios.jsonl", "w") as f:
        for record in scenario_records:
            f.write(json.dumps(record, sort_keys=True) + "\n")

def validate_simulation_output(data, genesis_mode):
    width = 21 if genesis_mode == "GLM" else 16

    arr = np.asarray(data, dtype=float)

    if arr.size == 0:
        return np.empty((0, width), dtype=float)

    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"Unexpected simulation output shape: {arr.shape}")

    if not np.isin(arr[:, -1], [0, 1]).all():
        raise ValueError("Invalid ET flag")

    tropical = arr[:, -1] == 0
    et = ~tropical

    if not np.isfinite(arr[tropical]).all():
        raise ValueError("Nonfinite values in tropical observations")

    if not np.isnan(arr[et, 7:10]).all():
        raise ValueError("ET endpoint must have missing pressure, wind and RMW")

    if np.any(arr[tropical, 7] >= arr[tropical, 13]):
        raise ValueError("Central pressure is not below ambient pressure")

    return arr

def _run_single_job_historical(
    job,
    years_per_loop,
    use_yearly=True,
    outdir=None,
    valid_seasons=None,
    global_seed=2026,
):
    """
    Worker function: generates one loop of synthetic storms.
    Called in a separate process -- must import everything locally
    to avoid pickling issues.
    """
    basin, phase, loop_idx = job

    # ---- Each worker gets a unique random seed ----
    

    seed_base = independent_seed(
        global_seed,
        "historical",
        basin,
        phase,
        loop_idx,
    ) % (2**32)
    np.random.seed(seed_base)
    import random

    random.seed(seed_base)

    # ---- Local imports (required for multiprocessing) ----
    from catmosphere_storm.genesis.SELECT_BASIN import Basins_WMO
    from catmosphere_storm.genesis.SAMPLE_STARTING_POINT import Startingpoint
    from catmosphere_storm.track.SAMPLE_TC_MOVEMENT import TC_movement
    from catmosphere_storm.intensity.SAMPLE_TC_PRESSURE import TC_pressure
    from catmosphere_storm.common.siena_utils import load_env_pool, draw_env_years_for_season
    from catmosphere_storm.climate.season_scenarios import (
        ContinuationContext,
        climate_rng,
        storm_seed,
        scenario_id,
        coherent_env_years,
        select_continuation_season,
        build_forecast_mapping,
        scenario_provenance,
    )

    # ---- Load year pool (tiny JSON, fast) ----
    env_pool = None
    if use_yearly:
        env_pool = load_env_pool(DATA_ROOT)
        if not env_pool:
            env_pool = None

    # ── Deterministic active-season months per basin ──
    # Must NOT come from Basins_WMO (which draws a random Poisson count and
    # random genesis months — incomplete and non-reproducible).
    # Read from input.dat to stay in sync with preprocessing.
    import catmosphere_storm.common.import_data as import_data
    from catmosphere_storm.paths import INPUT_FILE

    _BASIN_NAMES = ["EP", "NA", "NI", "SI", "SP", "WP"]
    _input = import_data.input_data(INPUT_FILE)
    _months_all = _input[4]  # months is the 5th return value
    _basin_idx = _BASIN_NAMES.index(basin)
    active_months = _months_all[_basin_idx]

    # ---- Forecast mode setup ----

    pid = os.getpid()
    print(
        f"[PID {pid}] Starting: basin={basin} phase={phase} loop={loop_idx} ({years_per_loop} years)"
        f"{' [year resampling]' if env_pool else ''}"
    )
    t0 = time.time()

    TC_data = []
    scenario_records = []
    genesis_mode = _input[-1]
    if genesis_mode == "GLM":
        from catmosphere_storm.genesis.SAMPLE_GENESIS_GLM import GenesisGLMSampler

        glm_sampler = GenesisGLMSampler.load(basin=basin, base_dir=DATA_ROOT)
        missing_downstream = set(glm_sampler.months) - set(active_months)
        if missing_downstream:
            raise ValueError(
                f"{basin} GLM can generate months {sorted(missing_downstream)} "
                "not configured for legacy track/pressure coefficients in input.dat. "
                "Fit downstream coefficients for these months; do not silently drop genesis."
            )
        active_months = glm_sampler.months

    # Look up actual monthly phases to keep downstream pressure/track ENSO terms
    # aligned with the ERA5 atmosphere instead of imposing a separate phase.
    phase_lookup = {}
    if genesis_mode == "GLM":
        import pandas as pd

        df_phase = pd.read_csv(os.path.join(DATA_ROOT, "climate_index.csv"))
        phase_lookup = {
            (int(r.year), int(r.month)): str(r.phase) for r in df_phase.itertuples()
        }
        if not valid_seasons:
            raise ValueError("GLM needs common valid_seasons supplied by main()")

    for year in range(years_per_loop):
        global_id = scenario_id(loop_idx, year, years_per_loop)
        if genesis_mode == "GLM":
            # Recompute the SAME historical season in every basin worker, but
            # keep storm-count and track draws independent between basins.
            season = select_continuation_season(
                valid_seasons,
                ContinuationContext(),
                climate_rng(global_seed, global_id),
                method="uniform",
            )
            env_years = coherent_env_years(season, basin, range(1, 13))
            month_phases = {m: phase_lookup[(env_years[m], m)] for m in active_months}
            seed = storm_seed(global_seed, global_id, basin)
            np.random.seed(seed)
            random.seed(seed)
            raw_indices = glm_sampler.index_values_for_scenario(env_years)
            genesis_month, lon_genesis_list, lat_genesis_list = (
                glm_sampler.sample_season(env_years=env_years, raw_indices=raw_indices)
            )
            storms_per_year = len(genesis_month)
            record = scenario_provenance(
                scenario=global_id,
                basin=basin,
                env_years=env_years,
                source_types={m: "historical" for m in env_years},
                environment_season=season,
            )
            record["glm_raw_indices"] = {
                str(k): float(v) for k, v in raw_indices.items()
            }
            scenario_records.append(record)
        else:
            env_years = (
                draw_env_years_for_season(env_pool, phase, active_months)
                if env_pool is not None
                else None
            )
            month_phases = None
            storms_per_year, genesis_month, *_ = Basins_WMO(basin, phase=phase)
            if storms_per_year > 0:
                lon_genesis_list, lat_genesis_list = Startingpoint(
                    storms_per_year,
                    genesis_month,
                    basin,
                    phase=phase,
                    env_years=env_years,
                )

        if storms_per_year > 0:
            latlist, lonlist, landfalllist = TC_movement(
                lon_genesis_list,
                lat_genesis_list,
                basin,
                phase=phase,
                monthlist=genesis_month,
                month_phases=month_phases,
                env_years=env_years,
            )
            before = len(TC_data)
            TC_data = TC_pressure(
                basin,
                latlist,
                lonlist,
                landfalllist,
                year,
                storms_per_year,
                genesis_month,
                TC_data,
                phase=phase,
                month_phases=month_phases,
                env_years=env_years,
            )
            if genesis_mode == "GLM":
                # Five appended numeric columns; original 15 remain unchanged.
                for row in TC_data[before:]:
                    row[-1:-1] = [
                        global_id,
                        season,
                        -1,
                        -1,
                        -1,
                    ]

    TC_data = np.array(TC_data)
    # ── Output filename includes forecast tag ──
    out = f"STORM_DATA_IBTRACS_{basin}_{phase}_{years_per_loop}_YEARS_{loop_idx}.txt"
    if outdir is None:
        outpath = os.path.join(DATA_ROOT, out)
    else:
        outpath = os.path.join(DATA_ROOT, outdir, out)

    TC_data = validate_simulation_output(data=TC_data, genesis_mode=genesis_mode)
    np.savetxt(outpath, TC_data, fmt="%5s", delimiter=",")
    if genesis_mode == "GLM":
        _write_scenario_sidecars(outpath, scenario_records, genesis_mode)

    elapsed = time.time() - t0
    n_storms = (
        len(np.unique(TC_data[:, [0, 2]], axis=0)) if len(TC_data) else 0
    )
    print(
        f"[PID {pid}] Done: {basin}/{phase}/loop{loop_idx} -> "
        f"{n_storms} storms in {elapsed:.0f}s -> {out}"
    )
    return outpath


def _run_single_job_forecast(
    job,
    years_per_loop,
    use_yearly=True,
    outdir=None,
    valid_seasons=None,
    global_seed=2026,
):
    """
    Worker function: generates one loop of synthetic storms.
    Called in a separate process -- must import everything locally
    to avoid pickling issues.
    """
    member, basin, phase, loop_idx = job

    # ---- Each worker gets a unique random seed ----
    seed_base = independent_seed(
        global_seed,
        "forecast",
        member,
        basin,
        phase,
        loop_idx,
    ) % (2**32)
    np.random.seed(seed_base)
    import random
    import re

    random.seed(seed_base)

    # ---- Local imports (required for multiprocessing) ----
    from catmosphere_storm.genesis.SELECT_BASIN import Basins_WMO, Basins_WMO_forecast
    from catmosphere_storm.genesis.SAMPLE_STARTING_POINT import Startingpoint
    from catmosphere_storm.track.SAMPLE_TC_MOVEMENT import TC_movement
    from catmosphere_storm.intensity.SAMPLE_TC_PRESSURE import TC_pressure
    from catmosphere_storm.common.siena_utils import load_env_pool, draw_env_years_for_season
    from catmosphere_storm.climate.season_scenarios import (
        ContinuationContext,
        climate_rng,
        storm_seed,
        scenario_id,
        coherent_env_years,
        select_continuation_season,
        build_forecast_mapping,
        scenario_provenance,
    )
    from catmosphere_storm.forecast.forecast_config import (
        load_forecast_config,
        build_forecast_env_years,
        get_month_phases,
    )

    # ---- Load year pool (tiny JSON, fast) ----
    env_pool = None
    if use_yearly:
        env_pool = load_env_pool(DATA_ROOT)
        if not env_pool:
            env_pool = None

    # ── Deterministic active-season months per basin ──
    # Must NOT come from Basins_WMO (which draws a random Poisson count and
    # random genesis months — incomplete and non-reproducible).
    # Read from input.dat to stay in sync with preprocessing.
    import catmosphere_storm.common.import_data as import_data
    from catmosphere_storm.paths import INPUT_FILE
    _BASIN_NAMES = ["EP", "NA", "NI", "SI", "SP", "WP"]
    _input = import_data.input_data(INPUT_FILE)
    _months_all = _input[4]  # months is the 5th return value
    _basin_idx = _BASIN_NAMES.index(basin)
    active_months = _months_all[_basin_idx]

    # ---- Forecast mode setup ----
    forecast_cfg = load_forecast_config(member)
    month_phases = get_month_phases(forecast_cfg, active_months)
    member_num = forecast_cfg.get("ensemble_member", 0)

    genesis_mode = _input[-1]
    if genesis_mode == "GLM":
        from catmosphere_storm.genesis.SAMPLE_GENESIS_GLM import GenesisGLMSampler

        glm_sampler = GenesisGLMSampler.load(basin=basin, base_dir=DATA_ROOT)
        missing_downstream = set(glm_sampler.months) - set(active_months)
        if missing_downstream:
            raise ValueError(
                f"{basin} GLM can generate months {sorted(missing_downstream)} "
                "not configured for legacy track/pressure coefficients in input.dat. "
                "Fit downstream coefficients for these months; do not silently drop genesis."
            )
        active_months = glm_sampler.months
        # Recompute phase mapping using the fitted GLM's month set.
        month_phases = get_month_phases(forecast_cfg, active_months)
        # Time-aware month sources are constructed after selecting the scenario:
        # SP March 2027 must NOT be treated as observed March 2026.
    else:
        poisson_phase_rate = np.load(
            os.path.join(DATA_ROOT, "POISSON_GENESIS_PARAMETERS_PHASE.npy"),
            allow_pickle=True,
        ).item()
        genesis_months_phase = np.load(
            os.path.join(DATA_ROOT, "GENESIS_MONTHS_PHASE.npy"),
            allow_pickle=True,
        ).item()

    pid = os.getpid()
    print(
        f"[PID {pid}] Starting: member={member_num} basin={basin} phase={phase} loop={loop_idx} ({years_per_loop} years)"
        f"{' [year resampling]' if env_pool else ''}"
    )
    t0 = time.time()
    print(active_months)

    phase_lookup = {}
    if genesis_mode == "GLM":
        import pandas as pd

        df_phase = pd.read_csv(os.path.join(DATA_ROOT, "climate_index.csv"))
        phase_lookup = {
            (int(r.year), int(r.month)): str(r.phase) for r in df_phase.itertuples()
        }
        if not valid_seasons:
            raise ValueError("GLM needs common valid_seasons supplied by main()")

    TC_data = []
    scenario_records = []
    for year in range(years_per_loop):
        global_id = scenario_id(loop_idx, year, years_per_loop)
        if genesis_mode == "GLM":
            selected_tail = select_continuation_season(
                valid_seasons,
                ContinuationContext(
                    member_id=int(member_num), init_date=str(forecast_cfg["init_date"])
                ),
                climate_rng(global_seed, global_id, int(member_num)),
                method="uniform",
            )
            # Include non-genesis months so JASO/EIO/OND can be reconstructed
            # from all source months in a subsequent index-aggregation step.
            env_years, month_sources = build_forecast_mapping(
                forecast_cfg, basin, range(1, 13), selected_tail
            )
            future_active_months = [
                m for m in active_months if month_sources[m] != "observed"
            ]
            month_phases_effective = dict(month_phases)
            for m in active_months:
                if month_sources[m] == "historical":
                    month_phases_effective[m] = phase_lookup[(env_years[m], m)]
            seed = storm_seed(global_seed, global_id, basin, int(member_num))
            np.random.seed(seed)
            random.seed(seed)
            raw_indices = glm_sampler.index_values_for_scenario(
                env_years, months=future_active_months
            )
            genesis_month, lon_genesis_list, lat_genesis_list = (
                glm_sampler.sample_season(
                    env_years=env_years,
                    forecast_cfg=forecast_cfg,
                    months=future_active_months,
                    raw_indices=raw_indices,
                )
            )
            storms_per_year = len(genesis_month)
            record = scenario_provenance(
                scenario=global_id,
                basin=basin,
                env_years=env_years,
                source_types=month_sources,
                environment_season=None,
                continuation_season=selected_tail,
                member=int(member_num),
                base_year=int(forecast_cfg["base_year"]),
            )
            record["glm_raw_indices"] = {
                str(k): float(v) for k, v in raw_indices.items()
            }
            scenario_records.append(record)
        else:
            env_years = build_forecast_env_years(
                forecast_cfg, env_pool or {}, active_months
            )
            month_phases_effective = month_phases
            storms_per_year, genesis_month, *_ = Basins_WMO_forecast(
                basin,
                month_phases,
                poisson_phase_rate=poisson_phase_rate,
                genesis_months_phase=genesis_months_phase,
                active_months=active_months,
            )
            if storms_per_year > 0:
                lon_genesis_list, lat_genesis_list = Startingpoint(
                    storms_per_year,
                    genesis_month,
                    basin,
                    phase=phase,
                    month_phases=month_phases,
                    env_years=env_years,
                )

        if storms_per_year > 0:
            latlist, lonlist, landfalllist = TC_movement(
                lon_genesis_list,
                lat_genesis_list,
                basin,
                phase=phase,
                monthlist=genesis_month,
                month_phases=month_phases_effective,
                env_years=env_years,
            )
            before = len(TC_data)
            TC_data = TC_pressure(
                basin,
                latlist,
                lonlist,
                landfalllist,
                year,
                storms_per_year,
                genesis_month,
                TC_data,
                phase=phase,
                month_phases=month_phases_effective,
                env_years=env_years,
            )
            if genesis_mode == "GLM":
                for row in TC_data[before:]:
                    row[-1:-1] = [
                        global_id,
                        -1,
                        int(forecast_cfg["base_year"]),
                        int(member_num),
                        selected_tail,
                    ]

    TC_data = np.array(TC_data)
    # ── Output filename includes forecast tag ──
    out = (
        f"STORM_DATA_IBTRACS_{basin}_FORECAST_m{member_num}"
        f"_{years_per_loop}_YEARS_{loop_idx}.txt"
    )
    if outdir is None:
        outpath = os.path.join(DATA_ROOT, out)
    else:
        outpath = os.path.join(outdir, out)
    
    TC_data = validate_simulation_output(TC_data, genesis_mode)
    np.savetxt(outpath, TC_data, fmt="%5s", delimiter=",")
    if genesis_mode == "GLM":
        _write_scenario_sidecars(outpath, scenario_records, genesis_mode)

    elapsed = time.time() - t0
    n_storms = len(np.unique(TC_data[:, [0, 2]], axis=0)) if len(TC_data) else 0
    print(
        f"[PID {pid}] Done: {member_num}/{basin}/{phase}/loop{loop_idx} -> "
        f"{n_storms} storms in {elapsed:.0f}s -> {out}"
    )
    return outpath


def main():
    parser = argparse.ArgumentParser(
        description="SIENA-IH-STORM parallel synthetic TC generation"
    )
    parser.add_argument(
        "--phase",
        default="ALL",
        choices=["LN", "NEU", "EN", "ALL"],
        help="ENSO phase (ALL runs all three phases)",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=1000,
        help="Years per loop (each loop produces one output file)",
    )
    parser.add_argument(
        "--outdir", type=str, default=None, help="Opt. for out dir of STORM"
    )
    parser.add_argument(
        "--loop",
        type=int,
        default=10,
        help="Number of loops (output files) per basin/phase",
    )
    parser.add_argument(
        "--basins", nargs="*", default=["NA"], help="Basins to generate"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: CPU count)",
    )
    parser.add_argument(
        "--no-yearly",
        action="store_true",
        help="Disable year resampling (use phase-mean fields)",
    )

    parser.add_argument(
        "--forecast",
        nargs="+",
        default=None,
        metavar="CONFIG.json",
        help="One or more forecast_config.json paths (one per ensemble "
        "member). Enables seasonal forecast mode. When set, --phase is "
        "ignored (phases come from each config's month_phases).",
    )

    parser.add_argument(
        "--historical-season-range",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="Inclusive basin season-year candidates, e.g. 2010 2020; "
        "the SP 2020 season extends into calendar 2021.",
    )
    parser.add_argument(
        "--historical-season-list",
        type=int,
        nargs="+",
        help="Optional explicit historical season years (e.g. ENSO-selected years).",
    )
    parser.add_argument(
        "--global-seed",
        type=int,
        default=2026,
        help="Stable seed shared for climate scenarios, not storm random streams.",
    )
    args = parser.parse_args()

    if args.forecast is not None:
        config_paths = [Path(value).expanduser().resolve() for value in args.forecast]

        for path in config_paths:
            if not path.is_file():
                parser.error(f"Forecast configuration file does not exist: {path}")

        args.forecast = config_paths

    # GLM: one climate-conditioned catalogue, not three separately phase-
    # conditioned catalogues. An explicit season-year list can restrict ENSO.
    import catmosphere_storm.common.import_data as import_data
    from catmosphere_storm.paths import INPUT_FILE

    _input = import_data.input_data(INPUT_FILE)
    genesis_mode = _input[-1]
    valid_seasons = None
    if genesis_mode == "GLM":
        if args.no_yearly:
            parser.error("GLM requires --yearly historical/forecast fields")
        if args.phase not in ("ALL",):
            parser.error(
                "GLM does not use --phase; restrict historical years "
                "using --historical-season-list instead"
            )
        from catmosphere_storm.genesis.genesis_dataset import ACTIVE_MONTHS
        from catmosphere_storm.climate.season_scenarios import candidate_years_from_files

        lo, hi = args.historical_season_range or _input[0]
        if args.historical_season_list:
            candidates = sorted(set(args.historical_season_list))
            # Narrow to candidate labels; do not 'compress' sparse candidate years.
            all_available = candidate_years_from_files(
                DATA_ROOT,
                {b: ACTIVE_MONTHS[b] for b in args.basins},
                min(candidates),
                max(candidates),
                require_monthly_components=True,
            )
            valid_seasons = sorted(set(candidates) & set(all_available))
            missing = sorted(set(candidates) - set(valid_seasons))
            if missing:
                raise ValueError(
                    f"Requested candidate seasons missing atmospheric fields: {missing}"
                )
        else:
            valid_seasons = candidate_years_from_files(
                DATA_ROOT,
                {b: ACTIVE_MONTHS[b] for b in args.basins},
                lo,
                hi,
                require_monthly_components=True,
            )
        print(f"GLM common historical season pool: {valid_seasons}")

    # ── Forecast mode: override phase handling ──
    forecast_mode = args.forecast is not None
    if forecast_mode:
        phases = ["FCST"]
    elif genesis_mode == "GLM":
        phases = ["ALL"]  # single GLM climate-conditioned catalogue
    elif args.phase == "ALL":
        phases = ["LN", "NEU", "EN"]
    else:
        phases = [args.phase]

    # Build job list: all (basin, phase, loop_idx) combinations
    jobs = []
    if not forecast_mode:  # GENERATOR FOR BASIC USE
        for basin in args.basins:
            for phase in phases:
                for loop_idx in range(args.loop):
                    jobs.append((basin, phase, loop_idx))

        n_workers = args.workers or min(len(jobs), mp.cpu_count())
        total_years = args.years * args.loop * len(phases) * len(args.basins)
    else:  # GENERATOR FOR FORECAST USING SEAS5
        for member in args.forecast:
            for basin in args.basins:
                for phase in phases:
                    for loop_idx in range(args.loop):
                        jobs.append((member, basin, phase, loop_idx))

        n_workers = args.workers or min(len(jobs), mp.cpu_count())
        total_years = (
            args.years * args.loop * len(phases) * len(args.basins) * len(args.forecast)
        )
    if args.outdir is not None:
        outdir = Path(args.outdir).expanduser().resolve()
        outdir.mkdir(parents=True, exist_ok=True)
        args.outdir = str(Path(args.outdir).expanduser().resolve())

    print("=" * 70)
    print("SIENA-IH-STORM Parallel Generation")
    print("=" * 70)
    if forecast_mode:
        print("FORECAST MODE")
        print(f"SEAS5 members: {len(args.forecast)}")
    print(f"Basins:      {args.basins}")
    print(f"Phases:        {phases}")
    print(f"Years/loop:    {args.years}")
    print(f"Loops:         {args.loop}")
    print(f"Total jobs:    {len(jobs)}")
    print(f"Total years:   {total_years:,}")
    print(f"Workers:       {n_workers}")
    print(f"Year resamp:   {'disabled' if args.no_yearly else 'enabled'}")
    print("=" * 70)

    start_time = time.time()

    # ---- Run in parallel ----
    if forecast_mode:
        worker_fn = partial(
            _run_single_job_forecast,
            years_per_loop=args.years,
            use_yearly=not args.no_yearly,
            outdir=args.outdir,
            valid_seasons=valid_seasons,
            global_seed=args.global_seed,
        )
    else:
        worker_fn = partial(
            _run_single_job_historical,
            years_per_loop=args.years,
            use_yearly=not args.no_yearly,
            outdir=args.outdir,
            valid_seasons=valid_seasons,
            global_seed=args.global_seed,
        )

    if n_workers == 1:
        # Sequential mode (useful for debugging)
        results = [worker_fn(job) for job in jobs]
    else:
        # imap_unordered yields results as each job finishes, so you see
        # progress immediately instead of waiting for ALL jobs to complete.
        # pool.map blocked on the slowest worker — if one storm entered an
        # infinite loop, no results were returned and no output was visible.
        results = []
        with mp.Pool(processes=n_workers) as pool:
            for i, result in enumerate(pool.imap_unordered(worker_fn, jobs)):
                results.append(result)
                elapsed_so_far = time.time() - start_time
                print(
                    f"  [{i + 1}/{len(jobs)} done] "
                    f"{os.path.basename(result) if result else '(empty)'} "
                    f"  ({elapsed_so_far / 60:.1f} min elapsed)"
                )

    elapsed = time.time() - start_time
    print()
    print("=" * 70)
    print(
        f"All done. {len(results)} files generated in {elapsed:.0f}s "
        f"({elapsed / 60:.1f} min)"
    )
    print(f"Throughput: {total_years / elapsed:.0f} years/second")
    print("=" * 70)

    # List output files
    for r in sorted(results):
        if r and os.path.exists(r):
            size_mb = os.path.getsize(r) / 1e6
            print(f"  {os.path.basename(r):60s} {size_mb:.1f} MB")


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    main()
