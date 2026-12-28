"""Monthly *raw* climate components for CATMOSPHERE-STORM GLM genesis.

For every ERA5 historical calendar month or SEAS5 forecast member/month, save
small scalars, NEVER JASO/EIO-3m/OND aggregates.  Scenario assembly happens
AFTER selecting env_years, in CODE.seasonal_index_assembly.

Every component is before model-specific training standardization.  The
1991--2020 ERA5 RONI proxy is NOT NOAA's ERSST RONI; see the SP mode policy.
"""

from __future__ import annotations

import calendar
import json
from pathlib import Path
import os
import uuid
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from src.catmosphere_storm.genesis import genesis_dataset as gd
from src.catmosphere_storm.climate.seasonal_index_assembly import MONTHLY_STEMS, component_path

REFERENCE_FILENAME = "_monthly_reference.json"
RONI_REF_YEARS = (1991, 2020)


def reference_path(root):
    return Path(root) / "complementary_features_env_years" / REFERENCE_FILENAME


def load_reference(root):
    f = reference_path(root)
    if not f.exists():
        raise FileNotFoundError(
            f"Missing monthly GLM reference {f}; run MASTER_climatology.py in GLM mode"
        )
    ref = json.loads(f.read_text())
    if ref.get("component_version") != 2:
        raise ValueError(f"Obsolete monthly reference {f}: rebuild monthly components")
    return ref


def write_component(root, basin, env_year, month, value, *, origin):
    p = component_path(root, basin, env_year, month)
    p.parent.mkdir(parents=True, exist_ok=True)
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {basin} monthly component {env_year}/{month}")
    # Atomic writes: 51 forecast-member workers may concurrently prepare
    # the same observed month. No reader sees a partially written .npy.
    tmp = p.with_name(p.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as handle:
            np.save(handle, np.array(value, dtype=np.float64))
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    record = json.dumps(
        {
            "component_version": 2,
            "basin": basin,
            "env_year": int(env_year),
            "calendar_month": int(month),
            "definition": MONTHLY_STEMS[basin],
            "stage": "monthly_before_temporal_aggregation_or_model_standardization",
            "origin": str(origin),
        },
        indent=2,
    )
    metadata_path = p.with_suffix(".json")
    tmp_meta = metadata_path.with_name(
        metadata_path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        tmp_meta.write_text(record)
        os.replace(tmp_meta, metadata_path)
    finally:
        tmp_meta.unlink(missing_ok=True)
    return p


def eio_monthly_reference(sst_history, start_year, end_exclusive):
    """Same 1-degree weighted EIO mean/climatology as gd.wp_eio_dynamic()."""
    with xr.open_dataset(sst_history) as ds:
        da = (
            ds["sst"]
            .assign_coords(longitude=ds.longitude % 360)
            .sortby("longitude")
            .sortby("latitude")
        )
        if "valid_time" not in da.dims:
            da = da.rename({"time": "valid_time"})
        da = da.sel(
            valid_time=slice(f"{start_year}-01-01", f"{end_exclusive - 1}-12-31")
        )
        sub = da.sel(latitude=slice(-10, 22.5), longitude=slice(75, 100))
        ts = (
            sub.weighted(np.cos(np.deg2rad(sub.latitude)))
            .mean(("latitude", "longitude"), skipna=True)
            .load()
            .to_series()
        )
    ts.index = pd.DatetimeIndex(ts.index).to_period("M").to_timestamp()
    if ts.index.year.nunique() < 10 or ts.index.has_duplicates:
        raise ValueError("Missing/duplicate WP reference SST months")
    out = ts.groupby(ts.index.month).mean()
    if set(out.index) != set(range(1, 13)) or out.isna().any():
        raise ValueError("Incomplete WP monthly SST reference")
    return {str(m): float(out.loc[m]) for m in range(1, 13)}


def _weighted_region_mean(arr, lat_min, lat_max, lon_min, lon_max):
    a = np.asarray(arr)
    if a.shape != (721, 1440):
        raise ValueError(f"Expected ERA5/SEAS5 0.25 degree (721,1440), got {a.shape}")
    lats = np.linspace(90, -90, 721)
    lons = np.arange(1440) * 0.25
    ii = (lats >= lat_min) & (lats <= lat_max)
    jj = (lons >= lon_min) & (lons <= lon_max)
    sub = a[np.ix_(ii, jj)]
    w = np.broadcast_to(np.cos(np.deg2rad(lats[ii]))[:, None], sub.shape)
    ok = np.isfinite(sub)
    if not ok.any():
        raise ValueError(
            f"SST all missing in region {lat_min, lat_max, lon_min, lon_max}"
        )
    return float(np.sum(sub[ok] * w[ok]) / np.sum(w[ok]))


def compute_rsst_month(sst_field, basin):
    """Exact SST regional means/weighted upper-30% convention as fit."""
    if basin not in ("NA", "EP"):
        raise ValueError(basin)
    a = np.asarray(sst_field)
    if a.shape != (721, 1440):
        raise ValueError(f"SST grid must be (721,1440), got {a.shape}")
    lat = np.linspace(90.0, -90.0, 721)
    lon = np.arange(1440) * 0.25
    da = xr.DataArray(
        a, dims=("latitude", "longitude"), coords={"latitude": lat, "longitude": lon}
    )
    mdr = (10, 25, 280, 340) if basin == "NA" else (5, 20, 220, 270)
    tropics = gd._crop_sst(da, south=-30, north=30, west=0, east=359.75)
    mdr_sst = gd._weighted_sst_mean(
        gd._crop_sst(da, south=mdr[0], north=mdr[1], west=mdr[2], east=mdr[3])
    )
    if basin == "NA":
        return mdr_sst - gd._weighted_sst_mean(tropics)
    weights = np.cos(np.deg2rad(tropics.latitude))
    threshold = float(
        tropics.weighted(weights).quantile(
            0.70, dim=("latitude", "longitude"), skipna=True
        )
    )
    return mdr_sst - gd._weighted_sst_mean(tropics.where(tropics >= threshold))


def compute_eio_sst(sst_field):
    return _weighted_region_mean(sst_field, -10, 22.5, 75, 100)


def compute_roni_sst(sst_field):
    """Unadjusted Niño3.4 SST and 20S--20N global tropical SST, K."""
    return (
        _weighted_region_mean(sst_field, -5, 5, 190, 240),
        _weighted_region_mean(sst_field, -20, 20, 0, 359.75),
    )


def _official_ond(roni_csv):
    p = Path(roni_csv)
    if not p.is_file():
        return {}
    d = pd.read_csv(p)
    if not {"SEAS", "YR", "ANOM"}.issubset(d):
        raise ValueError(f"RONI CSV missing SEAS/YR/ANOM: {p}")
    d = d.loc[d.SEAS.astype(str).str.upper() == "OND"].copy()
    d["YR"] = pd.to_numeric(d.YR)
    d["ANOM"] = pd.to_numeric(d.ANOM)
    d = d.dropna(subset=["YR", "ANOM"])
    if d.YR.duplicated().any():
        raise ValueError("Duplicate OND years in roni.csv")
    return {str(int(y)): float(v) for y, v in zip(d.YR, d.ANOM)}


def build_historical_features(
    root, *, period, basins=("NA", "EP", "WP", "SP"), first_test_year=None
):
    """One historical SST pass; prepare monthly components and training references.

    Requires 1991--2020 SST, even if the fitted/production genesis period is
    shorter, since the RONI reference is fixed to those years.  Historical
    EIO reference is through first_test_year-1, identical to WP GLM training.
    """
    root = Path(root)
    start, end = map(int, period)
    basins = tuple(b for b in basins if b in MONTHLY_STEMS)
    env = root / "env_yearly"
    if not basins:
        return reference_path(root).parent
    if "SP" in basins and (start > 1991 or end < 2020):
        raise ValueError(
            "SP RONI ERA5 proxy requires SST monthly fields for 1991--2020"
        )

    # EIO mean is taken from the SAME NetCDF product as the WP GLM's predictor.
    cutoff = int(first_test_year if first_test_year is not None else end + 1)
    eio_clim = (
        eio_monthly_reference(root / "Monthly_mean_SST.nc", start, cutoff)
        if "WP" in basins
        else {}
    )
    rows = []
    for year in range(start, end + 1):
        for month in range(1, 13):
            required = (
                "WP" in basins
                or "SP" in basins
                or (month in (7, 8, 9, 10) and any(b in basins for b in ("NA", "EP")))
            )
            if not required:
                continue
            p = env / f"SST_{year}_{month}.npy"
            if not p.is_file():
                raise FileNotFoundError(f"Historical GLM SST missing {p}")
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            record = {"year": year, "month": month}
            if "NA" in basins and month in (7, 8, 9, 10):
                write_component(
                    root, "NA", year, month, compute_rsst_month(a, "NA"), origin="ERA5"
                )
            if "EP" in basins and month in (7, 8, 9, 10):
                write_component(
                    root, "EP", year, month, compute_rsst_month(a, "EP"), origin="ERA5"
                )
            if "WP" in basins:
                value = compute_eio_sst(a) - float(eio_clim[str(month)])
                write_component(root, "WP", year, month, value, origin="ERA5")
            if "SP" in basins:
                record["nino34_sst"], record["trop20_sst"] = compute_roni_sst(a)
            rows.append(record)
        if (year - start + 1) % 5 == 0:
            print(f"[genesis complementary] through year {year}", flush=True)

    reference = {
        "component_version": 2,
        "historical_period": [start, end],
        "eio_fit_reference_period": [start, cutoff - 1],
        "eio_monthly_climatology": eio_clim,
        "roni_climatology": list(RONI_REF_YEARS),
        "roni_definition": "ERA5 relative Niño3.4 minus tropical 20S-20N monthly anomaly; variance-normalized",
        "roni_official_ond": _official_ond(root / "roni.csv"),
        "roni_proxy_to_official": None,
        "roni_variance_factor": None,
    }

    if "SP" in basins:
        d = pd.DataFrame(rows)
        if d[["nino34_sst", "trop20_sst"]].isna().any().any():
            raise ValueError("Incomplete monthly ERA5 SST components for RONI")
        reference_rows = d[d.year.between(*RONI_REF_YEARS)]
        nino_clim = reference_rows.groupby("month").nino34_sst.mean()
        trop_clim = reference_rows.groupby("month").trop20_sst.mean()
        if len(nino_clim) != 12 or len(trop_clim) != 12:
            raise ValueError("RONI climatology incomplete")
        d["nino_anom"] = d.nino34_sst - d.month.map(nino_clim)
        d["relative"] = d.nino_anom - (d.trop20_sst - d.month.map(trop_clim))
        t = d.assign(date=pd.to_datetime(dict(year=d.year, month=d.month, day=1)))
        t = t.set_index("date").sort_index().asfreq("MS")
        nino3 = t.nino_anom.rolling(3, min_periods=3).mean()
        rel3 = t.relative.rolling(3, min_periods=3).mean()
        mask = (t.index.year >= RONI_REF_YEARS[0]) & (t.index.year <= RONI_REF_YEARS[1])
        scale = float(nino3[mask].std(ddof=1) / rel3[mask].std(ddof=1))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("RONI variance adjustment invalid")
        reference["roni_variance_factor"] = scale
        reference["roni_nino34_monthly_climatology"] = {
            str(m): float(nino_clim.loc[m]) for m in range(1, 13)
        }
        reference["roni_trop20_monthly_climatology"] = {
            str(m): float(trop_clim.loc[m]) for m in range(1, 13)
        }
        for row in d.itertuples():
            if int(row.month) in (10, 11, 12):
                write_component(
                    root, "SP", row.year, row.month, row.relative, origin="ERA5"
                )
        # Optional source months preceding the fit period for a pure ERA5-proxy
        # SP fit (e.g. Jan--Jun 1980 needs OND 1979). These are never included
        # in the RONI 1991--2020 normalization or in the proxy calibration.
        previous_year = start - 1
        for mo in (10, 11, 12):
            prev_path = env / f"SST_{previous_year}_{mo}.npy"
            if prev_path.is_file():
                prev = np.load(prev_path, mmap_mode="r", allow_pickle=False)
                nn, tt = compute_roni_sst(prev)
                relative = nn - float(nino_clim.loc[mo]) - tt + float(trop_clim.loc[mo])
                write_component(
                    root,
                    "SP",
                    previous_year,
                    mo,
                    relative,
                    origin="ERA5_prior_to_fit_period",
                )

        # Calibrate the ERA5 proxy to the *original* official OND index used by
        # the selected SP GLM. This is for hybrid forecast only; fully coherent
        # historical seasons still use the official observation exactly.
        proxy = d[d.month.isin((10, 11, 12))].groupby("year").relative.mean() * scale
        published = reference["roni_official_ond"]
        pairs = [
            (float(proxy.loc[int(y)]), float(o))
            for y, o in published.items()
            if int(y) in proxy.index and np.isfinite(o)
        ]
        if len(pairs) >= 10:
            xy = np.asarray(pairs)
            slope, intercept = np.polyfit(xy[:, 0], xy[:, 1], 1)
            prediction = slope * xy[:, 0] + intercept
            corr = float(np.corrcoef(xy[:, 0], xy[:, 1])[0, 1])
            rmse = float(np.sqrt(np.mean((prediction - xy[:, 1]) ** 2)))
            reference["roni_proxy_to_official"] = {
                "intercept": float(intercept),
                "slope": float(slope),
                "correlation": corr,
                "rmse": rmse,
                "n_years": len(pairs),
                "disclaimer": "ERA5 calibrated OND proxy, not an exact NOAA ERSST reconstruction",
            }
            print(
                f"[genesis complementary] RONI proxy→official corr={corr:.3f}, RMSE={rmse:.3f}, n={len(pairs)}"
            )
        else:
            warnings.warn("Too few overlapping RONI years to calibrate a hybrid proxy")

    p_ref = reference_path(root)
    p_ref.parent.mkdir(parents=True, exist_ok=True)
    p_ref.write_text(json.dumps(reference, indent=2))
    print(f"[genesis complementary] monthly scalars + references: {p_ref}")
    return p_ref.parent


def build_forecast_features(
    root, *, init_date, lead_months, env_year, basins=("NA", "EP", "WP", "SP")
):
    """Save monthly SST components for one SEAS5 member AND recent observations.

    Historical normalization is loaded from the immutable reference file.
    Recent observed months (including the preceding calendar year if needed)
    are generated from existing env_yearly SST files; missing observed files
    are not fabricated.  Concurrent member workers write atomically.
    """
    root = Path(root)
    basins = tuple(b for b in basins if b in MONTHLY_STEMS)
    if not basins:
        return reference_path(root).parent
    ref = load_reference(root)
    init = pd.Timestamp(init_date).to_period("M").to_timestamp()
    leads = [init + pd.DateOffset(months=i) for i in range(int(lead_months))]
    if len(leads) > 12:
        raise ValueError(
            "One forecast env_year ID cannot contain duplicate month numbers"
        )

    def required_basins(month):
        return tuple(
            b
            for b in basins
            if b == "WP"
            or (b in ("NA", "EP") and month in (7, 8, 9, 10))
            or (b == "SP" and month in (10, 11, 12))
        )

    def generate(date, source_year, origin, *, is_forecast):
        mo = int(date.month)
        selected = required_basins(mo)
        if not selected:
            return
        # Do not rewrite old coherent ERA5 components in each member worker.
        if not is_forecast and all(
            component_path(root, b, source_year, mo).is_file() for b in selected
        ):
            return
        p = root / "env_yearly" / f"SST_{int(source_year)}_{mo}.npy"
        if not p.exists():
            if is_forecast:
                raise FileNotFoundError(f"Member SST missing: {p}")
            return  # Observe only data actually available; sampler checks completeness.
        a = np.load(p, mmap_mode="r", allow_pickle=False)
        for basin in selected:
            if (
                not is_forecast
                and component_path(root, basin, source_year, mo).exists()
            ):
                continue
            if basin in ("NA", "EP"):
                value = compute_rsst_month(a, basin)
            elif basin == "WP":
                value = compute_eio_sst(a) - float(
                    ref["eio_monthly_climatology"][str(mo)]
                )
            else:
                nino, trop = compute_roni_sst(a)
                value = (
                    nino
                    - float(ref["roni_nino34_monthly_climatology"][str(mo)])
                    - trop
                    + float(ref["roni_trop20_monthly_climatology"][str(mo)])
                )
            write_component(root, basin, source_year, mo, value, origin=origin)

    # Observed months of the current/previous year, needed for JASO, EIO or
    # OND when the forecast begins in the middle of a basin season.
    for i in range(12, 0, -1):
        dt = init - pd.DateOffset(months=i)
        generate(dt, int(dt.year), "ERA5_recent_observed", is_forecast=False)
    for dt in leads:
        generate(dt, int(env_year), f"SEAS5_{init_date}", is_forecast=True)
    return reference_path(root).parent


def sp_roni_from_proxy(root, cfg):
    """Reassemble the ERA5-defined OND RONI proxy for SP GLM training.

    This is the fitting counterpart of seasonal_index_assembly.assemble_index
    with sp_mode='era5_proxy'.  `build_historical_features` must have run first.
    For Jan--Jun of calendar year Y, the OND season is Oct--Dec of Y-1;
    for Oct--Dec of Y, it is Oct--Dec of Y.
    """
    if cfg.basin != "SP":
        raise ValueError(f"Expected SP GenesisConfig, got {cfg.basin!r}")

    reference = load_reference(root)
    expected_period = [int(cfg.start_year), int(cfg.end_year)]
    # if reference.get("historical_period") != expected_period:
    #     raise ValueError(
    #         f"SP monthly reference period {reference.get('historical_period')} "
    #         f"does not match GLM fit period {expected_period}; "
    #         "rebuild monthly features using build_historical_features"
    #     )

    # Import locally to make the training/runtime definition unambiguously identical.
    from src.catmosphere_storm.climate.seasonal_index_assembly import assemble_index

    season_cache = {}
    rows = []
    for year in range(int(cfg.start_year), int(cfg.end_year) + 1):
        for month in cfg.active_months:
            season_year = year if int(month) >= 9 else year - 1
            if season_year not in season_cache:
                env_years = {m: season_year for m in (10, 11, 12)}
                try:
                    season_cache[season_year] = assemble_index(
                        root,
                        "SP",
                        10,
                        env_years,
                        sp_mode="era5_proxy",
                        reference=reference,
                    )
                except FileNotFoundError as exc:
                    raise FileNotFoundError(
                        f"SP GLM fitting needs monthly RONI components for "
                        f"Oct--Dec {season_year}. For the first Jan--Jun "
                        f"fitted season, this may require historical SST fields "
                        f"from {cfg.start_year - 1}. Run "
                        "build_historical_features after preparing those SST files."
                    ) from exc
            rows.append(
                (
                    int(year),
                    int(month),
                    int(season_year),
                    float(season_cache[season_year]),
                )
            )

    return pd.DataFrame(rows, columns=["year", "month", "season_year", "roni_ond"])
