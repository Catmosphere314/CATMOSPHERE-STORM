"""Basin-adjusted, complementary-log-log ET hazard for tropical-stage STORM.

The risk set contains contiguous TS-strength intervals. ET is a terminal event
for this *tropical-stage* process, not a physical cyclone dissipation model.

Wind conventions: IBTrACS harmonizer global_wind_10min is in KNOTS.
Environment: historical env_yearly/{VWS,SST}_{year}_{month}.npy, same units
as the environmental rasters used during simulation. SST is not converted.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import minimize

# Patch goes under CODE/, independently of process working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ET_TRANSITION_PATH = PROJECT_ROOT / "DATA" / "parameters" / "et_transition.json"
FEATURE_NAMES = ("lat", "lat_above_25", "lat_above_35", "SST", "VWS")
SCHEMA_VERSION = 1
TS_THRESHOLD_MS = 15.84
KT_TO_MS = 1852.0 / 3600.0


def _decode(x):
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8", errors="replace").replace("\x00", "").strip().upper()
    if x is None or pd.isna(x):
        return ""
    return str(x).replace("\x00", "").strip().upper()


def _grid_nearest(values, targets, cyclic=False):
    """Nearest lat/lon index. Handles descending latitude and 0/360 wrapping."""
    v = np.asarray(values, dtype=float)
    t = np.asarray(targets, dtype=float)
    if v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError("Invalid environmental grid coordinate")
    if cyclic:
        # Naive full distances would create an enormous storm-by-grid array.
        start = float(v[0])
        step = float(np.median(np.diff(v)))
        if step <= 0 or not np.allclose(np.diff(v), step, rtol=0, atol=1e-5):
            raise ValueError("Longitude grid must be increasing and regular")
        return np.rint(((t - start) % 360.0) / step).astype(int) % len(v)
    asc = v[0] < v[-1]
    vv = v if asc else v[::-1]
    pos = np.searchsorted(vv, t)
    l = np.clip(pos - 1, 0, len(vv) - 1)
    r = np.clip(pos, 0, len(vv) - 1)
    idx = np.where(np.abs(vv[l] - t) <= np.abs(vv[r] - t), l, r)
    return idx if asc else len(vv) - 1 - idx


def _fill_environment(df, latitudes, longitudes, base_dir, *, variables=("SST", "VWS")):
    """Sample ACTUAL year/month rasters, no climatological substitution."""
    df = df.copy()
    lat = df["lat"].to_numpy(float)
    lon = df["lon"].to_numpy(float)
    if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
        raise ValueError("Missing latitude/longitude in ET risk set")
    ilat = _grid_nearest(latitudes, lat)
    ilon = _grid_nearest(longitudes, lon, cyclic=True)
    shape = (len(latitudes), len(longitudes))
    yearly = Path(base_dir) / "env_yearly"
    for stem in variables:
        df[stem] = np.nan
        output = np.full(len(df), np.nan)
        for month, pos in df.groupby("time_month").indices.items():
            path = yearly / f"{stem}_{month.year}_{month.month}.npy"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing actual historical ET environment: {path}"
                )
            grid = np.load(path, mmap_mode="r", allow_pickle=False)
            if grid.shape != shape:
                raise ValueError(f"{path}: expected shape {shape}, got {grid.shape}")
            output[pos] = grid[ilat[pos], ilon[pos]]
        df[stem] = output
    return df


def extract_transition_episodes(
    ibtracs: xr.Dataset,
    basins=("NA", "WP", "SI", "SP"),
    *,
    base_dir=PROJECT_ROOT,
    max_gap_hours=6.0,
    first_episode_only=True,
    ts_threshold_ms=TS_THRESHOLD_MS,
    fill_environment=True,
    environment_variables=("SST", "VWS"),
):
    """Extract TS-strength risk intervals including terminal competing exits.

    One record is the interval [time, next_time] starting while tropical and
    at TS strength. y=1 iff next nature is ET; next TS/sub-TS, DS, SS, MX, NR
    etc. are y=0, with censoring after this interval. A missing/gapped next
    observation ends the eligible spell without inventing time at risk.

    first_episode_only=True matches a simulator that stops on the first sub-TS
    exit. Set False to estimate a hazard over all reintensification episodes.
    """
    if not (np.isfinite(max_gap_hours) and max_gap_hours > 0):
        raise ValueError("max_gap_hours must be positive")
    ds = ibtracs.isel(quadrant=0, drop=True) if "quadrant" in ibtracs.dims else ibtracs
    required = ("sid", "basin", "lat", "lon", "global_nature", "global_wind_10min")
    missing = [v for v in required if v not in ds]
    if missing:
        raise KeyError(f"Harmonized IBTrACS missing {missing}")
    optional = [
        "iso_time",
        "time",
        "track_type",
        "global_nature_conflict",
        "global_nature_explicit_et",
        "global_nature_source",
    ]
    cols = list(required) + [v for v in optional if v in ds and v not in required]
    df = ds[cols].to_dataframe().reset_index()
    for col in ("sid", "basin", "global_nature", "track_type"):
        if col in df:
            df[col] = df[col].map(_decode)
    if "track_type" in df:
        df = df[df["track_type"].isin(("MAIN", ""))].copy()
    # Prefer encoded actual datetimes; iso_time is robust for decode_times=False.
    if "iso_time" in df:
        df["time_obs"] = pd.to_datetime(df["iso_time"].map(_decode), errors="coerce")
    elif "time" in df:
        df["time_obs"] = pd.to_datetime(df["time"], errors="coerce")
    else:
        raise KeyError("Need iso_time or datetime time coordinate")
    df = df.loc[df["basin"].isin([str(b).upper() for b in basins])]
    df = df.dropna(subset=["time_obs", "lat", "lon", "sid"]).copy()
    df = df[df["sid"] != ""].copy()  # preserve ET endpoint even if wind is missing
    df = df.sort_values(["sid", "time_obs"]).drop_duplicates(["sid", "time_obs"])
    threshold_kt = float(ts_threshold_ms) / KT_TO_MS
    records = []
    for sid, g in df.groupby("sid", sort=False):
        g = g.reset_index(drop=True)
        nat = g["global_nature"].to_numpy()
        winds = g["global_wind_10min"].to_numpy(float)
        times = g["time_obs"].to_numpy(dtype="datetime64[ns]")
        active = (nat == "TS") & np.isfinite(winds) & (winds >= threshold_kt)
        started = False
        episode = 0
        in_spell = False
        for i in range(len(g) - 1):
            if not active[i]:
                if first_episode_only and started:
                    break
                in_spell = False
                continue
            if not in_spell:
                started = True
                episode += 1
                in_spell = True
            dt = float((times[i + 1] - times[i]) / np.timedelta64(1, "h"))
            if not np.isfinite(dt) or dt <= 0 or dt > max_gap_hours:
                if first_episode_only:
                    break
                in_spell = False
                continue
            next_nat = nat[i + 1]
            # Include the competing-exit interval, then terminate risk set.
            if next_nat == "ET":
                reason = "ET"
            elif next_nat != "TS":
                reason = "other_status"
            elif not active[i + 1]:
                reason = "below_TS_or_missing_wind"
            else:
                reason = "continued"
            row = g.iloc[i].to_dict()
            row.update(
                sid=sid,
                episode=episode,
                time=times[i],
                next_time=times[i + 1],
                next_nature=next_nat,
                dt_hours=dt,
                et_transition=int(reason == "ET"),
                exit_reason=reason,
            )
            records.append(row)
            if reason != "continued":
                if first_episode_only:
                    break
                in_spell = False
    if not records:
        raise ValueError("No eligible tropical ET risk intervals")
    out = pd.DataFrame(records)
    out["time_month"] = pd.to_datetime(out["time"]).dt.to_period("M").dt.to_timestamp()
    out = out.reset_index(drop=True)
    if fill_environment:
        reference = Path(base_dir) / "Monthly_mean_SST.nc"
        with xr.open_dataset(reference) as ds_grid:
            latitudes = ds_grid.latitude.values
            longitudes = ds_grid.longitude.values
        out = _fill_environment(
            out, latitudes, longitudes, base_dir, variables=environment_variables
        )
    return out


def et_features(rows):
    """Return 5 numerical features and the basin codes, without targets."""
    if isinstance(rows, dict):
        rows = pd.DataFrame([rows])
    lat = np.abs(rows["lat"].to_numpy(dtype=float))
    a = np.column_stack(
        [
            lat / 10.0,
            np.maximum(lat - 25.0, 0.0) / 10.0,
            np.maximum(lat - 35.0, 0.0) / 10.0,
            rows["SST"].to_numpy(float),
            rows["VWS"].to_numpy(float),
        ]
    )
    return pd.DataFrame(a, columns=FEATURE_NAMES, index=rows.index).assign(
        basin=[_decode(v) for v in rows["basin"]]
    )


def _design(rows, params):
    feat = et_features(rows)
    x = feat[list(FEATURE_NAMES)].to_numpy(float)
    basin = feat["basin"].to_numpy(object)
    if not np.isfinite(x).all():
        raise ValueError("ET model requires finite latitude, SST and VWS")
    allowed = params["basins"]
    invalid = sorted(set(basin) - set(allowed))
    if invalid:
        raise ValueError(f"ET is not calibrated for basin(s) {invalid}")
    z = (x - np.asarray(params["mean"])) / np.asarray(params["scale"])
    # All K categorical columns, centered to sum to zero. Joint ridge makes
    # the otherwise redundant coefficient direction uniquely identified.
    b = (basin[:, None] == np.asarray(allowed)[None, :]).astype(float)
    b -= 1.0 / len(allowed)
    return np.column_stack((np.ones(len(z)), z, b))


def fit_et_transition(
    transition_episodes: pd.DataFrame, *, ridge_features=1e-4, ridge_basins=1e-4
):
    """Fit pooled complementary-log-log model with regularized basin intercepts.

    Keep event labels/dt separate from feature matrix; do not rebalance events.
    Expects manually audited complete SST/VWS (no silent dropping of ET events).
    """
    if len(transition_episodes) == 0:
        raise ValueError("ET fitting data empty")
    y = transition_episodes["et_transition"].to_numpy(dtype=int)
    dt = transition_episodes["dt_hours"].to_numpy(dtype=float)
    if not np.isin(y, [0, 1]).all() or y.sum() == 0:
        raise ValueError("Need binary y with at least one ET transition")
    if not (np.isfinite(dt).all() and (dt > 0).all()):
        raise ValueError("Invalid dt_hours for ET fitting")
    feat = et_features(transition_episodes)
    raw = feat[list(FEATURE_NAMES)].to_numpy(float)
    basin = feat["basin"].to_numpy(object)
    if not np.isfinite(raw).all():
        raise ValueError(
            "ET features contain NaN/Inf: audit excluded rows before fitting"
        )
    basins = sorted(set(basin))
    if len(basins) < 1:
        raise ValueError("No basins")
    mean = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    params = {
        "schema_version": SCHEMA_VERSION,
        "link": "complementary_log_log",
        "event": "first_TS_strength_to_ET",
        "feature_names": list(FEATURE_NAMES),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "basins": basins,
        "ridge_features": float(ridge_features),
        "ridge_basins": float(ridge_basins),
        "n_intervals": int(len(y)),
        "n_events": int(y.sum()),
        "time_unit": "hours",
        "SST_units": "same_as_env_yearly_SST",
        "VWS_units": "same_as_env_yearly_VWS",
        "ts_threshold_ms": TS_THRESHOLD_MS,
    }
    X = _design(transition_episodes, params)
    n_num = len(FEATURE_NAMES)
    log_dt = np.log(dt)

    def objective(beta):
        logH = np.clip(X @ beta + log_dt, -50, 20)
        H = np.exp(logH)
        log_event = np.log(-np.expm1(-H))
        nll = -np.where(y == 1, log_event, -H).mean()
        p = ridge_features * np.sum(beta[1 : 1 + n_num] ** 2) + ridge_basins * np.sum(
            beta[1 + n_num :] ** 2
        )
        return nll + p

    beta0 = np.zeros(X.shape[1])
    beta0[0] = np.log(max(y.mean() / dt.mean(), 1e-10))
    result = minimize(
        objective, beta0, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-12}
    )
    if not result.success:
        raise RuntimeError(f"ET fitting failed: {result.message}")
    params["beta"] = result.x.tolist()
    params["loss"] = float(result.fun)
    return params


def predict_et_probability(X_raw, dt_hours, params):
    """P(ET in next dt_hours | currently TS strength), always 1-D array.

    Input can be a pandas dataframe, or a single dict with keys
    lat, SST, VWS, basin. No hidden unit conversions or fallback for basins.
    """
    if params.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported ET parameter schema")
    X = _design(X_raw, params)
    dt = np.broadcast_to(np.asarray(dt_hours, dtype=float), (len(X),))
    if not (np.isfinite(dt).all() and (dt >= 0).all()):
        raise ValueError("dt_hours must be finite and nonnegative")
    beta = np.asarray(params["beta"], dtype=float)
    if X.shape[1] != len(beta):
        raise ValueError("ET model coefficient dimension mismatch")
    rate = np.exp(np.clip(X @ beta, -50, 20))
    return -np.expm1(-dt * rate)


def save_et_transitions(et_model: dict, et_model_path=DEFAULT_ET_TRANSITION_PATH):
    """Save numerical coefficients + scaler + basin encoding as portable JSON."""
    path = Path(et_model_path)
    if path.suffix.lower() != ".json":
        raise ValueError("ET model is JSON; use a .json filename")
    if et_model.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Invalid ET model schema")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(et_model, indent=2, allow_nan=False), encoding="utf-8")
    return path


def load_et_transitions(et_model_path=DEFAULT_ET_TRANSITION_PATH):
    path = Path(et_model_path)
    model = json.loads(path.read_text(encoding="utf-8"))
    if (
        model.get("schema_version") != SCHEMA_VERSION
        or model.get("link") != "complementary_log_log"
    ):
        raise ValueError("Incompatible ET model")
    if model.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("ET feature schema mismatch")
    expected = 1 + len(FEATURE_NAMES) + len(model["basins"])
    if len(model["beta"]) != expected:
        raise ValueError("ET coefficient dimension mismatch")
    return model


class ETTransitionPredictor:
    """Lightweight scalar predictor for the simulator's innermost time loop."""

    def __init__(self, params):
        if params.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Incompatible ET model")
        self.basins = tuple(params["basins"])
        self.mean = np.asarray(params["mean"], float)
        self.scale = np.asarray(params["scale"], float)
        beta = np.asarray(params["beta"], float)
        k = len(self.basins)
        if beta.size != 1 + len(FEATURE_NAMES) + k:
            raise ValueError("ET model coefficient dimension mismatch")
        self.slopes = beta[1 : 1 + len(FEATURE_NAMES)] / self.scale
        # Precompute the standardized intercept and centered basin contrasts.
        baseline = beta[0] - np.dot(self.mean, self.slopes)
        offsets = beta[1 + len(FEATURE_NAMES) :]
        self.log_intercepts = {
            basin: float(baseline + offsets[i] - offsets.mean())
            for i, basin in enumerate(self.basins)
        }

    def probability(self, *, basin, lat, sst, vws, dt_hours=3.0):
        if basin not in self.log_intercepts:
            raise ValueError(f"ET not calibrated for basin {basin!r}")
        x = np.asarray(
            [
                abs(lat) / 10.0,
                max(abs(lat) - 25, 0) / 10.0,
                max(abs(lat) - 35, 0) / 10.0,
                sst,
                vws,
            ],
            dtype=float,
        )
        if not (np.isfinite(x).all() and np.isfinite(dt_hours) and dt_hours >= 0):
            raise ValueError("Nonfinite ET predictors or invalid dt")
        rate = np.exp(
            np.clip(self.log_intercepts[basin] + np.dot(self.slopes, x), -50, 20)
        )
        return float(-np.expm1(-dt_hours * rate))
