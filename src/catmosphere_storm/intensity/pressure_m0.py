"""Basin-level James–Mason M0 pressure tendency, independent of notebook scope.

All pressures in hPa, tendencies in hPa / 3h, RH600 in percent,
VWS in the units saved by the historical environmental field pipeline.
A PI *soft* kernel saturates when pressure drops below MONTHLY PI;
there is no hard PI pressure floor in this model.
"""
from dataclasses import dataclass
import numpy as np

BASINS = {"EP": 0, "NA": 1, "NI": 2, "SI": 3, "SP": 4, "WP": 5}
D_GRID = (0.01, 0.02, 0.035, 0.05, 0.075, 0.11)


def _features(dp_prev, p, pi, vws, rh, d):
    dp_prev, p, pi, vws, rh = np.broadcast_arrays(
        np.asarray(dp_prev, float), np.asarray(p, float), np.asarray(pi, float),
        np.asarray(vws, float), np.asarray(rh, float))
    return np.stack([dp_prev, np.exp(-d * np.maximum(p - pi, 0)), vws, rh], axis=-1)


@dataclass
class M0Model:
    d: float
    beta: np.ndarray
    mean_x: np.ndarray
    std_x: np.ndarray
    intercept: float

    def predict(self, frame):
        x = _features(frame["DP0"], frame["Pressure"], frame["PI"],
                      frame["VWS"], frame["RH600"], self.d)
        return self.intercept + ((x - self.mean_x) / self.std_x) @ self.beta

    def step(self, dp_prev, p, pi, vws, rh):
        x = _features(dp_prev, p, pi, vws, rh, self.d)
        val = self.intercept + np.sum((x - self.mean_x) / self.std_x * self.beta, axis=-1)
        return float(val) if np.ndim(val) == 0 else val

    def to_dict(self):
        return {"type": "M0", "d": float(self.d), "beta": self.beta.tolist(),
                "mean_x": self.mean_x.tolist(), "std_x": self.std_x.tolist(),
                "intercept": float(self.intercept), "unit": "hPa_per_3h",
                "pi_policy": "soft_clamped_kernel"}

    @classmethod
    def from_dict(cls, obj):
        if obj.get("type") != "M0" or obj.get("pi_policy") != "soft_clamped_kernel":
            raise ValueError("Incompatible pressure M0 model format")
        return cls(float(obj["d"]), np.asarray(obj["beta"], float),
                   np.asarray(obj["mean_x"], float),
                   np.asarray(obj["std_x"], float), float(obj["intercept"]))


def fit_m0(frame, d_grid=D_GRID, ridge=0.5):
    """Matches the M0 family/feature transformation from the Step-2 notebook.

    Fixed grid profile for d; nonnegative PI kernel coefficient.
    Penalization is on standardized predictor coefficients only.
    """
    y = np.asarray(frame["DP1"], float)
    best = None
    for d in d_grid:
        x = _features(frame["DP0"], frame["Pressure"], frame["PI"],
                      frame["VWS"], frame["RH600"], float(d))
        mu, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale < 1e-8] = 1.0
        xs, yc = (x - mu) / scale, y - y.mean()
        a = np.vstack((xs, np.sqrt(ridge) * np.eye(4)))
        target = np.r_[yc, np.zeros(4)]
        beta = np.linalg.lstsq(a, target, rcond=None)[0]
        if beta[1] < 0:
            keep = np.array([0, 2, 3])
            beta = np.zeros(4)
            beta[keep] = np.linalg.lstsq(a[:, keep], target, rcond=None)[0]
        icpt = float(y.mean())
        mse = float(np.mean((y - (icpt + xs @ beta))**2))
        if best is None or mse < best[0]:
            best = (mse, M0Model(float(d), beta, mu, scale, icpt))
    return best[1]


def read_observations(path):
    """Use exact sidecar schema from Step-4 pressure preprocessing.

    Storm ID grouping + 3-hour intervals prevent leakage across storm fragments.
    """
    import pandas as pd
    with np.load(path, allow_pickle=False) as npz:
        frame = pd.DataFrame({k: npz[k] for k in npz.files})
    cols = ["DP0", "DP1", "Pressure", "Latitude", "Longitude", "VWS",
            "RH600", "PI", "MSLP", "time_days", "dt_before_h", "dt_after_h"]
    missing = sorted(set(cols + ["basin_idx", "storm_id", "Year"]) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing pressure-observation columns: {missing}")
    ok = np.isfinite(frame[cols].to_numpy(float)).all(axis=1)
    ok &= (frame["PI"] > 0) & (frame["MSLP"] > 0) & (frame["Pressure"] > 0)
    ok &= (abs(frame["dt_before_h"] - 3) < 0.06)
    ok &= (abs(frame["dt_after_h"] - 3) < 0.06)
    frame = frame.loc[ok].copy()
    for k in ("basin_idx", "storm_id", "Year"):
        frame[k] = frame[k].astype(int)
    frame["storm_start_year"] = frame.groupby(["basin_idx", "storm_id"])["Year"].transform("min")
    frame["PI_gap"] = np.maximum(0.0, frame.Pressure - frame.PI)
    return frame


def split_by_year(frame, fraction=0.25):
    years = np.sort(frame.storm_start_year.unique())
    if len(years) < 12:
        raise ValueError("Not enough historical years for chronological storm holdout")
    n = max(3, int(np.ceil(fraction * len(years))))
    cutoff = int(years[-n])
    a = frame.loc[frame.storm_start_year < cutoff].copy()
    b = frame.loc[frame.storm_start_year >= cutoff].copy()
    if min(len(a), len(b)) < 25:
        raise ValueError("Insufficient observations for train and test")
    if set(a.storm_id).intersection(b.storm_id):
        raise AssertionError("Storms leaked across split")
    return a, b, cutoff
