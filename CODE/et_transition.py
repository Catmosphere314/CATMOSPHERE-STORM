"""Framework for estimating the Extra-Tropical transition.

The interest is not into stopping the pressure process when switching to ET status,
it's rather for clear identification of times when cyclonic structure is still effective.

"""


import pandas as pd
import numpy as np
import xarray as xr
from pathlib import Path
import os
from CODE.preprocessing import _nearest_indices

DEFAULT_ET_TRANSITION_PATH = Path(__file__).parent.parent / "DATA" / "ET_TRANSITIONS.npz"
__location__ = os.path.realpath(os.getcwd())  # TEMP FIX?
dir_path = __location__


def _fill_environment(
    df: pd.DataFrame,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    base_dir: str,
) -> pd.DataFrame:
    """Sample historical monthly environmental fields along IBTrACS tracks.

    Each (year, month, variable) field is loaded only once.
    No climatology fallback is permitted.
    """
    yearly = os.path.join(base_dir, "env_yearly")
    variables = ("VWS", "RH600", "SST")

    df = df.copy()

    if df[["lat", "lon", "time_month"]].isna().any().any():
        raise ValueError("Missing coordinates or observation dates.")

    # Preallocate output arrays
    results = {
        var: np.full(len(df), np.nan, dtype=float)
        for var in variables
    }

    coordinates = df[["lat", "lon"]].to_numpy(dtype=float)

    # Compute spatial indices only once
    ilat = _nearest_indices(latitudes, coordinates[:, 0])
    ilon = _nearest_indices(
        longitudes, coordinates[:, 1], cyclic=True
    )

    groups = df.groupby("time_month").indices

    expected_shape = (len(latitudes), len(longitudes))

    for yr_mo, positions in sorted(groups.items()):

        for stem in variables:

            path = os.path.join(
                yearly,
                f"{stem}_{yr_mo.year}_{yr_mo.month}.npy",
            )

            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"Missing actual ERA5 field: {path}"
                )

            field = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )

            if field.shape != expected_shape:
                raise ValueError(
                    f"Unexpected {path} shape {field.shape}; "
                    f"expected {expected_shape}"
                )

            results[stem][positions] = field[
                ilat[positions],
                ilon[positions],
            ]

    for stem, values in results.items():
        df[stem] = values

    return df        

    

def extract_transition_episodes(ibtracs : xr.Dataset, basins : list[int]) -> pd.DataFrame:
    """Extract the transition episodes necessary for fitting ET model.
    
    Args:
        ibtracs : xr.Dataset, the IBTRACS dataset
        basins : list, the basins to consider

    Returns:
        ????
        
    """
    df1 = ibtracs.isel(quadrant=0).to_dataframe()[
        [
            "lat",
            "lon",
            "sid",
            "season",
            "number",
            "basin",
            "subbasin",
            "name",
            "iso_time",
            "track_type",
            "main_track_sid",
            "signed_dist2land",
            "dist2land",
            "landfall",
            "global_rmw",
            "global_wind_10min",
            "global_category",
            "global_pressure",
            "global_nature",
        ]
    ]


    # Decode byte strings
    def decode_string(x):
        if isinstance(x, bytes):
            return x.decode("utf-8", errors="ignore").strip()
        return str(x).strip()


    df["sid"] = df["sid"].map(decode_string)
    df["name"] = df["name"].map(decode_string)
    df["basin"] = df["basin"].map(decode_string)
    df["track_type"] = df["track_type"].map(decode_string)
    df["global_nature"] = df["global_nature"].map(decode_string)


    df["time"] = pd.to_datetime(
        df["iso_time"].map(decode_string),
        errors="coerce",
    )
    df["time_month"] = (
        df["time"].dt.to_period("M").dt.to_timestamp()
    )

    # Identify consecutive observations before filtering
    df = df.dropna(subset=["time"]).sort_index()

    storm_groups = df.groupby(level="storm")

    df["next_nature"] = storm_groups["global_nature"].shift(-1)
    df["next_time"] = storm_groups["time"].shift(-1)

    df["dt_hours"] = (
        df["next_time"] - df["time"]
    ).dt.total_seconds() / 3600


    basins=["NA", "EP", "WP", "SP", "NI", "SI"]
    # Select eligible observations
    clean_df = df.loc[
        (df["global_wind_10min"] >= 15.8)
        & (df["global_nature"] == "TS")
        & (df["next_nature"].isin(["TS", "ET"]))
        & (df["basin"].isin(basins))
        & (df["dt_hours"] <= 6)  # temp fix
    ].copy()

    # Binary transition target
    clean_df["et_transition"] = (
        clean_df["next_nature"] == "ET"
    ).astype("int8")

    clean_df = clean_df.dropna(subset=["lat", "lon"])

    # Read the reference environmental grid
    with xr.open_dataset(
        os.path.join(__location__, "Monthly_mean_SST.nc")
    ) as ds:
        latitudes = ds.latitude.values
        longitudes = ds.longitude.values

    # Sample actual historical environmental conditions
    clean_df = _fill_environment(
        df=clean_df,
        latitudes=latitudes,
        longitudes=longitudes,
        base_dir=__location__,
    )

    return clean_df.sort_index()

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)
from scipy.optimize import minimize

def et_features(episode_df) -> pd.DataFrame:
    """Extra-tropical transition features.
    
    Args:
        episode_df : pd.DataFrame
            Contains the episode dataframe of harmonized IBTRACS
    
    Returns:
        pd.DataFrame
        
    Notes:
        The features have been selected from a separate analysis
        of the ET transition. 
        
    """
    
    lat = np.abs(episode_df["lat"].to_numpy(float))

    return pd.DataFrame(
        {
            "lat": lat / 10,
            "lat_above_25": np.maximum(lat - 25, 0) / 10,
            "lat_above_35": np.maximum(lat - 35, 0) / 10,
            "SST": episode_df["SST"].to_numpy(float),
            "VWS": episode_df["VWS"].to_numpy(float),
            "basin": episode_df["basin"],
        },
        index=episode_df.index,
    )




def fit_et_transition(transition_episodes : pd.DataFrame) -> dict:
    """Fit the Log-Log ET transition model."""

    et_df = et_features(transition_episodes)

    # Prepare SKLearn scalers
    cat_scaler = OneHotEncoder(handle_unknown="ignore")
    num_scaler = StandardScaler()

    preprocessing = make_column_transformer(
        (num_scaler, make_column_selector(dtype_include=np.number)),
        (cat_scaler, make_column_selector(dtype_include=object)),
    )

    X_fit = np.column_stack(
        [
            np.ones(len(et_df)),
            preprocessing.fit_transform(et_df),
        ]
    )
    y_fit = et_df["et_transition"].to_numpy(dtype=int)
    dt_fit = et_df["dt_hours"].to_numpy(dtype=float)

    def neg_log_likelihood(beta) -> float:
        log_hazard = X_fit @ beta
        H = np.exp(np.clip(log_hazard + np.log(dt_fit), -30, 15))

        # Stable log(1 - exp(-H))
        log_p_et = np.log(-np.expm1(-H))

        log_likelihood = np.where(y_fit == 1, log_p_et, -H)

        ridge = 1e-4 * np.sum(beta[1:] ** 2)
        return -log_likelihood.mean() + ridge

    initial_rate = max(y_fit.mean() / dt_fit.mean(), 1e-8)
    beta0 = np.zeros(X_fit.shape[1])
    beta0[0] = np.log(initial_rate)

    result = minimize(
        neg_log_likelihood,
        beta0,
        method="L-BFGS-B",
    )

    if not result.success:
        raise RuntimeError(result.message)

    beta = result.x

    return {
        "beta" : result.x,
        "scaler" : preprocessing,
        }

def predict_et_probability(X_raw : pd.DataFrame, dt_hours : float, params : dict) -> float:
    """Predict the Extra-Tropical transition based on the fitted ET model."""
    et_df = et_features(X_raw)

    scaler = params["scaler"]
    X_pred = np.column_stack(
            [
                np.ones(len(et_df)),
                scaler.transform(et_df),
            ]
        )

    rate = np.exp(np.clip(X_pred @ params["beta"], -30, 15))
    return -np.expm1(-dt_hours * rate)

# Need to add load/save the dict from fit_et_transition

def save_et_transitions(et_models : dict, et_model_path : Path) -> None:
    

    for i in et_models print("....")





    
