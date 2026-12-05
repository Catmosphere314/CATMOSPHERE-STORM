"""Framework to handle various agencies and filling missing values in IBTrACS data.


Notes:
    For wind, it performs a two-step harmonization:
        1. Convert all wind speeds to a common averaging period (1-minute) using the reversed Knapp-Kruk conversion factors.
        2. Apply a land-ocean correction based on the signed distance to the nearest coastline
        and the radius of maximum winds (RMW) to account for the landfall weakening effect
    For nature, it resolves ambiguous storm classifications based on a priority list of agencies.
    For pressure, it is reserved for future harmonization.
    The harmonization process is hierarchical, starting with the highest-priority agency and filling in missing values from lower-priority agencies.
"""

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
import os
from sklearn.linear_model import LinearRegression

"""Agency priority for wind and nature harmonization. The first agency in the list has the highest priority."""

AGENCY_PRIORITY = {
    "NA": ("usa",),
    "EP": ("usa",),
    "WP": ("tokyo", "usa", "cma"),
    "NI": ("newdelhi", "usa"),
    "SI": ("reunion", "bom", "usa"),
    "SP": ("bom", "nadi", "wellington", "usa"),
}


"""Scale and shift used by agencies to convert their internal Dvorak 1-minute sustained winds to
the officially reported values that are in IBTrACS. From Table 1 in:

Knapp, K.R. & Kruk, M.C. (2010): Quantifying Interagency Differences in Tropical Cyclone Best-Track
Wind Speed Estimates. Monthly Weather Review 138(4): 1459–1473.
https://journals.ametsoc.org/view/journals/mwre/138/4/2009mwr3123.1.xml"""

IBTRACS_AGENCY_1MIN_WIND_FACTOR = {
    "usa": [1.0, 0.0],
    "tokyo": [0.60, 23.3],
    "newdelhi": [1.0, 0.0],
    "reunion": [0.88, 0.0],
    "bom": [0.88, 0.0],
    "nadi": [0.88, 0.0],
    "wellington": [0.88, 0.0],
    "cma": [0.871, 0.0],
    "hko": [0.9, 0.0],
    "ds824": [1.0, 0.0],
    "td9636": [1.0, 0.0],
    "td9635": [1.0, 0.0],
    "neumann": [0.88, 0.0],
    "mlc": [1.0, 0.0],
}


#################################
#        WIND CONVERSIONS
#################################


def wind_conversion_factor(dist2land: float, rmw: float = 40.0) -> float:
    """Compute the land-ocean wind conversion factor based on the signed distance to the nearest coastline and the radius of maximum winds (RMW).

    Args:
        dist2land : signed coastline distance (km)
                    Positive offshore, negative inland.
        rmw         : radius of maximum winds (km) - default to 40 km, typical for tropical cyclones.

    Notes:
        The conversion factor is based on the WMO recommendations.
        In GUIDELINES FOR CONVERTING BETWEEN VARIOUS WIND AVERAGING PERIODS IN TROPICAL CYCLONE CONDITIONS
        from Harper et al.
    """

    ratio = np.clip(dist2land / rmw, -1, 1)
    land_fraction = np.arccos(ratio) / np.pi

    return 0.93 - 0.09 * land_fraction


def convert_wind_speed_to_1min(wind: float, agency: str) -> float:
    """Convert agency-reported wind to 1-minute sustained wind using Knapp-Kruk conversion factors.

    Args:
        wind  : original agency wind (knots)
        agency : agency name (str)

    Returns:
        float: 1-minute sustained wind (knots)
    """
    if agency not in IBTRACS_AGENCY_1MIN_WIND_FACTOR:
        raise ValueError(f"Unknown agency: {agency}")

    scale, shift = IBTRACS_AGENCY_1MIN_WIND_FACTOR[agency]
    return (wind - shift) / scale


def harmonize_wind(
    wind: float, agency: str, dist2land: float, rmw: float = 40.0
) -> float:
    """Transform agency-reported wind to 10-minute sustained wind using Knapp-Kruk and landfall weakening corrections.

    Args:
        wind  : original agency wind (knots)
        agency : agency name (str)
        dist2land : signed coastline distance (km)
        rmw         : radius of maximum winds (km)

    Notes:
        It is a two-step process:
            1. Convert agency-reported wind to 1-minute sustained wind using Knapp-Kruk conversion factors.
            2. Apply a land-ocean correction based on the signed distance to the nearest coastline and the radius of maximum winds (RMW) to account for the landfall weakening

    """
    wind_1min = convert_wind_speed_to_1min(wind, agency)

    K = wind_conversion_factor(dist2land, rmw)

    return wind_1min * K


#################################
#        RMW MODELING
#################################


def fit_rmw_model(df: pd.DataFrame) -> dict[str, float]:
    """Fit an exponential RMW model for a given basin."""

    data = df[["wind_ms", "rmw_km"]].dropna()
    data = data.loc[(data["rmw_km"] > 0) & (data["wind_ms"] > 0)]

    X = data[["wind_ms"]].to_numpy()
    y = np.log(data["rmw_km"].to_numpy())

    model = LinearRegression().fit(X, y)

    residuals = y - model.predict(X)

    return {
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_),
        "sigma": float(residuals.std(ddof=2)),
        "smearing": float(np.exp(residuals).mean()),
        "r2_log": float(model.score(X, y)),
    }


def predict_rmw(
    df: pd.DataFrame,
    model_params: dict,
    conditional_mean: bool = False,
) -> pd.Series:
    """Predict RMW in kilometres."""

    y_log = model_params["intercept"] + model_params["slope"] * df["wind_ms"]

    rmw = np.exp(y_log)

    if conditional_mean:
        rmw *= model_params["smearing"]

    return rmw


############################
##     IBTRACS HARMONIZER
############################
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error


class IBTrACSHarmonizer:
    def __init__(
        self,
        wind_priority=None,
        nature_priority=None,
        nature_policy="conservative",
    ):
        self.wind_priority = wind_priority
        self.nature_priority = nature_priority
        self.nature_policy = nature_policy

        self.wind_corrections = {}
        self.pressure_corrections = {}

    def prepare(self, ds: xr.Dataset) -> pd.DataFrame:
        """Decode variables and identify valid observations."""
        agency_prefix = [
            agency for _, agencies in AGENCY_PRIORITY.items() for agency in agencies
        ]
        columns_to_keep = [
            "sid",
            "season",
            "number",
            "basin",
            "subbasin",
            "name",
            "nature",
            "iflag",
            "iso_time",
            "usa_sshs",
            "usa_rmw",
            "tokyo_grade",
            "cma_cat",
            "newdelhi_grade",
            "reunion_rmw",
            "bom_rmw",
            "landfall",
            "dist2land",
        ] + [
            f"{agency}_{var}"
            for agency in agency_prefix
            for var in ["wind", "pres", "lat", "lon"]
        ]
        return ds.isel(quadrant=0).to_dataframe()[columns_to_keep]

    def audit_coverage(self, ibtracs_df: pd.DataFrame) -> None:
        """Compute agency-level coverage and overlap for wind."""
        for basin, basin_df in ibtracs_df.groupby("basin"):
            print("Basin:", basin, "Agencies:", AGENCY_PRIORITY[basin])
            candidates = AGENCY_PRIORITY[basin]
            available = basin_df[candidates[0] + "_wind"].notna().copy()

            for agency in candidates[1:]:
                new = ~available & basin_df[agency + "_wind"].notna()
                print(
                    agency,
                    "additional observations:",
                    new.sum(),
                    "coverage gain:",
                    new.mean() * 100,
                )
                available |= basin_df[agency + "_wind"].notna()
            print("Final coverage:", available.mean() * 100)

    def convert_winds(self, ibtracs_df: pd.DataFrame) -> pd.DataFrame:
        """Convert all winds to 1-minute convention according to the Knapp-Kruk conversion factors.

        Notes:
            It already integrate the differences in terms of X-min sustained winds.

        """

        agency_winds = [
            agency + "_wind"
            for _, agencies in AGENCY_PRIORITY.items()
            for agency in agencies
        ]

        for agency_wind in agency_winds:
            if agency_wind.split("_")[0] in IBTRACS_AGENCY_1MIN_WIND_FACTOR:
                factors = IBTRACS_AGENCY_1MIN_WIND_FACTOR[agency_wind.split("_")[0]]
                ibtracs_df[agency_wind] = (
                    ibtracs_df[agency_wind] - factors[1]
                ) + factors[0]

        return ibtracs_df

    def fit_wind_corrections(self, ibtracs_df: pd.DataFrame) -> dict:
        """Estimate interagency statistical corrections.

        Args:
            Preprocessed IBTRACS dataframe

        Returns:
            dict[basin : dict[models for corrections]]

        Notes:
            The interagency wind correction models fitted are only hierarchical
            i.e. if basin is WP, tokyo = a + b*usa and tokyo = a + b*cma will be fitted
            Also, the models are fitted basin-specific to avoid divergence between training and use.

        """

        models = {}

        for basin, agencies in AGENCY_PRIORITY:
            models[basin] = {}
            if len(agencies) == 1:
                continue
            agency_ref = agencies[0]

            ibtracs_basin = ibtracs_df.loc[
                (ibtracs_df["basin"] == basin) & (ibtracs_df[agency_ref].notna())
            ]
            agency_ref_scaler = StandardScaler()
            agency_ref_wind = agency_ref_scaler.fit_transform(
                ibtracs_basin[agency_ref + "_wind"]
            )
            for agency in agencies[1:]:
                print(f"{basin} : fitting the {agency_ref}-{agency} model")
                ibtracs_agency = ibtracs_basin.loc[
                    ibtracs_basin[agency + "_wind"].notna()
                ]
                agency_scaler = StandardScaler()
                agency_wind = agency_scaler.fit_transform(
                    ibtracs_agency[agency + "_wind"]
                )
                correction_model = LinearRegression()
                correction_model.fit(X=agency_wind, y=agency_ref_wind)
                models[basin][agency_ref + "_" + agency] = correction_model

                print(
                    root_mean_squared_error(
                        ibtracs_basin[agency_ref + "_wind"],
                        agency_scaler.inverse_transform(
                            correction_model.predict(agency_wind)
                        ),
                    )
                )
                print(
                    f"{agency_ref} = {correction_model.intercept_} + {correction_model.coef_} * {agency}"
                )

        return models

    def harmonize_1min_wind(
        self, ibtracs_df: pd.DataFrame, models: dict
    ) -> pd.DataFrame:
        """Hierarchical wind reconstruction.

        Args:
            ibtracs_df : preprocessed IBTRACS dataframe
            models : models from the fit_wind_corrections call

        Returns:
            ibtracs_df with new column [wind_1min] being the harmonized wind basin-based.
        """

    def harmonize_nature(self, ds: xr.Dataset):
        """Resolve ambiguous storm classifications - use by order of priority the available status"""

    def get_10min_winds(self, ibtracs_df: pd.DataFrame):
        """Convert the 1min harmonized winds to 10min based on the WMO recommendations."""

        # 1 - need to fit RMW model

        # 2 - need to predict missing RMW

        # 3 - call wind_conversion_factor

    def fit_pressure_corrections(self, ds: xr.Dataset):
        """Reserved for future pressure harmonization."""
        raise NotImplementedError

    def harmonize_pressure(self, ds: xr.Dataset):
        """Reserved for future pressure harmonization."""
        raise NotImplementedError

    def fit(self, ds: xr.Dataset): ...

    def transform(self, ds: xr.Dataset) -> xr.Dataset: ...

    def fit_transform(self, ds: xr.Dataset) -> xr.Dataset:
        self.fit(ds)
        return self.transform(ds)

    def save(self, path): ...

    @classmethod
    def load(cls, path): ...
