"""
This module is part of the STORM model

For more information, please see
Bloemendaal, N., Haigh, I.D., de Moel, H. et al.
Generation of a global synthetic tropical cyclone hazard dataset using STORM.
Sci Data 7, 40 (2020). https://doi.org/10.1038/s41597-020-0381-2

Functions described here are part of the data pre-processing and calculate the environmental
conditions + wind-pressure relationship.

Copyright (C) 2020 Nadia Bloemendaal. All versions released under the GNU General Public License v3.0
"""

import xarray as xr
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import curve_fit, least_squares
import math
import src.catmosphere_storm.observations.preprocessing as preprocessing
from src.catmosphere_storm.common.siena_utils import solve_ridge
import os
import sys
from pathlib import Path
import joblib
from scipy import stats
from scipy.optimize import minimize


pd.options.mode.chained_assignment = None  # default='warn'

__location__ = os.path.realpath(os.getcwd())
dir_path = __location__


def monthly_mean_pressure_STORM(data):
    """
    Create the monthly mean MSLP fields. This function outputs a txt-file of a global field of monthly mean MSLP for every month.

    Parameters
    ----------
    data : dataset with monthly mean MSLP values for 38 years of data (ERA-5)

    """
    mslp = data.msl.values
    lon = data.longitude.values
    lat = data.latitude.values

    for month in range(0, 12):
        mean_matrix = np.zeros((len(lat), len(lon)))

        for t in range(0, int(nyear)):
            # loop over 38 years
            mean_matrix = mean_matrix + mslp[month + t * 12, :, :] / 100.0

        mean_matrix = mean_matrix / nyear
        np.savetxt(
            os.path.join(__location__, "Monthly_mean_MSLP_" + str(month + 1) + ".txt"),
            mean_matrix,
        )


def monthly_mean_pressure(data):
    """
    Create the monthly mean MSLP fields. This do function outputs a txt-file of a global field of monthly mean MSLP for every month.
    This function consider number of months (e.g. january) instead of years. So it can be use as climatalogies like ENSO
    Parameters
    ----------
    data : dataset with monthly mean MSLP values for a number of years of data (ERA-5)

    @itxasoOderiz 2024

    """
    # Group by month and take the sum
    data_sum = data.groupby("valid_time.month").sum(dim="valid_time")

    for nmonth in range(0, 12):
        nmonth1 = nmonth + 1
        print("SLP fields for month:", nmonth1)

        # sum all months equal to nmonth1
        month_sum = data_sum.sel(month=nmonth1)

        data_month = data.sel(valid_time=data["valid_time.month"] == nmonth1)

        # mean considering all number of months, not years
        month_mean = month_sum / data_month.sizes["valid_time"]

        # save to a txt
        mean_matrix = month_mean.msl.values / 100  # convert to milibars
        np.savetxt(
            os.path.join(__location__, "Monthly_mean_MSLP_" + str(nmonth1) + ".txt"),
            mean_matrix,
        )


def monthly_mean_sst_STORM(data, nyear):
    """
    Create the monthly mean SST fields. This function outputs a txt-file of a global field of monthly mean SSTs for every month.

    Parameters
    ----------
    data : dataset with monthly mean SST values for n years of data (ERA-5)

    """
    sst = data.sst.values
    lon = data.longitude.values
    lat = data.latitude.values

    for month in range(0, 12):
        mean_matrix = np.zeros((len(lat), len(lon)))

        for t in range(0, int(nyear)):
            mean_matrix = mean_matrix + sst[month + t * 12, :, :]

        mean_matrix = mean_matrix / nyear
        np.savetxt(
            os.path.join(__location__, "Monthly_mean_SST_" + str(month + 1) + ".txt"),
            mean_matrix,
        )


def monthly_mean_sst(data):
    """
    Create the monthly mean SST fields. This do function outputs a txt-file of a global field of monthly mean MSLP for every month.
    This function consider number of months (e.g. january) instead of years. So it can be use as climatalogies like ENSO
    Parameters
    ----------
    data : dataset with monthly mean MSLP values for a number of years of data (ERA-5)

    @itxasoOderiz 2024

    """
    # Group by month and take the sum
    data_sum = data.groupby("valid_time.month").sum(dim="valid_time")

    for nmonth in range(0, 12):
        nmonth1 = nmonth + 1
        print("SST fields for month:", nmonth1)

        # sum all months equal to nmonth1
        month_sum = data_sum.sel(month=nmonth1)

        data_month = data.sel(valid_time=data["valid_time.month"] == nmonth1)

        # mean considering all number of months, not years
        month_mean = month_sum / data_month.sizes["valid_time"]

        # save to a txt
        mean_matrix = month_mean.sst.values
        np.savetxt(
            os.path.join(__location__, "Monthly_mean_SST_" + str(nmonth1) + ".txt"),
            mean_matrix,
        )


def monthly_mean_vws(data):
    """
    Create the monthly mean VWS fields. This do function outputs a txt-file of a global field of monthly mean VWS for every month.
    This function consider number of months (e.g. january) instead of years. So it can be use as climatalogies like ENSO
    Parameters
    ----------
    data : dataset with monthly mean Wind values for a number of years of data (ERA-5) at 850hPa and 200hPa

    @mbaldacchino 2026

    """
    # Group by month and take the sum
    data_sum = data.groupby("valid_time.month").sum(dim="valid_time")

    for nmonth in range(0, 12):
        nmonth1 = nmonth + 1
        print("VWS fields for month:", nmonth1)

        # sum all months equal to nmonth1
        month_sum = data_sum.sel(month=nmonth1)

        data_month = data.sel(valid_time=data["valid_time.month"] == nmonth1)

        # mean considering all number of months, not years
        month_mean = month_sum / data_month.sizes["valid_time"]

        # save to a txt
        mean_matrix = month_mean.vws.values
        np.savetxt(
            os.path.join(__location__, "Monthly_mean_VWS_" + str(nmonth1) + ".txt"),
            mean_matrix,
        )


def monthly_mean_rh(data):
    """
    Create the monthly mean RH fields. This do function outputs a txt-file of a global field of monthly mean RH for every month.
    This function consider number of months (e.g. january) instead of years. So it can be use as climatalogies like ENSO
    Parameters
    ----------
    data : dataset with monthly mean RH600 values for a number of years of data (ERA-5)

    @mbaldacchino 2026

    """
    # Group by month and take the sum
    data_sum = (
        data.isel(pressure_level=0).groupby("valid_time.month").sum(dim="valid_time")
    )

    for nmonth in range(0, 12):
        nmonth1 = nmonth + 1
        print("SST fields for month:", nmonth1)

        # sum all months equal to nmonth1
        month_sum = data_sum.sel(month=nmonth1)

        data_month = data.sel(valid_time=data["valid_time.month"] == nmonth1)

        # mean considering all number of months, not years
        month_mean = month_sum / data_month.sizes["valid_time"]

        # save to a txt
        mean_matrix = month_mean.r.values
        print(mean_matrix)
        np.savetxt(
            os.path.join(__location__, "Monthly_mean_RH600_" + str(nmonth1) + ".txt"),
            mean_matrix,
        )


def check_season(idx, month):
    """
    Check if TC occurred in TC season.

    Parameters
    ----------
    idx : Basin index (EP=0,NA=1,NI=2,SI=3,SP=4,WP=5)
    month : month in which TC occurred

    Returns
    -------
    check : 0 if TC did not occur in TC season, 1 if TC did occur in TC season.
    """
    check = 0
    if idx == 0 or idx == 1:
        if month >= 5 and month <= 12:
            check = 1
    elif idx == 2:
        if month >= 3 and month <= 8:
            check = 1
        elif month >= 8 and month <= 12:
            check = 1
    elif idx == 3 or idx == 4:
        if month < 5 or month > 10:
            check = 1
    elif idx == 5:
        if month >= 4 and month <= 12:
            check = 1
    return check


def wind_pressure_relationship(idx_basin, months):
    """
    This function calculates the coefficients for the wind-pressure relationship.
    The wind-pressure relationship is based on the empirical wind-pressure relationship (for overview, see Harper 2002:
        Tropical Cyclone Parameter Estimation in the Australian Region: Wind-Pressure Relationships and
        Related Issues for Engineering Planning and Design - A Discussion Paper)

    Adapted by e.g. Atkinson and Holliday (1977), Love and Murphy (1985) and Crane (1985)

    This script saves the coefficients list for the wind-pressure relationship, per month as an npy-file.
    """
    latlist = np.load(
        os.path.join(__location__, "LATLIST_INTERP.npy"), allow_pickle=True
    ).item()
    lonlist = np.load(
        os.path.join(__location__, "LONLIST_INTERP.npy"), allow_pickle=True
    ).item()
    windlist = np.load(
        os.path.join(__location__, "WINDLIST_INTERP.npy"), allow_pickle=True
    ).item()
    preslist = np.load(
        os.path.join(__location__, "PRESLIST_INTERP.npy"), allow_pickle=True
    ).item()
    monthlist = np.load(
        os.path.join(__location__, "MONTHLIST_INTERP.npy"), allow_pickle=True
    ).item()
    basinlist = np.load(
        os.path.join(__location__, "BASINLIST_INTERP.npy"), allow_pickle=True
    ).item()
    timelist = np.load(
        os.path.join(__location__, "TIMELIST_INTERP.npy"), allow_pickle=True
    ).item()

    mslp = xr.open_dataset(os.path.join(__location__, "Monthly_mean_MSLP.nc"))

    lon = mslp.longitude.values
    lat = mslp.latitude.values

    pres_basin = {i: [] for i in range(0, 6)}
    wind_basin = {i: [] for i in range(0, 6)}
    month_basin = {i: [] for i in range(0, 6)}
    lat_basin = {i: [] for i in range(0, 6)}

    for i in range(len(latlist)):
        if len(latlist[i]) > 0:
            idx = basinlist[i][0]
            month = monthlist[i][0]
            check = check_season(idx, month)
            # print(idx,month,check)
            if check == 1:
                for j in range(0, len(latlist[i])):
                    # Wind needs to be greater than 15 kt.
                    latn = np.abs(lat - latlist[i][j]).argmin()
                    lonn = np.abs(lon - lonlist[i][j]).argmin()

                    observation_time = pd.Timestamp("1858-11-17") + pd.to_timedelta(
                        timelist[i][j], unit="D"
                    )

                    valid_i = observation_time.to_period("M").to_timestamp()

                    # Temp fix
                    if valid_i.year == 1979:
                        continue
                    mslp_ij = (
                        float(
                            mslp["msl"]
                            .isel(latitude=latn, longitude=lonn)
                            .sel(valid_time=valid_i)
                            .item()
                        )
                        / 100
                    )

                    if (
                        preslist[i][j] > 0
                        and mslp_ij - preslist[i][j] > 0
                        and windlist[i][j] > 15.0 * 0.5144444
                    ):
                        pres_basin[idx].append(mslp_ij - preslist[i][j])
                        wind_basin[idx].append(windlist[i][j])
                        month_basin[idx].append(month)
                        lat_basin[idx].append(latlist[i][j])

    coeff_list = {}
    fit_results = {}
    # months=[[6,7,8,9,10,11],[6,7,8,9,10,11],[4,5,6,9,10,11],[1,2,3,4,11,12],[1,2,3,4,11,12],[5,6,7,8,9,10,11]]

    for idx in idx_basin:
        print(f"Analysing basin {idx}")

        df = pd.DataFrame(
            {
                "Wind": wind_basin[idx],
                "Pressure": pres_basin[idx],
                "Month": month_basin[idx],
                "Latitude": lat_basin[idx],
            }
        )

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(
            subset=[
                "Wind",
                "Pressure",
                "Month",
                "Latitude",
            ]
        )

        df = df[
            (df["Wind"] > 0) & (df["Pressure"] > 0) & (df["Month"].isin(months[idx]))
        ].copy()

        if len(df) < 30:
            raise ValueError(f"Insufficient observations for basin {idx}")

        # ---------------------------------------
        # Build predictors
        # ---------------------------------------

        log_dp = np.log(df["Pressure"].to_numpy())

        lat = (np.abs(df["Latitude"].to_numpy()) - 20.0) / 10.0

        X = np.column_stack(
            [
                np.ones(len(df)),
                log_dp,
                lat,
            ]
        )
        y = np.log(df["Wind"].to_numpy())
        # ---------------------------------------
        # Fit linear regression in log space
        # ---------------------------------------

        beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)

        if rank < X.shape[1]:
            raise ValueError(f"Rank-deficient regression for basin {idx}")

        (
            intercept,
            b_pressure,
            b_lat,
        ) = beta

        if b_pressure <= 0:
            raise ValueError(f"Non-positive pressure exponent for basin {idx}")

        # ---------------------------------------
        # In-sample diagnostics
        # ---------------------------------------
        y_pred = X @ beta
        residuals = y - y_pred
        sigma = np.sqrt(np.sum(residuals**2) / (len(y) - X.shape[1]))
        fit_results[idx] = {
            "beta": beta,
            "sigma": sigma,
            "n_observations": len(df),
        }

        # ---------------------------------------
        # Convert monthly effect to A_b(m)
        # ---------------------------------------

        coeff_list[idx] = {}
        for m in months[idx]:
            log_a = intercept
            a = np.exp(log_a)
            coeff_list[idx][m] = [
                a,
                b_pressure,
                b_lat,
            ]
    np.save(
        os.path.join(__location__, "COEFFICIENTS_WPR_PER_MONTH.npy"),
        coeff_list,
    )

    np.save(
        os.path.join(__location__, "WPR_FIT_RESULTS.npy"),
        fit_results,
    )


def MPI_function(T, A, B, C):
    """
    Fit the MPI function to the data. This function returns the optimal coefficients.
    Parameters
    ----------
    T : Sea-surface temperature in Celcius.
    A,B,C : coefficients

    """
    # ---- FIX: clamp exponent to prevent overflow ----
    exponent = np.clip(C * (np.asarray(T, dtype=float) - 30.0), -500, 500)
    return A + B * np.exp(exponent)


# def Calculate_P(V, Penv, a, b):
#     """
#     Convert Vmax to Pressure following the empirical wind-pressure relationship (Harper 2002, Atkinson and Holliday 1977)

#     Input:
#         Vmax: 10-min mean maximum wind speed in m/s
#         Penv: environmental pressure (hPa)
#         a,b: coefficients. See Atkinson_Holliday_wind_pressure_relationship.py

#     Returns:
#         Pc: central pressure in the eye

#     """

#     Pc = Penv - (V / a) ** (1.0 / b)
#     return Pc


def calculate_MPI_fields(idx_basin, months, months_for_coef, mpi_bounds):
    """
    Calculate the MPI fields from the pressure drop and environmental conditions.
    """
    # =============================================================================
    # Calculate the MPI and SST - NOTE: THIS PART TAKES VERY LOOONG
    # =============================================================================
    data = xr.open_dataset(os.path.join(__location__, "Monthly_mean_SST.nc"))

    lon = data.longitude.values
    lat = data.latitude.values
    data.close()
    latlist = np.load(
        os.path.join(__location__, "LATLIST_INTERP.npy"), allow_pickle=True
    ).item()
    lonlist = np.load(
        os.path.join(__location__, "LONLIST_INTERP.npy"), allow_pickle=True
    ).item()
    monthlist = np.load(
        os.path.join(__location__, "MONTHLIST_INTERP.npy"), allow_pickle=True
    ).item()
    basinlist = np.load(
        os.path.join(__location__, "BASINLIST_INTERP.npy"), allow_pickle=True
    ).item()
    preslist = np.load(
        os.path.join(__location__, "PRESLIST_INTERP.npy"), allow_pickle=True
    ).item()

    sst_list = {i: [] for i in range(0, 6)}
    month_list = {i: [] for i in range(0, 6)}
    intensity_list = {i: [] for i in range(0, 6)}
    pressure_drop_list = {i: [] for i in range(0, 6)}

    MSLP_field_all = {i: [] for i in range(1, 13)}
    SST_field_all = {i: [] for i in range(1, 13)}

    for month in range(1, 13):
        MSLP_field_all[month] = np.loadtxt(
            os.path.join(__location__, "Monthly_mean_MSLP_" + str(month) + ".txt")
        )
        SST_field_all[month] = np.loadtxt(
            os.path.join(__location__, "Monthly_mean_SST_" + str(month) + ".txt")
        )

    for i in range(len(latlist)):
        if len(preslist[i]) > 0:
            idx = basinlist[i][0]
            month = monthlist[i][0]

            SST_field = SST_field_all[month]
            MSLP_field = MSLP_field_all[month]

            for j in range(len(preslist[i])):
                lat_index = np.abs(lat - latlist[i][j]).argmin()
                lon_index = np.abs(lon - lonlist[i][j]).argmin()

                if (
                    SST_field[lat_index, lon_index] > 288.15 and preslist[i][j] > 0
                ):  # only use SST>15C for the fit.
                    sst_list[idx].append(SST_field[lat_index, lon_index] - 273.15)
                    intensity_list[idx].append(preslist[i][j])
                    pressure_drop_list[idx].append(
                        MSLP_field[lat_index, lon_index] - preslist[i][j]
                    )
                    month_list[idx].append(month)

    # =============================================================================
    # Calculate the MPI coefficients (see DeMaria & Kaplan 1994)
    # =============================================================================
    basins = ["EP", "NA", "NI", "SI", "SP", "WP"]
    coeflist = {i: [] for i in range(0, 6)}
    # Only consider those in the hurricane season
    # months          =[[6,7,8,9,10,11],[6,7,8,9,10,11],[9,10,11],[1,2,3,4,11,12],[1,2,3,4,11,12],[5,6,7,8,9,10,11]]
    # months_for_coef =[[6,7,8,9,10,10],[6,7,8,9,10,11],[10,10,11],[1,2,3,4,11,12],[1,2,3,4,11,12],[5,6,7,8,9,10,11]]

    # months=[[6,7,8,9,10,11],[6,7,8,9,10,11],[4,5,6,9,10,11],[1,2,3,4,11,12],[1,2,3,4,11,12],[5,6,7,8,9,10,11]]
    # months_for_coef=[[6,7,8,9,10,10],[6,7,8,9,10,11],[6,6,6,10,10,11],[1,2,3,4,11,12],[1,2,3,4,11,12],[5,6,7,8,9,10,11]]
    for ii in range(len(idx_basin)):
        idx = idx_basin[ii]

        coeflist[idx] = {i: [] for i in months[idx]}

        df = pd.DataFrame(
            {
                "Drop": pressure_drop_list[idx],
                "SST": sst_list[idx],
                "Month": month_list[idx],
            }
        )

        df = df[df["Drop"] > -99999.0]

        for i in range(len(months[idx])):
            m = months_for_coef[idx][i]
            mc = months[idx][i]
            print(idx, mc)
            if idx == 2 and m < 7.0:
                df1 = df[(df["Month"] == 4) | (df["Month"] == 5) | (df["Month"] == 6)]

            elif idx == 2 and m > 7.0:
                df1 = df[(df["Month"] == 9) | (df["Month"] == 10) | (df["Month"] == 11)]

            elif m > 10 and idx == 3 or idx == 4:
                df1 = df[(df["Month"] == 11) | (df["Month"] == 12)]

            elif m < 5 and idx == 3 or idx == 4:
                df1 = df[
                    (df["Month"] == 1)
                    | (df["Month"] == 2)
                    | (df["Month"] == 3)
                    | (df["Month"] == 4)
                ]

            else:
                df1 = df[(df["Month"] == m)]

            df1 = df1[(df1["SST"] < 30.0)]

            step = 1.0
            to_bin = lambda x: np.floor(x / step) * step
            df1["sstbin"] = df1.SST.map(to_bin)

            droplist = df1.groupby(["sstbin"]).agg({"Drop": "max"})["Drop"]
            sstlist = df1.groupby(["sstbin"]).agg({"SST": "mean"})["SST"]

            try:
                opt, l = curve_fit(MPI_function, sstlist, droplist, maxfev=5000)
                [a, b, c] = opt
                coeflist[idx][mc] = [a, b, c]
            except RuntimeError:
                print("Optimal parameters not found for " + str(basins[idx]))
            except TypeError:
                print("Too few items")

    np.save(
        os.path.join(__location__, "COEFFICIENTS_MPI_PRESSURE_DROP_MONTH.npy"), coeflist
    )
    # =============================================================================
    #  Calculate the new MPI in hPa
    # =============================================================================

    # original
    # months=[[6,7,8,9,10,11],[6,7,8,9,10,11],[4,5,6,9,10,11],[1,2,3,4,11,12],[1,2,3,4,11,12],[5,6,7,8,9,10,11]]

    # these are the lowest mpi values per basin and serve as the lower bound, derived from Bister & Emanuel 2002
    # mpi_bounds=[[860,880,900,900,880,860],[920,900,900,900,880,880],[840,860,880,900,880,860],[840,880,860,860,840,860],[840,840,860,860,840,840],[860,860,860,870,870,860,860]]

    # for idx in range(0,6):

    for ii in range(len(idx_basin)):
        idx = idx_basin[ii]
        for m, midx in zip(months[idx], range(len(months[idx]))):
            print(idx, m, midx)

            [A, B, C] = coeflist[idx][m]

            SST = SST_field_all[m]
            MSLP = MSLP_field_all[m]

            lat0, lat1, lon0, lon1 = preprocessing.BOUNDARIES_BASINS(idx)

            lat_0 = np.abs(lat - lat1).argmin()
            lat_1 = np.abs(lat - lat0).argmin()
            lon_0 = np.abs(lon - lon0).argmin()
            lon_1 = np.abs(lon - lon1).argmin()

            SST_field = SST[lat_0:lat_1, lon_0:lon_1]
            MSLP_field = MSLP[lat_0:lat_1, lon_0:lon_1]
            PC_MATRIX = np.zeros((SST_field.shape))
            PC_MATRIX[:] = np.nan

            PRESDROP = MPI_function(SST_field - 273.15, A, B, C)  # Vmax is given in m/s
            PC_MATRIX = MSLP_field - PRESDROP
            boundary = mpi_bounds[idx][midx]

            PC_MATRIX[PC_MATRIX < boundary] = boundary

            np.savetxt(
                os.path.join(__location__, "MPI_FIELDS_" + str(idx) + str(m) + ".txt"),
                PC_MATRIX,
            )


def PRESFUNCTION(X, a, b, c, d):
    """
    Fit the data to the pressure function.
    Parameters
    ----------
    X : array of change in pressure and difference between pressure and mpi ([dp0,p-mpi])
    a,b,c,d : Coefficients

    """
    dp, presmpi = X
    return a + b * dp + c * np.exp(-d * presmpi)


def PRESEXPECTED(dp, presmpi, a, b, c, d):
    """
    Calculate the forward change in pressure (dp1, p[i+1]-p[i])

    Parameters
    ----------
    dp : backward change in pressure (dp0, p[i]-p[i-1])
    presmpi : difference between pressure and mpi (p-mpi).
    a,b,c,d : coefficients

    Returns
    -------
    dp1_list : array of forward change in pressure (dp1, p[i+1]-p[i])

    """
    dp1_list = []
    for k in range(len(dp)):
        # ---- FIX: clamp exponent to prevent overflow ----
        exponent = -d * max(0.0, presmpi[k])
        dp1_list.append(a + b * dp[k] + c * np.exp(exponent))
    return dp1_list


def PRESEXPECTED_SIENA(
    dp0,
    presmpi,
    a,
    b,
    c,
    d,
    c_vws=0.0,
    c_rh=0.0,
    c_en=0.0,
    c_ln=0.0,
    vws=None,
    rh=None,
    i_en=None,
    i_ln=None,
):
    dp0 = np.asarray(dp0, dtype=float)
    presmpi = np.asarray(presmpi, dtype=float)
    base = a + b * dp0 + c * np.exp(-d * np.maximum(0.0, presmpi))
    if vws is not None:
        base = base + c_vws * np.nan_to_num(np.asarray(vws, dtype=float))
    if rh is not None:
        base = base + c_rh * np.nan_to_num(np.asarray(rh, dtype=float))
    if i_en is not None:
        base = base + c_en * np.asarray(i_en, dtype=float)
    if i_ln is not None:
        base = base + c_ln * np.asarray(i_ln, dtype=float)
    return base


def _fit_pressure_model_siena(dp0, presmpi, vws, rh, i_en, i_ln, dp1, lambda_phase=5.0):
    dp0 = np.asarray(dp0, dtype=float)
    presmpi = np.asarray(presmpi, dtype=float)
    vws = np.nan_to_num(np.asarray(vws, dtype=float))
    rh = np.nan_to_num(np.asarray(rh, dtype=float))
    i_en = np.asarray(i_en, dtype=float)
    i_ln = np.asarray(i_ln, dtype=float)
    dp1 = np.asarray(dp1, dtype=float)

    def residuals(theta):
        a, b, c, d, c_vws, c_rh, c_en, c_ln = theta
        pred = PRESEXPECTED_SIENA(
            dp0, presmpi, a, b, c, d, c_vws, c_rh, c_en, c_ln, vws, rh, i_en, i_ln
        )
        res = dp1 - pred
        if lambda_phase and lambda_phase > 0:
            res = np.concatenate([res, np.sqrt(lambda_phase) * np.array([c_en, c_ln])])
        return res

    # Stable initialization close to original STORM structure
    a0 = 0.0
    b0 = 0.5
    c0 = max(1.0, np.nanstd(dp1) if len(dp1) else 1.0)
    d0 = 0.05
    x0 = np.array([a0, b0, c0, d0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    lower = np.array([-50.0, -5.0, 0.0, 0.0, -20.0, -20.0, -20.0, -20.0])
    upper = np.array([50.0, 5.0, 100.0, 5.0, 20.0, 20.0, 20.0, 20.0])

    result = least_squares(
        residuals, x0=x0, bounds=(lower, upper), method="trf", max_nfev=5000
    )
    theta = result.x
    pred = PRESEXPECTED_SIENA(
        dp0,
        presmpi,
        *theta[:4],
        c_vws=theta[4],
        c_rh=theta[5],
        c_en=theta[6],
        c_ln=theta[7],
        vws=vws,
        rh=rh,
        i_en=i_en,
        i_ln=i_ln,
    )
    resid = dp1 - pred
    mu = float(np.mean(resid))
    centered = resid - mu
    neg = centered[centered < 0]
    pos = centered[centered >= 0]
    # Two-piece normal: separate sigma for intensification (neg dp) vs weakening (pos dp)
    # This captures the asymmetric tails of TC pressure change residuals, where
    # rapid intensification events produce a heavier left tail than the symmetric
    # normal assumed in Bloemendaal et al. (2020).
    # (John 1982, Commun. Stat. Theory Methods 11(8), 879-885)

    std_floor = 1e-6
    std_sym = float(np.std(resid))
    if not np.isfinite(std_sym) or std_sym < std_floor:
        std_sym = std_floor
    std_neg = float(np.sqrt(np.mean(neg**2))) if len(neg) > 1 else std_sym
    std_pos = float(np.sqrt(np.mean(pos**2))) if len(pos) > 1 else std_sym
    std_neg = max(std_neg, std_floor)
    std_pos = max(std_pos, std_floor)
    return theta, pred, resid, mu, std_neg, std_pos


# =========================================================================
# H1 FIX: Two-stage CV for pressure model lambda selection
# =========================================================================

PRESSURE_LAMBDA_GRID = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


def _select_lambda_pressure_cv(df_basin, lambda_grid=None, min_fold_size=20):
    """
    Two-stage leave-one-year-out CV for pressure model ridge penalty.

    Stage 1: Fit base model (a,b,c,d,c_vws,c_rh) WITHOUT ENSO terms
             (using very high lambda to zero them out) on full basin data.
    Stage 2: Compute residuals from Stage 1. These residuals contain the
             ENSO signal. Run linear CV on residual ~ c_en*I_EN + c_ln*I_LN
             to select optimal lambda for the ENSO terms.

    This two-stage approach is standard for partially linear models and
    avoids running 320+ nonlinear least_squares fits during CV.

    Returns
    -------
    best_lambda : float
    cv_results : list of (lambda, mean_mse)
    """
    if lambda_grid is None:
        lambda_grid = PRESSURE_LAMBDA_GRID

    dp0 = df_basin["DP0"].values
    dp1 = df_basin["DP1"].values
    presmpi = np.maximum(0.0, df_basin["Pressure"].values - df_basin["MPI"].values)
    vws = np.nan_to_num(df_basin["VWS"].values.astype(float))
    rh = np.nan_to_num(df_basin["RH600"].values.astype(float))
    i_en = df_basin["I_EN"].values.astype(float)
    i_ln = df_basin["I_LN"].values.astype(float)
    years = df_basin["Year"].values.astype(float)

    if len(dp0) < 100:
        return 5.0, []

    # Stage 1: Fit base model with ENSO terms effectively zeroed
    # (lambda_phase=1e6 forces c_en ≈ 0, c_ln ≈ 0)
    try:
        theta_base, _, _, _, _, _ = _fit_pressure_model_siena(
            dp0, presmpi, vws, rh, i_en, i_ln, dp1, lambda_phase=1e6
        )
    except Exception:
        return 5.0, []

    # Base prediction (ENSO terms are ~0)
    base_pred = PRESEXPECTED_SIENA(
        dp0,
        presmpi,
        *theta_base[:4],
        c_vws=theta_base[4],
        c_rh=theta_base[5],
        c_en=0.0,
        c_ln=0.0,
        vws=vws,
        rh=rh,
        i_en=i_en,
        i_ln=i_ln,
    )
    residuals_base = dp1 - base_pred

    # Stage 2: Linear CV on residual ~ c_en*I_EN + c_ln*I_LN
    X_enso = np.column_stack([i_en, i_ln])
    # After intercept prepend: col 0=intercept, 1=I_EN, 2=I_LN
    from src.catmosphere_storm.common.siena_utils import select_lambda_cv

    best_lambda, best_mse, cv_results = select_lambda_cv(
        X_enso,
        residuals_base,
        years,
        penalty_cols=[1, 2],
        lambda_grid=lambda_grid,
        add_intercept=True,
        min_fold_size=min_fold_size,
    )
    return best_lambda, cv_results





#####################################################
# NEW BASIN PRESSURE MODEL: M0 mean + Student-t AR(1) innovations.
# Exactly one conditional-mean model and one residual law per basin.
# Calibration and simulation both use hPa / 3 hours; do not use on
# observations sampled at another cadence without a new fit and sampler.


PRESSURE_MODEL_DIR = Path(__location__) / "pressure_models"
PRESSURE_OBSERVATIONS_PATH = Path(__location__) / "TC_PRESSURE_OBSERVATIONS.npz"
BASIN_NAMES = ["EP", "NA", "NI", "SI", "SP", "WP"]


def _pressure_residual_pairs(frame, residuals):
    """Return adjacent residuals within a genuine pressure episode.

    Train/test grouping must be done on the *parent* storm_id; episode_id
    only prevents AR carry-over between separate oceanic TS intervals.
    """
    group_key = "episode_id" if "episode_id" in frame.columns else "storm_id"
    ordered = frame[[group_key, "time_days"]].copy()
    ordered["error"] = np.asarray(residuals, dtype=float)
    ordered.sort_values([group_key, "time_days"], kind="mergesort", inplace=True)
    prev = ordered.groupby(group_key)[["error", "time_days"]].shift(1)
    matches = np.isfinite(ordered["error"]) & np.isfinite(prev["error"])
    matches &= np.isclose(
        ordered["time_days"].to_numpy() - prev["time_days"].to_numpy(),
        0.125,
        rtol=0.0,
        atol=0.002,
    )
    return (
        prev.loc[matches, "error"].to_numpy(dtype=float),
        ordered.loc[matches, "error"].to_numpy(dtype=float),
    )


class PressureModel:
    """Basin-specific M0 mean and stationary Student-t AR(1) residuals.

    Predictors, in order: previous 3h pressure change, saturating PI kernel,
    VWS, RH600. No hard lower bound at the monthly PI estimate.
    """

    schema_version = 1
    cadence_hours = 3.0

    def __init__(self, d_grid=None, ridge=0.5):
        self.d_grid = (
            tuple(d_grid)
            if d_grid is not None
            else (0.01, 0.02, 0.035, 0.05, 0.075, 0.11, 0.2)
        )
        self.ridge = float(ridge)

    @staticmethod
    def _raw(frame, d):
        gap = np.maximum(
            0.0,
            np.asarray(frame["Pressure"], dtype=float)
            - np.asarray(frame["PI"], dtype=float),
        )
        return np.column_stack(
            [
                np.asarray(frame["DP0"], dtype=float),
                np.exp(-d * gap),
                np.asarray(frame["VWS"], dtype=float),
                np.asarray(frame["RH600"], dtype=float),
            ]
        )

    @staticmethod
    def _solve(X, y, ridge):
        mu = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale < 1e-10] = 1.0
        xs = (X - mu) / scale
        intercept = float(np.mean(y))
        penalties = np.sqrt(ridge) * np.eye(X.shape[1])
        a = np.vstack((xs, penalties))
        target = np.r_[y - intercept, np.zeros(X.shape[1])]
        beta = np.linalg.lstsq(a, target, rcond=None)[0]
        # Positive kernel coefficient: a storm close to monthly PI is
        # discouraged from further deepening, not hard-clamped at PI.
        if beta[1] < 0:
            keep = np.array([0, 2, 3])
            reduced = np.linalg.lstsq(a[:, keep], target, rcond=None)[0]
            beta = np.zeros(4)
            beta[keep] = reduced
        pred = intercept + xs @ beta
        return float(np.mean((y - pred) ** 2)), mu, scale, beta, intercept

    def fit_deterministic(self, frame):
        y = np.asarray(frame["DP1"], dtype=float)
        if len(y) < 40 or not np.isfinite(y).all():
            raise ValueError("Need at least 40 finite pressure observations to fit M0")
        best = None
        for d in self.d_grid:
            x = self._raw(frame, d)
            if not np.isfinite(x).all():
                raise ValueError("M0 predictor matrix includes nonfinite values")
            mse, mu, scale, beta, intercept = self._solve(x, y, self.ridge)
            if best is None or mse < best[0]:
                best = (mse, d, mu, scale, beta, intercept)
        (
            self.train_mse_,
            self.d_,
            self.mu_,
            self.scale_,
            self.beta_,
            self.intercept_,
        ) = best
        return self

    def predict_deterministic(self, frame):
        x = self._raw(frame, self.d_)
        return self.intercept_ + ((x - self.mu_) / self.scale_) @ self.beta_

    def predict_step(self, previous_dp, pressure, pi, vws, rh600):
        """Scalar prediction without creating a DataFrame at every 3h step."""
        x = np.array(
            [
                previous_dp,
                np.exp(-self.d_ * max(0.0, pressure - pi)),
                vws,
                rh600,
            ],
            dtype=float,
        )
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite input to M0 pressure model")
        return float(self.intercept_ + ((x - self.mu_) / self.scale_) @ self.beta_)

    def fit_residuals(self, frame):
        e = np.asarray(frame["DP1"], dtype=float) - self.predict_deterministic(frame)
        previous, current = _pressure_residual_pairs(frame, e)
        if len(previous) < 100:
            raise ValueError(
                f"Insufficient consecutive 3h residual pairs: {len(previous)}"
            )
        denom = float(previous @ previous)
        if denom < 1e-12:
            raise ValueError(
                "Cannot estimate AR coefficient from zero-variance residuals"
            )
        self.rho = float(np.clip((previous @ current) / denom, -0.95, 0.95))
        innovations = current - self.rho * previous
        sd = max(float(np.std(innovations)), 0.01)

        def nll(u):
            nu = 2.05 + np.exp(u[0])
            scale = np.exp(u[1])
            return -float(
                np.mean(stats.t.logpdf(innovations, df=nu, loc=0.0, scale=scale))
            )

        result = minimize(
            nll,
            [np.log(6.0), np.log(sd)],
            method="L-BFGS-B",
            bounds=[(-4, np.log(120)), (np.log(sd / 30), np.log(sd * 30))],
        )
        if not result.success:
            raise RuntimeError(f"Student-t fit failed: {result.message}")
        self.residuals_df = float(2.05 + np.exp(result.x[0]))
        self.residuals_scale = float(np.exp(result.x[1]))
        self.n_residual_pairs_ = int(len(previous))
        return self

    def sample_residual(self, rng, previous=None):
        """Draw residual; each cyclone owns its own previous residual state.

        previous=None initializes approximately from the stationary AR(1)
        distribution. Pass the same Generator instance through the storm.
        """
        if not hasattr(self, "rho"):
            raise RuntimeError("Call fit_residuals before sampling")
        if previous is None:
            shocks = self.residuals_scale * rng.standard_t(self.residuals_df, size=100)
            return float(np.dot(shocks, self.rho ** np.arange(99, -1, -1)))
        return float(
            self.rho * previous
            + self.residuals_scale * rng.standard_t(self.residuals_df)
        )

    def save(self, path):
        if not hasattr(self, "rho"):
            raise RuntimeError(
                "Fit both deterministic and residual models before saving"
            )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        model = joblib.load(path)  # load only your own trusted model files
        if not isinstance(model, cls) or model.schema_version != cls.schema_version:
            raise ValueError("Incompatible pressure model schema")
        if model.cadence_hours != 3.0:
            raise ValueError("M0 simulator requires a 3-hour pressure model")
        if not hasattr(model, "rho"):
            raise ValueError("Pressure model missing fitted AR(1) parameters")
        return model


def pressure_coefficient(idx_basin, *, data_file=None, model_dir=None):
    """Fit one M0 + AR(1) Student-t model per selected basin.

    Uses only oceanic TS episode rows from TC_PRESSURE_OBSERVATIONS.npz.
    This dataset currently contains 3-hour *interpolated* pressure values;
    it is NOT equivalent to native 6-hour WMO pressure observations.
    """
    data_file = Path(data_file) if data_file else PRESSURE_OBSERVATIONS_PATH
    model_dir = Path(model_dir) if model_dir else PRESSURE_MODEL_DIR
    if not data_file.exists():
        raise FileNotFoundError(
            f"Build oceanic pressure observations first: {data_file}"
        )
    with np.load(data_file, allow_pickle=False) as npz:
        frame = pd.DataFrame({key: npz[key] for key in npz.files})
    required = (
        "DP0",
        "DP1",
        "Pressure",
        "PI",
        "VWS",
        "RH600",
        "MSLP",
        "basin_idx",
        "storm_id",
        "time_days",
        "dt_before_h",
        "dt_after_h",
    )
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing pressure observations columns: {missing}")
    numeric = (
        "DP0",
        "DP1",
        "Pressure",
        "PI",
        "VWS",
        "RH600",
        "MSLP",
        "time_days",
        "dt_before_h",
        "dt_after_h",
    )
    valid = np.isfinite(frame[list(numeric)].to_numpy(float)).all(axis=1)
    valid &= (frame["Pressure"] > 0) & (frame["PI"] > 0) & (frame["MSLP"] > 0)
    valid &= np.isclose(frame["dt_before_h"], 3.0, atol=0.06, rtol=0)
    valid &= np.isclose(frame["dt_after_h"], 3.0, atol=0.06, rtol=0)
    if "on_land" in frame.columns:
        valid &= ~frame["on_land"].astype(bool)
    if "episode_id" in frame.columns:
        valid &= frame["episode_id"] >= 0
    frame = frame.loc[valid].copy()
    report = {}
    for basin_idx in idx_basin:
        basin_idx = int(basin_idx)
        subset = frame.loc[frame.basin_idx == basin_idx].copy()
        if len(subset) < 150:
            raise ValueError(
                f"Insufficient {BASIN_NAMES[basin_idx]} training rows: {len(subset)}"
            )
        model = PressureModel().fit_deterministic(subset).fit_residuals(subset)
        out = model_dir / f"{BASIN_NAMES[basin_idx]}_pressure_model.joblib"
        model.save(out)
        report[BASIN_NAMES[basin_idx]] = dict(
            rows=len(subset),
            d=float(model.d_),
            rho=float(model.rho),
            t_df=float(model.residuals_df),
            t_scale=float(model.residuals_scale),
            pairs=model.n_residual_pairs_,
            train_mse=float(model.train_mse_),
            file=str(out),
        )
        print(f"M0 {BASIN_NAMES[basin_idx]}: {report[BASIN_NAMES[basin_idx]]}")
    return report
