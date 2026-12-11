"""IBTrACS v04r01 harmonization for STORM-L.

Input: decoded xarray Dataset with storm/date_time dimensions. Output retains
those dimensions, positions, times, identifiers and one singleton quadrant.
Winds in knots, pressure in hPa, radii and signed coastline distances in km.
No missing wind/pressure is synthesized from another physical variable.
Fit on training storms only when the output is used for model validation.
See accompanying README for assumptions and usage.
"""

from __future__ import annotations

import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.linear_model import LinearRegression


KT_TO_MS = 1852.0 / 3600.0


AGENCY_PRIORITY = {
    "NA": ("usa",),
    "EP": ("usa",),
    "WP": ("tokyo", "usa", "cma"),
    "NI": ("newdelhi", "usa"),
    "SI": ("reunion", "bom", "usa"),
    "SP": ("bom", "nadi", "wellington", "usa"),
}
# CLIMADA implementation of historical Dvorak remapping, not physical gust factors.
IBTRACS_AGENCY_1MIN_WIND_FACTOR = {
    "usa": (1.0, 0.0),
    "tokyo": (0.60, 23.3),
    "newdelhi": (1.0, 0.0),
    "reunion": (0.88, 0.0),
    "bom": (0.88, 0.0),
    "nadi": (0.88, 0.0),
    "wellington": (0.88, 0.0),
    "cma": (0.871, 0.0),
    "hko": (0.9, 0.0),
}
NOMINAL_PERIOD = {
    "usa": 1,
    "tokyo": 10,
    "cma": 2,
    "hko": 10,
    "kma": 10,
    "newdelhi": 3,
    "reunion": 10,
    "bom": 10,
    "nadi": 10,
    "wellington": 10,
}
# WMO Table 1.1 hourly reference: sea, inland, for each averaging period.
GUST = {1: (1.11, 1.28), 2: (1.07, 1.19), 3: (1.06, 1.15), 10: (1.03, 1.08)}
IFLAG_ORDER = (
    "usa",
    "tokyo",
    "cma",
    "hko",
    "kma",
    "newdelhi",
    "reunion",
    "bom",
    "nadi",
    "wellington",
    "td9636",
    "td9635",
    "ds824",
    "neumann",
    "mlc",
)
RMW_AGENCIES = ("usa", "reunion", "bom")
CORE = (
    "sid",
    "season",
    "number",
    "basin",
    "subbasin",
    "name",
    "nature",
    "iflag",
    "iso_time",
    "time",
    "lat",
    "lon",
    "numobs",
    "track_type",
    "main_track_sid",
    "usa_agency",
    "wmo_agency",
    "dist2land",
    "landfall",
    "storm_speed",
    "storm_dir",
    "usa_record",
    "bom_pres_method",
)
NATURE_FIELDS = {
    "usa": "usa_status",
    "tokyo": "tokyo_grade",
    "cma": "cma_cat",
    "hko": "hko_cat",
    "kma": "kma_cat",
    "newdelhi": "newdelhi_grade",
    "reunion": "reunion_type",
    "bom": "bom_type",
}
NATURE_MAP = {
    "usa": {
        **dict.fromkeys(("TD", "TS", "TY", "ST", "TC", "HU", "HR"), "TS"),
        **dict.fromkeys(("SD", "SS"), "SS"),
        "EX": "ET",
        **dict.fromkeys(("DB", "LO", "WV", "DS", "MD"), "DS"),
    },
    "tokyo": {**dict.fromkeys(("2", "3", "4", "5", "9"), "TS"), "6": "ET"},
    "cma": {**dict.fromkeys(("1", "2", "3", "4", "5", "6"), "TS"), "9": "ET"},
    "hko": {
        **dict.fromkeys(("TD", "TS", "STS", "T", "ST", "SUPERT"), "TS"),
        "LW": "DS",
    },
    "kma": {**dict.fromkeys(("TD", "TS", "STS", "TY"), "TS"), "L": "ET"},
    "newdelhi": {
        **dict.fromkeys(("D", "DD", "CS", "SCS", "VSCS", "ESCS", "SUCS"), "TS"),
        "LO": "DS",
        "L": "DS",
        "LOW": "DS",
    },
    "reunion": {
        "1": "DS",
        "2": "TS",
        "3": "TS",
        "4": "TS",
        "5": "ET",
        "6": "DS",
        "7": "SS",
    },
    "bom": {
        "10": "DS",
        "20": "TS",
        "21": "TS",
        "30": "TS",
        "40": "TS",
        "50": "ET",
        "51": "ET",
        "52": "ET",
        "60": "DS",
        "70": "SS",
        "71": "SS",
        "72": "SS",
    },
}
NATURE_VALID = ("TS", "ET", "SS", "DS")
KT_TO_MS = 1852 / 3600
NM_TO_KM = 1.852


def _text(values):
    """Normalize fixed-width bytes, strings, and numeric grade codes."""

    def one(v):
        if pd.isna(v):
            return ""
        if isinstance(v, (bytes, np.bytes_)):
            v = v.decode("ascii", errors="replace")
        if isinstance(v, (float, np.floating)) and np.isfinite(v) and v.is_integer():
            v = int(v)
        return str(v).replace("\x00", "").strip().upper()

    return np.array([one(v) for v in values], dtype=object)


def _num(values, low, high):
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(x) & (x >= low) & (x <= high), x, np.nan)


def _ring_fraction(signed_distance, rmw):
    d, r = np.broadcast_arrays(
        np.asarray(signed_distance, float), np.asarray(rmw, float)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        l = np.arccos(np.clip(d / r, -1, 1)) / np.pi
    return np.where(np.isfinite(d) & np.isfinite(r) & (r > 0), l, np.nan)


def wind_conversion_factor(dist2land, rmw=40.0):
    """Signed coastline distance only; NOT raw IBTrACS dist2land.

    Linear blend of WMO rounded endpoint factors. Proposed exposure proxy,
    not a WMO-validated eyewall conversion or a physical decay law.
    """
    return 0.93 - 0.09 * _ring_fraction(dist2land, rmw)


def convert_wind_speed_to_1min(wind, agency):
    """Historical affine Dvorak remapping (knots); no regime safeguards here."""
    a, b = IBTRACS_AGENCY_1MIN_WIND_FACTOR[agency]
    return (np.asarray(wind, dtype=float) - b) / a


def fit_rmw_model(df):
    """Fit log(RMW km) = intercept + slope * USA 1-min wind (m/s)."""
    data = df[["wind_ms", "rmw_km"]].replace([np.inf, -np.inf], np.nan).dropna()
    data = data[(data.wind_ms > 0) & (data.rmw_km > 0)]
    if len(data) < 3 or data.wind_ms.nunique() < 2:
        raise ValueError("Insufficient RMW calibration data")
    x = data[["wind_ms"]].to_numpy()
    y = np.log(data.rmw_km.to_numpy())
    m = LinearRegression().fit(x, y)
    e = y - m.predict(x)
    return dict(
        slope=float(m.coef_[0]),
        intercept=float(m.intercept_),
        sigma=float(np.sqrt(np.sum(e**2) / (len(e) - 2))),
        smearing=float(np.exp(e).mean()),
        r2_log=float(m.score(x, y)),
        xmin=float(x.min()),
        xmax=float(x.max()),
        n=int(len(x)),
        median=float(data.rmw_km.median()),
    )


def predict_rmw(df, model_params, conditional_mean=False):
    p = model_params
    x = df["wind_ms"].clip(p["xmin"], p["xmax"])
    r = np.exp(p["intercept"] + p["slope"] * x)
    return r * p["smearing"] if conditional_mean else r


class IBTrACSHarmonizer:
    """Fit/transform harmonizer; all fitted parameters are JSON serializable.

    wind_reconstruction='adaptive': use short interpolation or anchored
      temporal secondary-agency corrections; 'static' retains V1 selection.
    Temporal parameters are fitted on exact elapsed-time lags (6h default).
    Adaptive mode preserves all available reference winds even when
      prefer_original=True; anchor_original_only independently controls
      whether only O-flagged reference/secondary anchors are allowed.
    The two_sided_method can be 'ar1' (default) or 'innovation'.
    Interpolation and future anchors are retrospective, not for forecasting.

    nature_policy='conservative': retain unambiguous archive nature; resolve
      MX/NR from first explicit prioritized agency. 'priority': always select
      first explicit prioritized agency. Both expose disagreements.
    exposure='auto': signed distance if present, otherwise marine with warning.
      'signed': require signed distance variable; 'marine': constant 0.93.
    wind_method='kk': historical remapping for explicitly tropical fixes;
      nominal marine conversion otherwise. 'nominal': nominal conversion only.
    pressure_method='priority': no empirical corrections; 'offset': fit median
      reference-source pressure offsets on paired tropical observations.
    """

    VERSION = 2

    def __init__(
        self,
        wind_priority=None,
        nature_priority=None,
        pressure_priority=None,
        nature_policy="conservative",
        wind_method="kk",
        wind_correction=True,
        pressure_method="priority",
        exposure="auto",
        signed_distance_var="signed_dist2land",
        min_pairs=100,
        min_storms=10,
        original_only=True,
        default_rmw_km=60.0,
        prefer_original=False,
        keep_agency_vars=False,
        quadrant=0,
        wind_reconstruction="adaptive",
        temporal_dt_hours=6.0,
        short_gap_hours=12.0,
        max_anchor_hours=72.0,
        max_bridge_hours=96.0,
        max_step_hours=6.0,
        two_sided_method="ar1",
        anchor_original_only=False,
    ):
        self.wind_priority = self._priority(wind_priority)
        self.nature_priority = self._priority(nature_priority)
        self.pressure_priority = self._priority(pressure_priority)
        self.nature_policy = nature_policy
        self.wind_method = wind_method
        self.wind_correction = bool(wind_correction)
        self.pressure_method = pressure_method
        self.exposure = exposure
        self.signed_distance_var = signed_distance_var
        self.min_pairs = int(min_pairs)
        self.min_storms = int(min_storms)
        self.original_only = bool(original_only)
        self.default_rmw_km = float(default_rmw_km)
        self.prefer_original = bool(prefer_original)
        self.keep_agency_vars = bool(keep_agency_vars)
        self.quadrant = int(quadrant)
        if nature_policy not in ("conservative", "priority") or wind_method not in (
            "kk",
            "nominal",
        ):
            raise ValueError("Invalid nature_policy or wind_method")
        if pressure_method not in ("priority", "offset") or exposure not in (
            "auto",
            "marine",
            "signed",
        ):
            raise ValueError("Invalid pressure_method or exposure")
        if (
            self.min_pairs < 3
            or self.min_storms < 1
            or not np.isfinite(self.default_rmw_km)
            or self.default_rmw_km <= 0
        ):
            raise ValueError("Invalid minimum sample sizes or default RMW")
        self.wind_reconstruction = wind_reconstruction
        self.temporal_dt_hours = float(temporal_dt_hours)
        self.short_gap_hours = float(short_gap_hours)
        self.max_anchor_hours = float(max_anchor_hours)
        self.max_bridge_hours = float(max_bridge_hours)
        self.max_step_hours = float(max_step_hours)
        self.two_sided_method = two_sided_method
        self.anchor_original_only = bool(anchor_original_only)
        if wind_reconstruction not in (
            "adaptive",
            "static",
        ) or two_sided_method not in ("ar1", "innovation"):
            raise ValueError("Invalid reconstruction mode")
        limits = [
            self.temporal_dt_hours,
            self.max_anchor_hours,
            self.max_bridge_hours,
            self.max_step_hours,
        ]
        if (
            not all(np.isfinite(v) and v > 0 for v in limits)
            or not np.isfinite(self.short_gap_hours)
            or self.short_gap_hours < 0
        ):
            raise ValueError("Invalid temporal limits")
        self.temporal_models = {}
        self.wind_corrections = {}
        self.pressure_corrections = {}
        self.rmw_models = {}
        self.fit_audit = []
        self.fitted = False

    @staticmethod
    def _priority(overrides):
        result = {k: tuple(v) for k, v in AGENCY_PRIORITY.items()}
        for b, v in (overrides or {}).items():
            if isinstance(v, str) or not v or len(set(v)) != len(v):
                raise ValueError(f"Priority for {b} must be a nonempty unique sequence")
            if any(a not in NOMINAL_PERIOD for a in v):
                raise ValueError(f"Unsupported agency in {b}: {v}")
            result[str(b).upper()] = tuple(v)
        return result

    @property
    def agencies(self):
        return sorted(
            set(
                a
                for p in (
                    self.wind_priority,
                    self.nature_priority,
                    self.pressure_priority,
                )
                for seq in p.values()
                for a in seq
            )
            | set(RMW_AGENCIES)
        )

    def _input_fields(self):
        return (
            set(CORE)
            | {self.signed_distance_var, "usa_sshs", "nadi_cat", "bom_pres_method"}
            | {
                f"{a}_{s}"
                for a in self.agencies
                for s in ("wind", "pres", "lat", "lon", "rmw")
            }
            | set(NATURE_FIELDS.values())
        )

    def prepare(self, ds):
        """Only real storm fixes, indexed by integer positions (not coordinate labels)."""
        dims = ("storm", "date_time")
        if any(d not in ds.dims for d in dims):
            raise ValueError("Expected storm/date_time dimensions")
        for v in ("sid", "basin", "lat", "lon"):
            if v not in ds:
                raise ValueError(f"Missing required variable: {v}")
        template = xr.DataArray(
            np.empty((ds.sizes["storm"], ds.sizes["date_time"]), dtype=np.int8),
            dims=dims,
        )

        def grid(v):
            a = ds[v]
            if "quadrant" in a.dims:
                a = a.isel(quadrant=self.quadrant, drop=True)
            if not set(a.dims) <= set(dims):
                raise ValueError(f"Unexpected dimensions for {v}: {a.dims}")
            return a.broadcast_like(template).transpose(*dims).values

        lat, lon = grid("lat"), grid("lon")
        valid = (
            np.isfinite(lat)
            & np.isfinite(lon)
            & (np.abs(lat) <= 90)
            & (np.abs(lon) <= 360)
        )
        if "numobs" in ds:
            count = np.asarray(ds.numobs.values)
            if ds.numobs.dims == ("storm",):
                valid &= np.arange(ds.sizes["date_time"])[None, :] < count[:, None]
        if "time" in ds and np.issubdtype(ds.time.dtype, np.datetime64):
            valid &= ~np.isnat(grid("time"))
        elif "iso_time" in ds:
            iso = grid("iso_time")
            valid &= (_text(iso.ravel()) != "").reshape(valid.shape)
        ii, jj = np.nonzero(valid)
        data = {
            v: grid(v)[ii, jj] for v in sorted(self._input_fields() & set(ds.variables))
        }
        frame = pd.DataFrame(
            data, index=pd.MultiIndex.from_arrays([ii, jj], names=dims)
        )
        for v in ("basin", "sid", "nature", "iflag", "track_type"):
            if v in frame:
                frame[v] = _text(frame[v].to_numpy())
        for a in self.agencies:
            for s, lo, hi in [
                ("wind", 1, 250),
                ("pres", 700, 1050),
                ("rmw", 0.01, 500),
            ]:
                v = f"{a}_{s}"
                if v in frame:
                    frame[v] = _num(frame[v], lo, hi)
                else:
                    frame[v] = np.nan
        return frame

    @staticmethod
    def _flags(df, a):
        if "iflag" not in df or a not in IFLAG_ORDER:
            return np.full(len(df), "?", dtype=object)
        i = IFLAG_ORDER.index(a)
        return np.array([s[i] if len(s) > i else "?" for s in df.iflag], dtype=object)

    def harmonize_nature(self, df):
        """Do not infer ET from intensity, post-tropical or inland codes."""
        raw = df.get("nature", pd.Series("", index=df.index)).to_numpy(dtype=object)
        chosen = np.where(
            np.isin(raw, NATURE_VALID), raw, np.where(raw == "MX", "MX", "NR")
        ).astype(object)
        src = np.where(np.isin(raw, NATURE_VALID), "ibtracs", "").astype(object)
        if self.nature_policy == "priority":
            chosen[:] = "NR"
            src[:] = ""
        candidates = {}
        for a in self.agencies:
            field = NATURE_FIELDS.get(a)
            if field in df:
                code = _text(df[field].to_numpy())
                candidates[a] = np.array(
                    [NATURE_MAP[a].get(c, "") for c in code], dtype=object
                )
        conflict = raw == "MX"
        first = np.full(len(df), "", dtype=object)
        first_src = first.copy()
        for b, agencies in self.nature_priority.items():
            bm = df.basin.to_numpy() == b
            for a in agencies:
                if a not in candidates:
                    continue
                c = candidates[a]
                present = bm & (c != "")
                conflict |= present & (
                    ((first != "") & (first != c))
                    | (np.isin(raw, NATURE_VALID) & (raw != c))
                )
                take = present & (first == "")
                first[take] = c[take]
                first_src[take] = a
        take = (src == "") & (first != "")
        chosen[take] = first[take]
        src[take] = first_src[take]
        take = (src == "") & np.isin(raw, NATURE_VALID)
        chosen[take] = raw[take]
        src[take] = "ibtracs"
        chosen[(src == "") & (raw == "MX")] = "MX"
        df["global_nature"] = chosen
        df["global_nature_source"] = src
        df["global_nature_conflict"] = conflict.astype(np.int8)
        # Distinguish an archive ET label from independently explicit agency ET.
        df["global_nature_explicit_et"] = (
            (chosen == "ET")
            & (
                np.logical_or.reduce([c == "ET" for c in candidates.values()])
                if candidates
                else np.zeros(len(df), dtype=bool)
            )
        ).astype(np.int8)
        # Agency-specific classification kept only as provenance (not comparable numeric scales).
        raw_code = np.full(len(df), "", dtype=object)
        raw_src = raw_code.copy()
        for b, agencies in self.nature_priority.items():
            for a in agencies:
                f = NATURE_FIELDS.get(a, "nadi_cat" if a == "nadi" else "")
                if f not in df:
                    continue
                code = _text(df[f].to_numpy())
                good = (code != "") & (
                    ~np.isin(code, ["-15", "-9999", "XX", "MM", "NR"])
                )
                take = (df.basin.to_numpy() == b) & (raw_src == "") & good
                raw_code[take] = code[take]
                raw_src[take] = a
        df["global_agency_category"] = raw_code
        df["global_agency_category_source"] = raw_src
        return df

    def convert_winds(self, df):
        """Never overwrite raw winds. Nominal fallback for non-tropical/weak JMA."""
        for a in self.agencies:
            raw = df[f"{a}_wind"].to_numpy(float)
            period = NOMINAL_PERIOD[a]
            g = GUST[period][0]
            # Nominal peak-to-peak marine conversion; rounded 1->10 endpoint
            # used only at final step (small rounding difference for nominal 10-min).
            nominal = raw * (1.11 / g)
            if period == 10:
                nominal = raw / 0.93
            converted = nominal.copy()
            method = np.full(len(df), "nominal", dtype=object)
            if self.wind_method == "kk" and a in IBTRACS_AGENCY_1MIN_WIND_FACTOR:
                kk = convert_wind_speed_to_1min(raw, a)
                take = (df.global_nature.to_numpy() == "TS") & (kk > 0) & (kk <= 300)
                # Conservative lower bound for JMA affine remapping (TS+).
                if a == "tokyo":
                    take &= raw >= 35
                converted[take] = kk[take]
                method[take] = "kk"
            if a == "usa":
                method[:] = "native_1min"
            method[~np.isfinite(raw)] = ""
            df[f"{a}_wind_1min"] = converted
            df[f"{a}_wind_method"] = method
        return df

    def _calibration_mask(self, df, a, b=None):
        m = (df.global_nature.to_numpy() == "TS") & (
            df.global_nature_conflict.to_numpy() == 0
        )
        if "track_type" in df:
            m &= df.track_type.isin(["MAIN", ""]).to_numpy()
        if self.original_only:
            # O only: conservative; P/I/V may contain derived variables. No
            # flag field at all is permitted, but reported in fit metadata.
            if "iflag" in df:
                m &= self._flags(df, a) == "O"
                if b is not None:
                    m &= self._flags(df, b) == "O"
        return m

    def _fit_pairs(self, df, priority, metric):
        models = {}
        for b, agencies in priority.items():
            models[b] = {}
            ref = agencies[0]
            for a in agencies[1:]:
                suffix = "wind_1min" if metric == "wind" else "pres"
                x = df[f"{a}_{suffix}"].to_numpy(float)
                y = df[f"{ref}_{suffix}"].to_numpy(float)
                m = (
                    (df.basin.to_numpy() == b)
                    & self._calibration_mask(df, a, ref)
                    & np.isfinite(x)
                    & np.isfinite(y)
                )
                xx, yy = x[m], y[m]
                ns = int(df.loc[m, "sid"].nunique())
                record = dict(
                    metric=metric,
                    basin=b,
                    agency=a,
                    reference=ref,
                    n=int(m.sum()),
                    n_storms=ns,
                    status="insufficient",
                )
                if (
                    m.sum() >= self.min_pairs
                    and ns >= self.min_storms
                    and np.ptp(xx) > 0
                ):
                    if metric == "wind":
                        reg = LinearRegression().fit(xx[:, None], yy)
                        slope = float(reg.coef_[0])
                        intercept = float(reg.intercept_)
                    else:
                        slope = 1.0
                        intercept = float(np.median(yy - xx))
                    if slope > 0:
                        pred = slope * xx + intercept
                        p = dict(
                            slope=slope,
                            intercept=intercept,
                            xmin=float(xx.min()),
                            xmax=float(xx.max()),
                            n=int(len(xx)),
                            n_storms=ns,
                            rmse_raw=float(np.sqrt(np.mean((xx - yy) ** 2))),
                            rmse_fit=float(np.sqrt(np.mean((pred - yy) ** 2))),
                            bias_raw=float(np.mean(xx - yy)),
                            bias_fit=float(np.mean(pred - yy)),
                        )
                        if p["rmse_fit"] <= p["rmse_raw"]:
                            models[b][a] = p
                            record.update(p, status="fitted")
                        else:
                            record["status"] = "no_in_sample_rmse_gain"
                    else:
                        record["status"] = "nonpositive_slope"
                self.fit_audit.append(record)
        return models

    def fit_wind_corrections(self, df):
        return self._fit_pairs(df, self.wind_priority, "wind")

    def fit_pressure_corrections(self, df):
        return self._fit_pairs(df, self.pressure_priority, "pressure")

    def _merge(self, df, priority, metric, models):
        n = len(df)
        result = np.full(n, np.nan)
        raw = result.copy()
        before = result.copy()
        src = np.full(n, "", dtype=object)
        flag = src.copy()
        method = src.copy()
        reference = src.copy()
        corrected = np.zeros(n, dtype=np.int8)
        suffix = "wind_1min" if metric == "wind" else "pres"
        rawsuffix = "wind" if metric == "wind" else "pres"
        tropical = df.global_nature.to_numpy() == "TS"
        for b, agencies in priority.items():
            bm = df.basin.to_numpy() == b
            ref = agencies[0]
            for original_pass in (
                [True, False]
                if self.prefer_original
                and not (metric == "wind" and self.wind_reconstruction == "adaptive")
                else [False]
            ):
                for a in agencies:
                    x = df[f"{a}_{suffix}"].to_numpy(float)
                    f = self._flags(df, a)
                    take = bm & np.isnan(result) & np.isfinite(x)
                    if original_pass:
                        take &= f == "O"
                    val = x.copy()
                    used = np.zeros(n, dtype=bool)
                    p = models.get(b, {}).get(a)
                    if p:
                        # Boundary-frozen correction increment: no unbounded extrapolation
                        # of fitted slope outside overlap. Do not apply to non-tropical fixes.
                        clip = np.clip(x, p["xmin"], p["xmax"])
                        candidate = x + (p["slope"] - 1) * clip + p["intercept"]
                        valid = tropical & np.isfinite(candidate) & (candidate > 0)
                        if metric == "pressure":
                            valid &= (candidate >= 700) & (candidate <= 1050)
                        else:
                            valid &= candidate <= 300
                        used = valid
                        val[used] = candidate[used]
                    result[take] = val[take]
                    before[take] = x[take]
                    raw[take] = df[f"{a}_{rawsuffix}"].to_numpy(float)[take]
                    src[take] = a
                    flag[take] = f[take]
                    corrected[take] = used[take]
                    reference[take] = ref
                    if metric == "wind":
                        method[take] = df[f"{a}_wind_method"].to_numpy()[take]
        key = "global_wind_1min" if metric == "wind" else "global_pressure"
        df[key] = result
        prefix = "global_wind" if metric == "wind" else "global_pressure"
        df[prefix + "_source"] = src
        df[prefix + "_iflag"] = flag
        df[prefix + "_corrected"] = corrected
        df[prefix + "_reference"] = reference
        df[prefix + "_raw"] = raw
        df[prefix + "_precorrection"] = before
        if metric == "wind":
            df[prefix + "_method"] = method
        return df

    @staticmethod
    def _bounded_wind(x, p):
        """Static correction exactly as in _merge, including validity guard."""
        x = np.asarray(x, float)
        g = x + (p["slope"] - 1) * np.clip(x, p["xmin"], p["xmax"]) + p["intercept"]
        return np.where(np.isfinite(g) & (g > 0) & (g <= 300), g, x)

    def _temporal_context(self, df):
        """Hours and contiguous tropical segments; never cross storms or phases."""
        t = np.full(len(df), np.nan)
        if "time" in df and pd.api.types.is_datetime64_any_dtype(df["time"]):
            dates = pd.to_datetime(df["time"], errors="coerce")
        elif "iso_time" in df:
            dates = pd.to_datetime(_text(df["iso_time"].to_numpy()), errors="coerce")
        else:
            return t, np.full(len(df), -1, dtype=int)
        dates = np.asarray(dates, dtype="datetime64[ns]")
        valid_time = ~np.isnat(dates)
        t[valid_time] = dates[valid_time].astype("int64") / 3.6e12
        eligible = (
            (df.global_nature.to_numpy() == "TS")
            & (df.global_nature_conflict.to_numpy() == 0)
            & valid_time
        )
        if "track_type" in df:
            eligible &= df.track_type.isin(["MAIN", ""]).to_numpy()
        if not len(df):
            return t, np.array([], dtype=int)
        storm = df.index.get_level_values("storm").to_numpy()
        slot = df.index.get_level_values("date_time").to_numpy()
        basin = df.basin.to_numpy()
        dt = np.diff(t)
        join = (
            eligible[1:]
            & eligible[:-1]
            & (storm[1:] == storm[:-1])
            & (basin[1:] == basin[:-1])
            & (np.diff(slot) == 1)
            & (dt > 0)
            & (dt <= self.max_step_hours + 1e-8)
        )
        seg = np.cumsum(np.r_[True, ~join])
        return t, np.where(eligible, seg, -1)

    def _fit_temporal(self, df):
        """Fit residual persistence and innovation gain on original paired lags.

        Exact elapsed-time matches (default 6h), not row shifts. At both
        endpoints the same agency wind-conversion convention must be used.
        """
        t, seg = self._temporal_context(df)
        models = {}
        for b, agencies in self.wind_priority.items():
            models[b] = {}
            ref = agencies[0]
            for a, p in self.wind_corrections.get(b, {}).items():
                x = df[f"{a}_wind_1min"].to_numpy(float)
                y = df[f"{ref}_wind_1min"].to_numpy(float)
                m = (
                    (df.basin.to_numpy() == b)
                    & (seg >= 0)
                    & self._calibration_mask(df, a, ref)
                )
                m &= np.isfinite(x) & np.isfinite(y)
                pairs = pd.DataFrame(
                    dict(
                        segment=seg[m],
                        time=t[m],
                        x=x[m],
                        y=y[m],
                        e=y[m] - self._bounded_wind(x[m], p),
                        sid=df.sid.to_numpy()[m],
                        mx=df[f"{a}_wind_method"].to_numpy()[m],
                        my=df[f"{ref}_wind_method"].to_numpy()[m],
                    )
                )
                # Round only for matching sub-nanosecond float representation.
                pairs["time"] = pairs.time.round(8)
                lag = pairs[["segment", "time", "x", "y", "e", "mx", "my"]].copy()
                lag["time"] = (lag.time + self.temporal_dt_hours).round(8)
                joined = pairs.merge(
                    lag,
                    on=["segment", "time"],
                    suffixes=("", "_lag"),
                    validate="one_to_one",
                )
                joined = joined[
                    (joined.mx == joined.mx_lag) & (joined.my == joined.my_lag)
                ]
                n = len(joined)
                ns = int(joined.sid.nunique())
                record = dict(
                    metric="wind_temporal",
                    basin=b,
                    agency=a,
                    reference=ref,
                    n=n,
                    n_storms=ns,
                    dt_hours=self.temporal_dt_hours,
                    status="insufficient",
                )
                if n >= self.min_pairs and ns >= self.min_storms:
                    dx = (joined.x - joined.x_lag).to_numpy()
                    dy = (joined.y - joined.y_lag).to_numpy()
                    e0 = joined.e_lag.to_numpy()
                    e1 = joined.e.to_numpy()
                    den = float(e0 @ e0)
                    den_x = float(dx @ dx)
                    if den > n * 1e-12:
                        rho_raw = float(e0 @ e1 / den)
                        rho = float(np.clip(rho_raw, 0.0, 0.9999))
                        # Negative innovation slopes are not physically useful here.
                        gamma = float(max(0.0, dx @ dy / den_x)) if den_x > 0 else None
                        q = dict(
                            rho=rho,
                            rho_raw=rho_raw,
                            gamma=gamma,
                            dt_hours=self.temporal_dt_hours,
                            n=n,
                            n_storms=ns,
                            rmse_residual=float(np.sqrt(np.mean((e1 - rho * e0) ** 2))),
                            half_life_hours=float(
                                -self.temporal_dt_hours * np.log(2) / np.log(rho)
                            )
                            if rho > 0
                            else 0.0,
                        )
                        if gamma is not None:
                            q["rmse_innovation"] = float(
                                np.sqrt(np.mean((dy - gamma * dx) ** 2))
                            )
                            q["rmse_innovation_identity"] = float(
                                np.sqrt(np.mean((dy - dx) ** 2))
                            )
                        models[b][a] = q
                        record.update(q, status="fitted")
                    else:
                        record["status"] = "zero_residual_variance"
                self.fit_audit.append(record)
        return models

    @staticmethod
    def _ar_bridge(e0, e1, h0, h1, rho, dt):
        """Conditional mean for a stationary Gaussian AR(1), on elapsed hours."""
        if rho <= 0:
            return 0.0
        z = np.log(rho) / dt
        # expm1 avoids numerical cancellation near a unit root.
        den = -np.expm1(2 * z * (h0 + h1))
        a = np.exp(z * h0) * (-np.expm1(2 * z * h1)) / den
        b = np.exp(z * h1) * (-np.expm1(2 * z * h0)) / den
        return a * e0 + b * e1

    def _reconstruct_wind(self, df, models):
        """Improve missing reference winds using real anchors, never imputed anchors.

        Short bracketed gaps: reference interpolation. Longer gaps: choose
        a secondary agency with usable paired anchors, preferring a complete
        block and two-sided matches; otherwise one-sided AR or static fallback.
        No extrapolation without secondary wind. All choices are recorded.
        """
        n = len(df)
        out = df.global_wind_1min.to_numpy(float, copy=True)
        raw = df.global_wind_raw.to_numpy(float, copy=True)
        pre = df.global_wind_precorrection.to_numpy(float, copy=True)
        source = df.global_wind_source.to_numpy(object, copy=True)
        flag = df.global_wind_iflag.to_numpy(object, copy=True)
        method = df.global_wind_method.to_numpy(object, copy=True)
        reference = df.global_wind_reference.to_numpy(object, copy=True)
        corrected = df.global_wind_corrected.to_numpy(np.int8, copy=True)
        kind = np.full(n, "", dtype=object)
        has = np.isfinite(out)
        kind[has & (source == reference)] = "reference"
        kind[has & (source != reference)] = "secondary"
        kind[has & (corrected == 1)] = "static"
        past = np.full(n, np.nan)
        future = past.copy()
        residual = past.copy()
        past_flag = np.full(n, "", dtype=object)
        future_flag = past_flag.copy()
        paired_past_flag = past_flag.copy()
        paired_future_flag = past_flag.copy()
        t, seg = self._temporal_context(df)
        basin = df.basin.to_numpy()
        winds = {a: df[f"{a}_wind_1min"].to_numpy(float) for a in self.agencies}
        raw_winds = {a: df[f"{a}_wind"].to_numpy(float) for a in self.agencies}
        conventions = {
            a: df[f"{a}_wind_method"].to_numpy(object) for a in self.agencies
        }
        flags = {a: self._flags(df, a) for a in self.agencies}

        if self.wind_reconstruction == "adaptive":
            # Each segment is contiguous in row order, same storm/basin/nature.
            boundaries = np.r_[0, np.flatnonzero(np.diff(seg) != 0) + 1, n]
            for l, r in zip(boundaries[:-1], boundaries[1:]):
                if l == r or seg[l] < 0:
                    continue
                b = basin[l]
                agencies = self.wind_priority.get(b, ())
                if not agencies:
                    continue
                ref = agencies[0]
                y = winds[ref]
                missing = ~np.isfinite(y[l:r])
                edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
                for start, end in zip(edges[::2] + l, edges[1::2] + l):
                    idx = np.arange(start, end)
                    left = start - 1 if start > l else None
                    right = end if end < r else None
                    if self.anchor_original_only:
                        if left is not None and flags[ref][left] != "O":
                            left = None
                        if right is not None and flags[ref][right] != "O":
                            right = None
                    same_ref = (
                        left is not None
                        and right is not None
                        and conventions[ref][left] == conventions[ref][right]
                    )
                    # Explicit short-gap interpolation baseline. Onset/end gaps
                    # have no second anchor and cannot be filled without data.
                    if same_ref and t[right] - t[left] <= self.short_gap_hours:
                        w = (t[idx] - t[left]) / (t[right] - t[left])
                        out[idx] = (1 - w) * y[left] + w * y[right]
                        source[idx] = "interpolation"
                        flag[idx] = ""
                        raw[idx] = np.nan
                        pre[idx] = np.nan
                        method[idx] = conventions[ref][left]
                        reference[idx] = ref
                        corrected[idx] = 0
                        kind[idx] = "interpolation"
                        past[idx] = t[idx] - t[left]
                        future[idx] = t[right] - t[idx]
                        past_flag[idx] = flags[ref][left]
                        future_flag[idx] = flags[ref][right]
                        continue
                    # Candidates: one common agency when possible, but partial
                    # coverage is allowed as a lower-ranked fallback per fix.
                    candidates = []
                    for rank, a in enumerate(agencies[1:]):
                        p = models.get(b, {}).get(a)
                        q = self.temporal_models.get(b, {}).get(a)
                        if not p or not q or not self.wind_correction:
                            continue
                        x = winds[a]
                        valid = np.isfinite(x[idx])
                        if not valid.any():
                            continue
                        al = left if left is not None and np.isfinite(x[left]) else None
                        ar = (
                            right
                            if right is not None and np.isfinite(x[right])
                            else None
                        )
                        if self.anchor_original_only:
                            if al is not None and flags[a][al] != "O":
                                al = None
                            if ar is not None and flags[a][ar] != "O":
                                ar = None
                        h0 = (
                            t[idx] - t[al]
                            if al is not None
                            else np.full(len(idx), np.inf)
                        )
                        h1 = (
                            t[ar] - t[idx]
                            if ar is not None
                            else np.full(len(idx), np.inf)
                        )
                        can_l = valid & (h0 <= self.max_anchor_hours)
                        can_r = valid & (h1 <= self.max_anchor_hours)
                        if al is not None:
                            can_l &= conventions[a][idx] == conventions[a][al]
                        if ar is not None:
                            can_r &= conventions[a][idx] == conventions[a][ar]
                        both = (
                            can_l
                            & can_r
                            & same_ref
                            & (h0 + h1 <= self.max_bridge_hours)
                        )
                        # If both anchors cannot form a bridge, use nearest.
                        use_l = can_l & (~can_r | (h0 <= h1)) & ~both
                        use_r = can_r & (~can_l | (h1 < h0)) & ~both
                        feasible = both | use_l | use_r
                        if not feasible.any():
                            continue
                        base = self._bounded_wind(x[idx], p)
                        prediction = base.copy()
                        e0 = (
                            y[al] - self._bounded_wind(x[al], p)
                            if al is not None
                            else 0.0
                        )
                        e1 = (
                            y[ar] - self._bounded_wind(x[ar], p)
                            if ar is not None
                            else 0.0
                        )
                        rho, dt = q["rho"], q["dt_hours"]
                        prediction[use_l] += rho ** (h0[use_l] / dt) * e0
                        prediction[use_r] += rho ** (h1[use_r] / dt) * e1
                        kinds = np.where(use_l, "ar1_past", "ar1_future").astype(object)
                        if both.any():
                            if (
                                self.two_sided_method == "innovation"
                                and q["gamma"] is not None
                            ):
                                w = h0[both] / (h0[both] + h1[both])
                                gamma = q["gamma"]
                                prediction[both] = (
                                    (1 - w) * y[al]
                                    + w * y[ar]
                                    + gamma
                                    * (x[idx[both]] - (1 - w) * x[al] - w * x[ar])
                                )
                                kinds[both] = "bidirectional"
                            else:
                                prediction[both] += self._ar_bridge(
                                    e0, e1, h0[both], h1[both], rho, dt
                                )
                                kinds[both] = "ar1_bridge"
                        feasible &= (
                            np.isfinite(prediction)
                            & (prediction > 0)
                            & (prediction <= 300)
                        )
                        # Prioritize two paired anchors, then full-gap coverage,
                        # then original agency priority. Don't inspect hidden y.
                        score = np.where(
                            feasible,
                            100 * both.astype(int) + 10 * int(valid.all()) - rank,
                            -10000,
                        )
                        candidates.append(
                            (
                                score,
                                a,
                                prediction,
                                base,
                                kinds,
                                use_l | both,
                                use_r | both,
                                h0,
                                h1,
                                al,
                                ar,
                            )
                        )
                    if candidates:
                        winner = np.argmax(
                            np.vstack([c[0] for c in candidates]), axis=0
                        )
                        for j, (
                            score,
                            a,
                            pred,
                            base,
                            kinds,
                            pl,
                            pr,
                            h0,
                            h1,
                            al,
                            ar,
                        ) in enumerate(candidates):
                            take = (winner == j) & (score > -10000)
                            ix = idx[take]
                            out[ix] = pred[take]
                            residual[ix] = pred[take] - base[take]
                            source[ix] = a
                            raw[ix] = raw_winds[a][ix]
                            pre[ix] = winds[a][ix]
                            flag[ix] = flags[a][ix]
                            method[ix] = conventions[a][ix]
                            reference[ix] = ref
                            corrected[ix] = 1
                            kind[ix] = kinds[take]
                            lp = take & pl
                            rp = take & pr
                            past[idx[lp]] = h0[lp]
                            future[idx[rp]] = h1[rp]
                            if al is not None:
                                past_flag[idx[lp]] = flags[ref][al]
                                paired_past_flag[idx[lp]] = flags[a][al]
                            if ar is not None:
                                future_flag[idx[rp]] = flags[ref][ar]
                                paired_future_flag[idx[rp]] = flags[a][ar]
        df["global_wind_1min"] = out
        df["global_wind_source"] = source
        df["global_wind_iflag"] = flag
        df["global_wind_raw"] = raw
        df["global_wind_precorrection"] = pre
        df["global_wind_method"] = method
        df["global_wind_reference"] = reference
        df["global_wind_corrected"] = corrected
        df["global_wind_reconstruction_method"] = kind
        df["global_wind_past_anchor_hours"] = past
        df["global_wind_future_anchor_hours"] = future
        df["global_wind_gap_hours"] = np.where(
            np.isfinite(past) & np.isfinite(future), past + future, np.nan
        )
        df["global_wind_past_anchor_iflag"] = past_flag
        df["global_wind_future_anchor_iflag"] = future_flag
        df["global_wind_past_secondary_iflag"] = paired_past_flag
        df["global_wind_future_secondary_iflag"] = paired_future_flag
        df["global_wind_correction_residual"] = residual
        df["global_wind_imputed"] = (np.isfinite(out) & (kind != "reference")).astype(
            np.int8
        )
        return df

    def harmonize_1min_wind(self, df, models=None):
        models = self.wind_corrections if models is None else models
        self._merge(df, self.wind_priority, "wind", models)
        return self._reconstruct_wind(df, models)

    def harmonize_pressure(self, df):
        return self._merge(
            df, self.pressure_priority, "pressure", self.pressure_corrections
        )

    def _fit_rmw(self, df):
        models = {}
        for b in self.wind_priority:
            m = (df.basin.to_numpy() == b) & self._calibration_mask(df, "usa")
            data = (
                pd.DataFrame(
                    {
                        "wind_ms": df.usa_wind * KT_TO_MS,
                        "rmw_km": df.usa_rmw * NM_TO_KM,
                        "sid": df.sid,
                    }
                )
                .loc[m]
                .dropna()
            )
            if (
                len(data) >= self.min_pairs
                and data.sid.nunique() >= self.min_storms
                and data.wind_ms.nunique() > 1
            ):
                p = fit_rmw_model(data)
                p["n_storms"] = int(data.sid.nunique())
                models[b] = p
            record = dict(
                metric="rmw",
                basin=b,
                n=len(data),
                n_storms=int(data.sid.nunique()),
                status="fitted" if b in models else "insufficient",
            )
            if b in models:
                pred = predict_rmw(data, p).to_numpy()
                truth = data.rmw_km.to_numpy()
                record.update(
                    p,
                    rmse_raw=float(np.sqrt(np.mean((p["median"] - truth) ** 2))),
                    rmse_fit=float(np.sqrt(np.mean((pred - truth) ** 2))),
                    bias_fit=float(np.mean(pred - truth)),
                    wind_units="m/s",
                    error_units="km",
                )
            self.fit_audit.append(record)
        return models

    def _fill_rmw(self, df):
        n = len(df)
        r = np.full(n, np.nan)
        src = np.full(n, "", dtype=object)
        fl = src.copy()
        for a in RMW_AGENCIES:
            x = df[f"{a}_rmw"].to_numpy(float) * NM_TO_KM
            take = np.isnan(r) & np.isfinite(x)
            r[take] = x[take]
            src[take] = a
            fl[take] = self._flags(df, a)[take]
        # USA-scale reference: prefer actual USA wind, otherwise uncorrected 1-min
        # equivalent from the selected agency; do not use 10-min or bias-corrected wind.
        w = (
            df.usa_wind.combine_first(df.global_wind_precorrection).combine_first(
                df.global_wind_1min
            )
            * KT_TO_MS
        )
        df["global_rmw_predictor_wind"] = w
        for b in self.wind_priority:
            bm = df.basin.to_numpy() == b
            p = self.rmw_models.get(b)
            tropical = df.global_nature.to_numpy() == "TS"
            if p:
                take = bm & np.isnan(r) & w.notna().to_numpy() & tropical
                predicted = predict_rmw(pd.DataFrame({"wind_ms": w}), p).to_numpy()
                r[take] = predicted[take]
                src[take] = "model"
                take = bm & np.isnan(r) & tropical
                r[take] = p["median"]
                src[take] = "basin_median"
            take = bm & np.isnan(r) & tropical
            r[take] = self.default_rmw_km
            src[take] = "default"
        df["global_rmw"] = r
        df["global_rmw_source"] = src
        df["global_rmw_iflag"] = fl
        df["global_rmw_imputed"] = np.isin(
            src, ["model", "basin_median", "default"]
        ).astype(np.int8)
        return df

    def get_10min_winds(self, df):
        self._fill_rmw(df)
        n = len(df)
        k = np.full(n, 0.93)
        exposure = np.full(n, "marine", dtype=object)
        if self.exposure != "marine":
            if self.signed_distance_var not in df:
                if self.exposure == "signed":
                    raise ValueError(
                        f"Required signed distance missing: {self.signed_distance_var}"
                    )
                warnings.warn(
                    "No signed coastline distance: using marine conversion; dist2land is unsigned.",
                    stacklevel=2,
                )
            else:
                d = pd.to_numeric(
                    df[self.signed_distance_var], errors="coerce"
                ).to_numpy(float)
                d = np.where(np.isfinite(d) & (np.abs(d) <= 21000), d, np.nan)
                if len(d) and np.isfinite(d).any() and not (d < 0).any():
                    warnings.warn(
                        "Signed distance contains no negative values; verify inland convention.",
                        stacklevel=2,
                    )
                factors = wind_conversion_factor(d, df.global_rmw.to_numpy())
                take = (
                    np.isfinite(factors)
                    & (df.global_nature.to_numpy() == "TS")
                    & df.global_wind_method.isin(["kk", "native_1min"]).to_numpy()
                )
                k[take] = factors[take]
                exposure[take] = "signed_rmw"
                exposure[~take] = "marine_fallback"
        # Nominal conversions are marine round-trips: do not modify native
        # 10-min fallback values via an inconsistent signed conversion.
        missing = df.global_wind_1min.isna().to_numpy()
        k[missing] = np.nan
        exposure[missing] = ""
        df["global_wind_10min_factor"] = k
        df["global_wind_exposure_method"] = exposure
        df["global_wind_10min"] = df.global_wind_1min * k
        return df

    @staticmethod
    def _category(df):
        # Comparable SSHWS intensity bins; nature is a separate label.
        # Non-tropical and missing winds are NaN, not categories -4/-5.
        w = df.global_wind_1min.to_numpy(float)
        cat = (
            np.searchsorted([34, 64, 83, 96, 113, 137], w, side="right").astype(float)
            - 1
        )
        cat[(df.global_nature.to_numpy() != "TS") | ~np.isfinite(w)] = np.nan
        df["global_category"] = cat
        return df

    def audit_coverage(self, data):
        """Coverage and incremental gain on raw agency values, by metric and basin."""
        df = self.prepare(data) if isinstance(data, xr.Dataset) else data
        rows = []
        for metric, priority, suffix in [
            ("wind", self.wind_priority, "wind"),
            ("pressure", self.pressure_priority, "pres"),
        ]:
            for b, agencies in priority.items():
                part = df.loc[df.basin == b]
                available = np.zeros(len(part), dtype=bool)
                for a in agencies:
                    has = part[f"{a}_{suffix}"].notna().to_numpy()
                    new = has & ~available
                    available |= has
                    rows.append(
                        dict(
                            metric=metric,
                            basin=b,
                            agency=a,
                            n_fixes=len(part),
                            n_available=int(has.sum()),
                            n_added=int(new.sum()),
                            coverage=float(available.mean()) if len(part) else np.nan,
                        )
                    )
        return pd.DataFrame(rows)

    def audit_corrections(self, ds):
        """Evaluate fitted mappings on independent storms supplied by caller.

        RMSE against reference agency, not ground truth. RMW evaluated against
        reported USA radii. Use a held-out dataset for meaningful diagnostics.
        """
        if not self.fitted:
            raise RuntimeError("Call fit() first")
        df = self.harmonize_nature(self.prepare(ds))
        self.convert_winds(df)
        rows = []
        for metric, priority, models, suffix in (
            ("wind", self.wind_priority, self.wind_corrections, "wind_1min"),
            ("pressure", self.pressure_priority, self.pressure_corrections, "pres"),
        ):
            for b, agencies in priority.items():
                ref = agencies[0]
                for a, p in models.get(b, {}).items():
                    x = df[f"{a}_{suffix}"].to_numpy(float)
                    y = df[f"{ref}_{suffix}"].to_numpy(float)
                    m = (
                        (df.basin.to_numpy() == b)
                        & self._calibration_mask(df, a, ref)
                        & np.isfinite(x)
                        & np.isfinite(y)
                    )
                    xx, yy = x[m], y[m]
                    if not len(xx):
                        continue
                    pred = (
                        xx
                        + (p["slope"] - 1) * np.clip(xx, p["xmin"], p["xmax"])
                        + p["intercept"]
                    )
                    good = (
                        (pred > 0) & (pred <= 300)
                        if metric == "wind"
                        else (pred >= 700) & (pred <= 1050)
                    )
                    pred = np.where(good, pred, xx)
                    rows.append(
                        dict(
                            metric=metric,
                            basin=b,
                            agency=a,
                            reference=ref,
                            n=len(xx),
                            n_storms=df.loc[m, "sid"].nunique(),
                            rmse_raw=np.sqrt(np.mean((xx - yy) ** 2)),
                            rmse_fit=np.sqrt(np.mean((pred - yy) ** 2)),
                            bias_fit=np.mean(pred - yy),
                        )
                    )
        for b, p in self.rmw_models.items():
            m = (
                (df.basin.to_numpy() == b)
                & self._calibration_mask(df, "usa")
                & df.usa_wind.notna().to_numpy()
                & df.usa_rmw.notna().to_numpy()
            )
            if not m.any():
                continue
            y = df.loc[m, "usa_rmw"].to_numpy() * NM_TO_KM
            pred = predict_rmw(
                pd.DataFrame({"wind_ms": df.loc[m, "usa_wind"] * KT_TO_MS}), p
            ).to_numpy()
            rows.append(
                dict(
                    metric="rmw",
                    basin=b,
                    agency="model",
                    reference="usa",
                    n=len(y),
                    n_storms=df.loc[m, "sid"].nunique(),
                    rmse_raw=np.sqrt(np.mean((p["median"] - y) ** 2)),
                    rmse_fit=np.sqrt(np.mean((pred - y) ** 2)),
                    bias_fit=np.mean(pred - y),
                )
            )
        return pd.DataFrame(rows)

    @staticmethod
    def audit_reconstruction_coverage(ds):
        """Count exported reconstruction types by basin, optionally after subsetting.

        Counts fixes with recognized basin, including missing wind. This
        reports provenance and coverage, not reconstruction accuracy.
        """
        methods = ds.global_wind_reconstruction_method
        basin = ds.basin.broadcast_like(methods).transpose(*methods.dims)
        valid = np.isfinite(
            ds.lat.broadcast_like(methods).transpose(*methods.dims).values
        )
        if "numobs" in ds and ds.numobs.dims == ("storm",):
            valid &= (
                np.arange(ds.sizes["date_time"])[None, :] < ds.numobs.values[:, None]
            )
        frame = pd.DataFrame(
            {
                "basin": _text(basin.values[valid]),
                "method": _text(methods.values[valid]),
            }
        )
        frame = frame[frame.basin != ""].copy()
        frame["method"] = frame.method.replace("", "MISSING")
        result = (
            frame.groupby(["basin", "method"]).size().rename("n_fixes").reset_index()
        )
        result["fraction"] = result.n_fixes / result.groupby("basin").n_fixes.transform(
            "sum"
        )
        return result

    def fit(self, ds):
        self.fitted = False
        self.fit_audit = []
        df = self.harmonize_nature(self.prepare(ds))
        self.convert_winds(df)
        if "iflag" not in df and self.original_only:
            warnings.warn(
                "iflag absent: cannot restrict fitting to original agency fixes.",
                stacklevel=2,
            )
        self.wind_corrections = (
            self.fit_wind_corrections(df) if self.wind_correction else {}
        )
        self.temporal_models = (
            self._fit_temporal(df)
            if self.wind_reconstruction == "adaptive" and self.wind_correction
            else {}
        )
        self.pressure_corrections = (
            self.fit_pressure_corrections(df)
            if self.pressure_method == "offset"
            else {}
        )
        self.rmw_models = self._fit_rmw(df)
        self.fitted = True
        return self

    def transform(self, ds):
        if not self.fitted:
            raise RuntimeError("Call fit() or load() first")
        df = self.harmonize_nature(self.prepare(ds))
        self.convert_winds(df)
        self.harmonize_1min_wind(df)
        self.harmonize_pressure(df)
        self.get_10min_winds(df)
        self._category(df)
        for prefix in ("global_wind", "global_pressure"):
            src = df[prefix + "_source"]
            prev = src.groupby(level="storm").shift()
            slot = pd.Series(
                df.index.get_level_values("date_time").to_numpy(), index=df.index
            )
            adjacent = slot.groupby(level="storm").diff().eq(1)
            df[prefix + "_source_switch"] = (
                adjacent & src.ne("") & prev.notna() & prev.ne("") & src.ne(prev)
            ).astype(np.int8)
        return self._to_dataset(ds, df)

    def fit_transform(self, ds):
        return self.fit(ds).transform(ds)

    def _to_dataset(self, ds, df):
        dims = ("storm", "date_time")
        shape = tuple(ds.sizes[d] for d in dims)
        retain = set(CORE) | {self.signed_distance_var}
        if self.keep_agency_vars:
            retain |= self._input_fields()
        base = (
            ds.isel(quadrant=slice(self.quadrant, self.quadrant + 1))
            if "quadrant" in ds.dims
            else ds
        )
        out = base[[v for v in base.data_vars if v in retain]].copy(deep=False)
        # Keep a length-one quadrant dimension even if no selected variable uses it.
        if "quadrant" in base.dims:
            if base.sizes["quadrant"] != 1:
                raise ValueError("Invalid quadrant index")
            if "quadrant" not in out.dims:
                out = out.assign_coords(
                    quadrant=base.coords["quadrant"]
                    if "quadrant" in base.coords
                    else [self.quadrant]
                )
        else:
            out = out.assign_coords(quadrant=[self.quadrant])
        for d in dims:
            if d not in out.dims:
                out = out.assign_coords({d: np.arange(ds.sizes[d])})
        ii = df.index.get_level_values("storm").to_numpy()
        jj = df.index.get_level_values("date_time").to_numpy()
        for v in df.columns:
            if not v.startswith("global_"):
                continue
            col = df[v]
            if col.dtype.kind in "OUS":
                width = max(1, max((len(str(x)) for x in col), default=1))
                arr = np.full(shape, b"", dtype=f"S{width}")
                arr[ii, jj] = col.to_numpy(dtype=f"S{width}")
            elif col.dtype.kind in "ib":
                # float NaN for padding, not a false quality flag
                arr = np.full(shape, np.nan, dtype=np.float32)
                arr[ii, jj] = col.to_numpy(float)
            else:
                arr = np.full(shape, np.nan, dtype=np.float32)
                arr[ii, jj] = col.to_numpy(float)
            out[v] = (dims, arr)
        units = {
            "global_wind_1min": "knots",
            "global_wind_10min": "knots",
            "global_wind_raw": "knots",
            "global_wind_precorrection": "knots",
            "global_pressure": "hPa",
            "global_pressure_raw": "hPa",
            "global_pressure_precorrection": "hPa",
            "global_rmw": "km",
            "global_rmw_predictor_wind": "m s-1",
            "global_wind_10min_factor": "1",
            "global_category": "1",
        }
        for v, u in units.items():
            out[v].attrs["units"] = u
        out.global_nature_explicit_et.attrs["description"] = (
            "1 if selected nature is ET and at least one configured agency explicitly reports ET; not independent validation"
        )
        out.global_nature.attrs.update(
            description="TS tropical, ET extratropical, SS subtropical, DS disturbance, MX unresolved mixture, NR not reported; blank padding"
        )
        out.global_category.attrs.update(
            description="Saffir-Simpson-equivalent intensity bins from harmonized 1-minute winds; -1 depression, 0 tropical storm, 1-5 hurricane categories; tropical only"
        )
        out.global_wind_1min.attrs["description"] = (
            "Reference or reconstructed 1-minute equivalent, optionally mapped to basin reference; not independent truth"
        )
        out.global_wind_10min.attrs["description"] = (
            "WMO endpoint-based 10-minute equivalent; signed-RMW blend is experimental, not physical decay"
        )
        out.global_rmw.attrs["description"] = (
            "Priority USA, Reunion, BoM radii in km, then tropical-only imputation; source flags retained"
        )
        out.global_wind_10min_factor.attrs["description"] = (
            "0.93 marine or 0.93-0.09*eyewall_land_fraction using signed distance; tropical KK/native 1-min only"
        )
        out.global_wind_reconstruction_method.attrs["description"] = (
            "reference, secondary (unmapped), static, interpolation, ar1_past, ar1_future, ar1_bridge, bidirectional; blank missing"
        )
        for v in (
            "global_wind_past_anchor_hours",
            "global_wind_future_anchor_hours",
            "global_wind_gap_hours",
        ):
            out[v].attrs["units"] = "h"
        out.global_wind_gap_hours.attrs["description"] = (
            "Elapsed time between both used anchors; NaN for one/no anchor"
        )
        out.global_wind_correction_residual.attrs.update(
            units="knots",
            description="Temporal adjustment to bounded static baseline; NaN otherwise",
        )
        out.global_wind_imputed.attrs["description"] = (
            "1 when reconstructed from secondary agency or interpolation; 0 for reference or missing; combine with wind validity"
        )
        out.global_wind_source.attrs["description"] = (
            "Agency providing current wind, or interpolation when no current value used"
        )
        for v in (
            "global_wind_past_anchor_iflag",
            "global_wind_future_anchor_iflag",
            "global_wind_past_secondary_iflag",
            "global_wind_future_secondary_iflag",
        ):
            out[v].attrs["description"] = (
                "IBTrACS agency interpolation flag at used temporal anchor; blank if unused"
            )
        out.attrs = dict(ds.attrs)
        out.attrs.update(
            harmonizer_version=str(self.VERSION),
            harmonizer_config=json.dumps(self._config(), sort_keys=True),
            harmonizer_models=json.dumps(
                self._state(), sort_keys=True, allow_nan=False
            ),
            harmonizer_note="Derived best-track estimates; see per-variable sources and flags. No temporal resampling.",
        )
        
        for var, averaging_period in (
            ("global_wind_1min", 60),
            ("global_wind_10min", 600),
        ):
            attrs = out[var].attrs.copy()

            out[var] = out[var] * KT_TO_MS

            out[var].attrs = attrs
            out[var].attrs["units"] = "m s-1"
            out[var].attrs["averaging_period_seconds"] = averaging_period

        out.attrs["wind_speed_units"] = "m s-1"

        return out

    def _config(self):
        keys = (
            "wind_priority",
            "nature_priority",
            "pressure_priority",
            "nature_policy",
            "wind_method",
            "wind_correction",
            "pressure_method",
            "exposure",
            "signed_distance_var",
            "min_pairs",
            "min_storms",
            "original_only",
            "default_rmw_km",
            "prefer_original",
            "keep_agency_vars",
            "quadrant",
            "wind_reconstruction",
            "temporal_dt_hours",
            "short_gap_hours",
            "max_anchor_hours",
            "max_bridge_hours",
            "max_step_hours",
            "two_sided_method",
            "anchor_original_only",
        )
        return {k: getattr(self, k) for k in keys}

    def _state(self):
        return dict(
            wind_corrections=self.wind_corrections,
            pressure_corrections=self.pressure_corrections,
            rmw_models=self.rmw_models,
            fit_audit=self.fit_audit,
            temporal_models=self.temporal_models,
        )

    def save(self, path):
        if not self.fitted:
            raise RuntimeError("No fitted model to save")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                dict(version=self.VERSION, config=self._config(), state=self._state()),
                indent=2,
                allow_nan=False,
            )
        )

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        if payload["version"] not in (1, cls.VERSION):
            raise ValueError("Unsupported harmonizer version")
        config = dict(payload["config"])
        if payload["version"] == 1:
            config["wind_reconstruction"] = "static"
        obj = cls(**config)
        for k, v in payload["state"].items():
            setattr(obj, k, v)
        obj.fitted = True
        return obj

    @staticmethod
    def export(ds, path, engine=None):
        """Export clean NetCDF, with compression when using netCDF4/h5netcdf."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if engine is None:
            import importlib.util

            engine = next(
                (
                    x
                    for x in ("netcdf4", "h5netcdf")
                    if importlib.util.find_spec("netCDF4" if x == "netcdf4" else x)
                ),
                "scipy",
            )
        # Strip original storage/chunk encodings (they may refer to full quadrant
        # dimensions); preserve decoded values and metadata. Let xarray encode time.
        out = ds.copy(deep=False)
        for v in out.variables:
            out[v].encoding = {}
        enc = (
            {
                v: {"zlib": True, "complevel": 4}
                for v in out.data_vars
                if out[v].dtype.kind in "fiu" and out[v].ndim > 0
            }
            if engine != "scipy"
            else {}
        )
        out.to_netcdf(path, engine=engine, encoding=enc)
        return path
