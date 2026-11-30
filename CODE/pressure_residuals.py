"""Zero-mean stochastic pressure-tendency innovation laws and AR(1) persistence.

Every distribution represents signed pressure errors (hPa / 3h): negative
means faster-than-predicted intensification. Gamma is a TWO-SIDED signed
gamma mixture, not a single positive-support gamma.

Caution: goodness-of-fit of one-step residuals is not a simulation validation.
"""
from dataclasses import dataclass
import numpy as np
from scipy import stats
from scipy.optimize import minimize
from scipy.special import expit

FAMILIES = ("normal", "student_t", "two_piece_normal", "two_piece_student_t", "signed_gamma", "empirical")
_EPS = 1e-12


def _offset_student(df):
    # E[abs(T_df)] for a standard Student-t; df > 1.
    return 2.0 * df / (df - 1.0) * stats.t.pdf(0.0, df)


def _two_piece_logpdf(x, a, b, df=None):
    x = np.asarray(x, float)
    moment = np.sqrt(2.0 / np.pi) if df is None else _offset_student(df)
    loc = -moment * (b - a)  # distribution has EXACT mean zero
    z = x - loc
    scale = np.where(z < 0, a, b)
    if df is None:
        return np.log(np.sqrt(2 / np.pi) / (a + b)) - 0.5 * (z / scale)**2
    return np.log(2.0 / (a + b)) + stats.t.logpdf(z / scale, df)


@dataclass
class ResidualLaw:
    family: str
    params: dict
    pool: np.ndarray | None = None

    def logpdf(self, x):
        x = np.asarray(x, float)
        p = self.params
        if self.family == "normal":
            return stats.norm.logpdf(x, loc=0, scale=p["scale"])
        if self.family == "student_t":
            return stats.t.logpdf(x / p["scale"], df=p["df"]) - np.log(p["scale"])
        if self.family == "two_piece_normal":
            return _two_piece_logpdf(x, p["negative_scale"], p["positive_scale"])
        if self.family == "two_piece_student_t":
            return _two_piece_logpdf(x, p["negative_scale"], p["positive_scale"], p["df"])
        if self.family == "signed_gamma":
            # The unshifted variate is positive or negative gamma; subtraction
            # of exact mixture mean ensures zero-mean innovations.
            z = x + p["mean_unshifted"]
            neg = z < 0
            result = np.empty_like(z, float)
            result[neg] = np.log(p["p_negative"]) + stats.gamma.logpdf(
                -z[neg], a=p["negative_shape"], scale=p["negative_scale"])
            result[~neg] = np.log1p(-p["p_negative"]) + stats.gamma.logpdf(
                z[~neg], a=p["positive_shape"], scale=p["positive_scale"])
            return np.where(np.isfinite(result), result, -1e12)
        raise ValueError(f"No parametric density for family {self.family}")

    def draw(self, rng, size=None):
        p = self.params
        if self.family == "empirical":
            if self.pool is None or not len(self.pool):
                raise ValueError("Empirical residual pool is missing")
            return rng.choice(self.pool, size=size)
        if self.family == "normal":
            return rng.normal(0, p["scale"], size=size)
        if self.family == "student_t":
            return p["scale"] * rng.standard_t(p["df"], size=size)
        if self.family in ("two_piece_normal", "two_piece_student_t"):
            a, b = p["negative_scale"], p["positive_scale"]
            shape = size if size is not None else ()
            u = rng.random(shape)
            left = u < a / (a + b)
            z = (np.abs(rng.standard_normal(shape)) if self.family == "two_piece_normal"
                 else np.abs(rng.standard_t(p["df"], size=shape)))
            moment = np.sqrt(2/np.pi) if self.family == "two_piece_normal" else _offset_student(p["df"])
            return -moment * (b-a) + np.where(left, -a*z, b*z)
        if self.family == "signed_gamma":
            shape = size if size is not None else ()
            left = rng.random(shape) < p["p_negative"]
            draws_neg = rng.gamma(p["negative_shape"], p["negative_scale"], size=shape)
            draws_pos = rng.gamma(p["positive_shape"], p["positive_scale"], size=shape)
            return np.where(left, -draws_neg, draws_pos) - p["mean_unshifted"]
        raise ValueError(self.family)

    def to_dict(self):
        return {"family": self.family, "params": {k: float(v) for k, v in self.params.items()},
                "pool_external": self.family == "empirical"}

    @classmethod
    def from_dict(cls, obj, pool=None):
        if obj["family"] not in FAMILIES:
            raise ValueError("Unsupported residual law")
        return cls(obj["family"], obj["params"], pool)


def fit_law(x, family, *, max_n=15000, seed=27112026):
    """Fit residual law on training storms only.

    Parameteric fits are zero-mean by construction. Gamma uses separate
    moment-normalized sign fits and is centered post-fit; it is a diagnostic
    candidate, not a formal constrained MLE like the others.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 60:
        raise ValueError(f"Need >=60 residuals, got {len(x)}")
    if len(x) > max_n:
        x = np.random.default_rng(seed).choice(x, size=max_n, replace=False)
    x = x - x.mean()  # numerical guard; M0 fitted intercept should already ensure this
    sd = max(float(np.std(x)), 0.01)
    if family == "normal":
        return ResidualLaw(family, {"scale": sd})
    if family == "empirical":
        # Full-mean centering for final pool occurs in the calibration script.
        return ResidualLaw(family, {}, x.copy())
    if family == "student_t":
        def nll(v):
            df, scale = 2.05 + np.exp(v[0]), np.exp(v[1])
            return -float(np.mean(stats.t.logpdf(x / scale, df) - np.log(scale)))
        res = minimize(nll, [np.log(7), np.log(sd)], method="L-BFGS-B",
                       bounds=[(-4, np.log(120)), (np.log(sd/30), np.log(sd*30))])
        return ResidualLaw(family, {"df": 2.05 + np.exp(res.x[0]), "scale": np.exp(res.x[1])})
    if family in ("two_piece_normal", "two_piece_student_t"):
        def nll(v):
            a, b = np.exp(v[0]), np.exp(v[1])
            df = 2.05 + np.exp(v[2]) if family == "two_piece_student_t" else None
            return -float(np.mean(_two_piece_logpdf(x, a, b, df)))
        init = [np.log(sd), np.log(sd)]
        bounds = [(np.log(sd/30), np.log(sd*30))] * 2
        if family == "two_piece_student_t":
            init.append(np.log(7))
            bounds.append((-4, np.log(120)))
        res = minimize(nll, init, method="L-BFGS-B", bounds=bounds)
        result = {"negative_scale": np.exp(res.x[0]), "positive_scale": np.exp(res.x[1])}
        if family == "two_piece_student_t":
            result["df"] = 2.05 + np.exp(res.x[2])
        return ResidualLaw(family, result)
    if family == "signed_gamma":
        negative, positive = -x[x < 0], x[x > 0]
        if min(len(negative), len(positive)) < 20:
            raise ValueError("Signed gamma needs >=20 positive and negative residuals")
        kneg, _, tneg = stats.gamma.fit(negative, floc=0)
        kpos, _, tpos = stats.gamma.fit(positive, floc=0)
        q = len(negative) / len(x)
        mn = (1-q) * kpos*tpos - q*kneg*tneg
        return ResidualLaw(family, {"p_negative": q,
                        "negative_shape": kneg, "negative_scale": tneg,
                        "positive_shape": kpos, "positive_scale": tpos,
                        "mean_unshifted": mn})
    raise ValueError(f"Unsupported family {family}")


def consecutive_residual_pairs(frame, residuals):
    """Adjacent residual pairs from the SAME storm, exactly 3h apart.

    The first row contains e_{t-1}; the second e_t. No cross-storm links.
    """
    t = frame[["storm_id", "time_days"]].copy()
    t["err"] = np.asarray(residuals, float)
    t = t.sort_values(["storm_id", "time_days"], kind="mergesort")
    prev = t.groupby("storm_id")[["err", "time_days"]].shift(1)
    ok = (abs(t.time_days - prev.time_days - .125) < .002)
    ok &= np.isfinite(prev.err) & np.isfinite(t.err)
    return prev.err[ok].to_numpy(float), t.err[ok].to_numpy(float)


def ar1_slope(frame, residuals):
    prev, curr = consecutive_residual_pairs(frame, residuals)
    if len(prev) < 100:
        raise ValueError("Insufficient 3h consecutive observations for AR(1)")
    slope = float(np.dot(prev, curr) / np.dot(prev, prev))
    return float(np.clip(slope, -0.95, 0.95)), len(prev)


@dataclass
class InnovationProcess:
    law: ResidualLaw
    rho: float = 0.0

    def draw(self, rng, previous=None):
        """One signed pressure-tendency error, with AR(1) state if requested.

        At storm genesis, burn in to approximate a stationary innovation state.
        Each simulator storm must carry its OWN previous error state.
        """
        if previous is None:
            if abs(self.rho) < 1e-12:
                return float(self.law.draw(rng))
            # Draw all burn-in innovations at once; avoids 80 scalar RNG calls
            # per storm.  80 terms decay to <2% for |rho|<=0.95.
            shocks = np.asarray(self.law.draw(rng, size=80), float)
            return float(np.dot(shocks, self.rho ** np.arange(79, -1, -1)))
        return float(self.rho * previous + self.law.draw(rng))

    def to_dict(self):
        return {"dynamics": "ar1" if abs(self.rho) > 1e-12 else "iid",
                "rho": float(self.rho), "law": self.law.to_dict()}

    @classmethod
    def from_dict(cls, obj, pool=None):
        return cls(ResidualLaw.from_dict(obj["law"], pool), float(obj["rho"]))


def fit_process(train, residual, family, dynamics="iid", max_n=15000, seed=27112026):
    residual = np.asarray(residual, float)
    if dynamics == "iid":
        return InnovationProcess(fit_law(residual, family, max_n=max_n, seed=seed), 0.0)
    if dynamics != "ar1":
        raise ValueError("dynamics must be iid or ar1")
    rho, _ = ar1_slope(train, residual)
    prev, curr = consecutive_residual_pairs(train, residual)
    eta = curr - rho*prev
    return InnovationProcess(fit_law(eta, family, max_n=max_n, seed=seed), rho)


def conditional_log_score(proc, test, residual):
    """Conditional NLL per actual consecutive 3h pair (common scoring domain)."""
    prev, curr = consecutive_residual_pairs(test, residual)
    if len(prev) == 0:
        return float("nan"), 0
    eta = curr - proc.rho*prev
    if proc.law.family == "empirical":
        return float("nan"), len(eta)
    score = -np.asarray(proc.law.logpdf(eta), float)
    return float(np.mean(score)), len(eta)


def lag1_correlation(frame, residual):
    prev, curr = consecutive_residual_pairs(frame, residual)
    if len(prev) < 10:
        return np.nan
    return float(np.corrcoef(prev, curr)[0, 1])
