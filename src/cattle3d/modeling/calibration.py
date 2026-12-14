"""Herd calibration and drift: the per-farm layer on top of the shared model.

Owns: fitting a linear correction from a herd's reference weighings, the
prediction interval that goes with it, and the check that a calibrated herd
has drifted since. Must not know about storage, files or HTTP; it takes arrays.

The study (H3) found that a model moved to a new herd is off mostly by a
shift and a slope, and that a slope + intercept fit on 20 weighed animals
brings the error back to within 1 MAPE point of training on that herd.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy import stats

from cattle3d.evaluation.experiments import conformal_quantile, min_conformal_size

# Below MIN no correction is fitted. From SLOPE on, a slope may be fitted too,
# when it predicts the reference animals better than an offset alone, each
# animal left out in turn (each refit of a slope then still has 4 animals).
# reports/experiments/calibration_rule: over two herds and both transfer
# directions this rule was never more than 2.3 kg MAE behind the best rule at
# 5-8 animals; the earlier rule (offset only below 10) was up to 29 kg behind
# when the slope was far from 1. Exploratory: one pair of herds.
MIN_CALIBRATION_ANIMALS = 3
SLOPE_CALIBRATION_ANIMALS = 5
# A safety net under that choice: reference animals whose model outputs span
# less than this get no slope, however well it fits them (a near-constant
# output can fit any slope). Engineering default. It is kept small on purpose:
# a model moved to a herd of another build can compress its outputs (Angus
# model on Hereford: SD 16 kg against 72 kg of weight, slope about 4), and a
# 30 kg floor withheld the slope in 31 % of 5-animal reference sets there.
MIN_SLOPE_SPREAD_KG = 10.0
# H3b: with 20 reference animals 90-96 % of random reference sets met the margin.
RECOMMENDED_CALIBRATION_ANIMALS = 20

# Drift: spot weighings after calibration, scored on the most recent window.
# DRIFT_MIN_KG is an engineering default (about half the within-herd MAE),
# not a validated threshold: a smaller shift is inside the model's own error.
DRIFT_MIN_ANIMALS = 5
DRIFT_WINDOW = 20
DRIFT_MIN_KG = 10.0

INTERCEPT, SLOPE_AND_INTERCEPT = "intercept", "intercept+slope"
# How the interval of a correction was obtained.
LOO_CONFORMAL = "loo-split-conformal"  # LOO residuals of the same correction rule, at least the model interval
LEGACY_UNKNOWN = "legacy-unknown"  # saved by a version that kept only slope and intercept

# Interval status of a correction (and of a prediction made with it).
INTERVAL_OK = "ok"
INTERVAL_INSUFFICIENT = "insufficient_reference"  # too few reference animals for the level
INTERVAL_LEGACY = "legacy_recalibrate"  # width lost in an old saved correction


@dataclass(frozen=True)
class HerdCorrection:
    """weight = slope × model output + intercept, with its own interval.

    ``half_width_kg`` is None when the interval is not available: fewer
    reference animals than a split-conformal interval at ``1 − alpha`` needs
    (see ``min_conformal_size``), or a legacy correction whose width was not
    saved. The weight is still corrected; only the bounds are missing.
    """

    slope: float
    intercept_kg: float
    n_reference: int
    half_width_kg: float | None
    alpha: float = 0.1
    method: str = INTERCEPT
    interval_method: str = LOO_CONFORMAL
    raw_range_kg: tuple[float, float] | None = None  # model outputs of the reference animals
    model_id: str | None = None  # the model the correction was fitted for

    @property
    def interval_status(self) -> str:
        if self.half_width_kg is not None:
            return INTERVAL_OK
        return INTERVAL_LEGACY if self.interval_method == LEGACY_UNKNOWN else INTERVAL_INSUFFICIENT

    @property
    def interval_note(self) -> str | None:
        """Why there are no bounds, in words for the operator; None when there are."""
        if self.interval_status == INTERVAL_INSUFFICIENT:
            need = min_conformal_size(self.alpha)
            return (
                f"no {round((1 - self.alpha) * 100)} % interval: {self.n_reference} reference weighings, "
                f"at least {need} are needed"
            )
        if self.interval_status == INTERVAL_LEGACY:
            return "calibration saved by an older version without its interval: recalibrate"
        return None

    def apply(self, raw: np.ndarray) -> np.ndarray:
        return self.slope * np.asarray(raw, float) + self.intercept_kg

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["raw_range_kg"] = None if self.raw_range_kg is None else list(self.raw_range_kg)
        d["interval_status"] = self.interval_status
        return d

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "HerdCorrection":
        names = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in d.items() if k in names}
        if kwargs.get("raw_range_kg") is not None:
            lo, hi = kwargs["raw_range_kg"]  # type: ignore[misc]
            kwargs["raw_range_kg"] = (float(lo), float(hi))
        return cls(**kwargs)  # type: ignore[arg-type]

    @classmethod
    def legacy(cls, slope: float, intercept_kg: float) -> "HerdCorrection":
        """A (slope, intercept) pair saved before corrections kept their
        interval. The lost width cannot be rebuilt from two numbers."""
        method = INTERCEPT if slope == 1.0 else SLOPE_AND_INTERCEPT
        return cls(float(slope), float(intercept_kg), 0, None, method=method, interval_method=LEGACY_UNKNOWN)


def _fit(raw: np.ndarray, weight: np.ndarray, method: str) -> tuple[float, float]:
    if method == SLOPE_AND_INTERCEPT and np.ptp(raw) > 0:
        slope, intercept = np.polyfit(raw, weight, 1)
        return float(slope), float(intercept)
    return 1.0, float(np.mean(weight - raw))


def _loo_residuals(raw: np.ndarray, weight: np.ndarray, method: str) -> np.ndarray:
    """Scale weight minus the corrected prediction of each animal, with the
    correction refitted without that animal."""
    out = np.empty(raw.size)
    for i in range(raw.size):
        keep = np.arange(raw.size) != i
        s, b = _fit(raw[keep], weight[keep], method)
        out[i] = weight[i] - (s * raw[i] + b)
    return out


def correction_method(raw: np.ndarray, weight: np.ndarray) -> str:
    """Offset only, or slope and offset: the one with the smaller
    leave-one-out error on the reference animals. Offset only below
    ``SLOPE_CALIBRATION_ANIMALS`` animals or when their predictions span less
    than ``MIN_SLOPE_SPREAD_KG``."""
    raw, weight = np.asarray(raw, float), np.asarray(weight, float)
    if raw.size < SLOPE_CALIBRATION_ANIMALS or np.ptp(raw) < MIN_SLOPE_SPREAD_KG:
        return INTERCEPT
    slope_err = np.abs(_loo_residuals(raw, weight, SLOPE_AND_INTERCEPT)).mean()
    offset_err = np.abs(_loo_residuals(raw, weight, INTERCEPT)).mean()
    return SLOPE_AND_INTERCEPT if slope_err < offset_err else INTERCEPT


def fit_correction(
    raw: np.ndarray, weight: np.ndarray, alpha: float = 0.1, min_half_width_kg: float = 0.0,
    model_id: str | None = None,
) -> HerdCorrection:
    """Fit a herd correction from model outputs and scale weights of the same animals.

    The rule (intercept only, or slope and intercept) is chosen once from all
    reference animals (``correction_method``), and every leave-one-out refit
    uses the same rule, so the LOO residuals describe the correction that is
    actually applied. The rule was picked by the same residuals, so the
    interval can be slightly optimistic. The
    interval is split-conformal on those residuals (in-sample residuals would
    be too optimistic with 20 animals) and never narrower than
    ``min_half_width_kg``, the model's own interval. With fewer reference
    animals than the level needs there is no interval (``half_width_kg`` None).
    """
    raw, weight = np.asarray(raw, float), np.asarray(weight, float)
    if raw.shape != weight.shape or raw.ndim != 1:
        raise ValueError("raw predictions and weights must be 1-D arrays of equal length")
    if not (np.isfinite(raw).all() and np.isfinite(weight).all()):
        raise ValueError("reference predictions and weights must be finite numbers")
    if raw.size < MIN_CALIBRATION_ANIMALS:
        raise ValueError(
            f"at least {MIN_CALIBRATION_ANIMALS} reference weighings are needed to calibrate a herd, "
            f"got {raw.size}"
        )
    method = correction_method(raw, weight)
    slope, intercept = _fit(raw, weight, method)
    loo = _loo_residuals(raw, weight, method)
    q = conformal_quantile(np.abs(loo), alpha)
    half_width = float(max(min_half_width_kg, q)) if np.isfinite(q) else None
    return HerdCorrection(
        slope, intercept, int(raw.size), half_width, alpha=float(alpha), method=method,
        interval_method=LOO_CONFORMAL, raw_range_kg=(float(raw.min()), float(raw.max())), model_id=model_id,
    )


@dataclass(frozen=True)
class DriftCheck:
    n_weighings: int
    mean_residual_kg: float | None  # scale weight minus prediction
    ci_low_kg: float | None
    ci_high_kg: float | None
    drifted: bool
    message: str


def check_drift(residuals: np.ndarray) -> DriftCheck:
    """Has the herd moved away from its calibration?

    ``residuals`` are scale weight minus calibrated prediction, oldest first,
    for spot weighings made after the calibration. Drift is declared when the
    95 % t-interval of the recent mean excludes zero and the mean is at least
    ``DRIFT_MIN_KG``.
    """
    r = np.asarray(residuals, float)[-DRIFT_WINDOW:]
    if r.size < DRIFT_MIN_ANIMALS:
        mean = float(r.mean()) if r.size else None
        return DriftCheck(
            int(r.size), mean, None, None, False,
            f"{DRIFT_MIN_ANIMALS} spot weighings after calibration are needed for a drift check, "
            f"have {r.size}",
        )
    mean = float(r.mean())
    half = float(stats.t.ppf(0.975, r.size - 1) * r.std(ddof=1) / np.sqrt(r.size))
    lo, hi = mean - half, mean + half
    drifted = (lo > 0 or hi < 0) and abs(mean) >= DRIFT_MIN_KG
    message = (
        f"predictions are off by {mean:+.1f} kg on the last {r.size} weighings; recalibrate"
        if drifted
        else f"no drift on the last {r.size} weighings (mean {mean:+.1f} kg)"
    )
    return DriftCheck(int(r.size), mean, lo, hi, drifted, message)
