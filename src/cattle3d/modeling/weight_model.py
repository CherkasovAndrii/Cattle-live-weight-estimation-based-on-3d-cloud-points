"""The deployable weight model: one saved artifact with prediction, interval
and operating-range check.

Owns: fitting the deployable ensemble, its conformal interval, the training
range it may be trusted in, and the quality gates on input views. Must not
know about files of specific datasets; it takes feature rows.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from cattle3d import __version__
from cattle3d.evaluation.experiments import conformal_quantile, oof_predictions, require_one_row_per_animal
from cattle3d.evaluation.stats import metrics
from cattle3d.modeling.calibration import INTERVAL_OK, HerdCorrection, fit_correction
from cattle3d.modeling.models import PHYSICS_FEATURE, VOLUME_FEATURES, deployable_model
from cattle3d.types import Prediction

# Quality gates: below these the segmentation is too thin to trust.
MIN_POINTS = {"left_n_points": 3_000, "right_n_points": 3_000, "top_n_points": 8_000}
# Animals whose trunk volume lies outside the training range by more than
# this fraction of the range are flagged; out-of-range error is mostly bias.
RANGE_TOLERANCE = 0.05
# Interval of a model without a herd correction: split-conformal on the
# out-of-fold residuals of the training herds (valid inside those herds only).
MODEL_INTERVAL = "split-conformal on training out-of-fold residuals"


def uncalibrated_reason(herd: str) -> str:
    return f"herd {herd!r} is not calibrated: expect a systematic shift; weigh reference animals and calibrate"


STALE_CORRECTION = "the herd calibration was fitted for another model: recalibrate"


class ModelInputError(ValueError):
    """The feature row is missing required features."""


@dataclass
class WeightModel:
    features: tuple[str, ...]
    estimator: object
    interval_half_width_kg: float
    alpha: float
    volume_range: tuple[float, float]
    volume_median: float
    volume_iqr: float
    weight_range: tuple[float, float]
    herd_corrections: dict[str, HerdCorrection] = field(default_factory=dict)
    training_herds: tuple[str, ...] = ()
    n_training_animals: int = 0
    cv_metrics: dict[str, float] = field(default_factory=dict)
    created_utc: str = ""
    package_version: str = __version__
    model_id: str = ""

    def __post_init__(self) -> None:
        if not self.model_id:
            self.model_id = self._fingerprint()

    def _fingerprint(self) -> str:
        """Identity of this trained model, so a herd correction can say which
        model it belongs to (the package version is the same for every retrain)."""
        key = repr((self.package_version, self.created_utc, self.features, self.training_herds,
                    self.n_training_animals, round(self.interval_half_width_kg, 6), self.weight_range))
        return hashlib.sha256(key.encode()).hexdigest()[:12]

    def __setstate__(self, state: dict) -> None:
        """Load models saved by older versions: (slope, intercept) pairs become
        legacy corrections without an interval, and new fields get defaults."""
        state = dict(state)
        state["herd_corrections"] = {
            herd: c if isinstance(c, HerdCorrection) else HerdCorrection.legacy(*c)
            for herd, c in state.get("herd_corrections", {}).items()
        }
        self.__dict__.update(state)
        if not getattr(self, "model_id", ""):
            self.model_id = self._fingerprint()

    # ---- fitting -----------------------------------------------------------
    @classmethod
    def fit(cls, table: pd.DataFrame, alpha: float = 0.1, seed: int = 0) -> "WeightModel":
        if "animal_id" in table.columns:
            require_one_row_per_animal(table)
        features = VOLUME_FEATURES
        X = table[list(features)].to_numpy(float)
        y = table["weight_kg"].to_numpy(float)
        oof = oof_predictions(deployable_model, X, y, seeds=(seed,))[0]
        volume = table[PHYSICS_FEATURE].to_numpy(float)
        q75, q25 = np.percentile(volume, [75, 25])
        return cls(
            features=features,
            estimator=deployable_model(seed).fit(X, y),
            interval_half_width_kg=conformal_quantile(np.abs(oof - y), alpha),
            alpha=alpha,
            volume_range=(float(volume.min()), float(volume.max())),
            volume_median=float(np.median(volume)),
            volume_iqr=float(q75 - q25),
            weight_range=(float(y.min()), float(y.max())),
            training_herds=tuple(sorted(table["herd"].unique())),
            n_training_animals=int(y.size),
            cv_metrics={k: float(v) for k, v in metrics(y, oof).as_row().items()},
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    # ---- herd calibration ---------------------------------------------------
    def fit_herd_correction(self, raw: np.ndarray, weight: np.ndarray) -> HerdCorrection:
        """The one way a herd correction is fitted, for the CLI and the API:
        at this model's interval level, never narrower than its interval, and
        tagged with this model's id."""
        return fit_correction(raw, weight, self.alpha, self.interval_half_width_kg, model_id=self.model_id)

    def calibrate_herd(self, herd: str, rows: pd.DataFrame) -> HerdCorrection:
        """Store a linear correction for a herd from its reference weighings.

        ``rows`` needs the model features and ``weight_kg`` (one row per
        animal; an ``animal_id`` column, if present, must not repeat). With 10
        or more animals both slope and intercept are refitted (transfer
        between herds changes both); with fewer, only the intercept, because a
        slope from a handful of animals is noise. A new calibration replaces
        the herd's previous one. Raises ValueError below
        ``MIN_CALIBRATION_ANIMALS`` (see ``fit_correction``).
        """
        if "animal_id" in rows.columns and rows["animal_id"].duplicated().any():
            dup = sorted(rows.loc[rows["animal_id"].duplicated(), "animal_id"].astype(str).unique())
            raise ValueError(f"reference animals must not repeat: {dup}")
        c = self.fit_herd_correction(self.raw_predict(rows), rows["weight_kg"].to_numpy(float))
        self.herd_corrections[herd] = c
        return c

    # ---- prediction ----------------------------------------------------------
    def raw_predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Model output before any herd correction."""
        missing = [f for f in self.features if f not in rows.columns]
        if missing:
            raise ModelInputError(f"missing features: {missing}")
        X = rows[list(self.features)].to_numpy(float)
        if not np.isfinite(X).all():
            raise ModelInputError("features contain NaN or infinite values")
        return self.estimator.predict(X)

    def predict_row(
        self, row: dict[str, float], herd: str | None = None, correction: HerdCorrection | None = None
    ) -> Prediction:
        return self.predict(pd.DataFrame([row]), herd, correction)[0]

    def resolve_correction(
        self, herd: str | None = None, correction: HerdCorrection | None = None
    ) -> tuple[HerdCorrection | None, list[str]]:
        """Which correction applies, and the reasons to flag the weight.

        An explicit ``correction`` (the API keeps one per farm) wins over one
        stored in the model under ``herd`` (CLI). A named herd without a
        correction, or a correction fitted for another model, is not applied
        and is reported instead of silently using the raw model.
        """
        if correction is None and herd:
            correction = self.herd_corrections.get(herd)
            if correction is None:
                return None, [uncalibrated_reason(herd)]
        if correction is not None and correction.model_id not in (None, self.model_id):
            return None, [STALE_CORRECTION]
        return correction, []

    def predict(
        self, rows: pd.DataFrame, herd: str | None = None, correction: HerdCorrection | None = None
    ) -> list[Prediction]:
        """Predict with a herd correction (see ``resolve_correction``)."""
        correction, herd_reasons = self.resolve_correction(herd, correction)
        if correction is None:
            corrected = self.raw_predict(rows)
            half_width: float | None = self.interval_half_width_kg
            interval_status, interval_method = INTERVAL_OK, MODEL_INTERVAL
        else:
            corrected = correction.apply(self.raw_predict(rows))
            half_width = correction.half_width_kg
            interval_status, interval_method = correction.interval_status, correction.interval_method
            if correction.interval_note:
                herd_reasons = herd_reasons + [correction.interval_note]
        lo, hi = self.volume_range
        tolerance = RANGE_TOLERANCE * (hi - lo)
        out: list[Prediction] = []
        for (_, row), weight in zip(rows.iterrows(), corrected):
            volume = float(row[PHYSICS_FEATURE])
            score = (volume - self.volume_median) / self.volume_iqr if self.volume_iqr else 0.0
            reasons = []
            if not (lo - tolerance <= volume <= hi + tolerance):
                reasons.append("body volume outside the training range")
            for name, minimum in MIN_POINTS.items():
                if name in row and row[name] < minimum:
                    reasons.append(f"too few points in {name.split('_')[0]} view")
            reasons += herd_reasons
            out.append(
                Prediction(
                    weight_kg=float(weight),
                    lower_kg=None if half_width is None else float(weight - half_width),
                    upper_kg=None if half_width is None else float(weight + half_width),
                    in_operating_range=not reasons,
                    size_score=float(score),
                    reason="; ".join(reasons) or None,
                    interval_status=interval_status,
                    interval_method=interval_method,
                )
            )
        return out

    # ---- persistence -----------------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "WeightModel":
        model = joblib.load(path)
        if not isinstance(model, WeightModel):
            raise TypeError(f"{path} does not contain a WeightModel")
        return model

    def card(self) -> dict[str, object]:
        """Human-readable description of what this model was trained on."""
        return {
            "package_version": self.package_version,
            "created_utc": self.created_utc,
            "training_herds": list(self.training_herds),
            "n_training_animals": self.n_training_animals,
            "weight_range_kg": list(self.weight_range),
            "trunk_volume_range_m3": list(self.volume_range),
            "model_id": self.model_id,
            "interval": f"{int((1 - self.alpha) * 100)}% conformal, ±{self.interval_half_width_kg:.1f} kg",
            "interval_method": MODEL_INTERVAL,
            "cross_validated": {k: round(v, 2) for k, v in self.cv_metrics.items()},
            "herd_corrections": {h: c.to_dict() for h, c in self.herd_corrections.items()},
        }
