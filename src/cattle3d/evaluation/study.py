"""The full study on the two public herds: H1, H3a-d and H4.

Owns: which experiments are run, on which feature sets, and what is
collected from each. Returns plain data; rendering is in ``report``.
Must not read files or draw.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold

from cattle3d.evaluation.experiments import (
    conformal_coverage,
    conformal_quantile,
    draw_reference,
    fit_predict,
    oof_predictions,
    recalibration_curve,
    require_one_row_per_animal,
)
from cattle3d.evaluation.stats import (
    Interval,
    PairedComparison,
    bootstrap_ci,
    holm,
    metrics,
    paired_comparison,
)
from cattle3d.io.datasets import COMMON_MANUAL, HERD_A, HERD_B
from cattle3d.modeling.models import (
    VOLUME_FEATURES,
    ModelFactory,
    deployable_model,
    lgbm_model,
    physics_on,
    robust_linear_model,
)

HERD_NAMES = {HERD_A: "CowDatabase2 (Black Angus)", HERD_B: "CowDatabase (Hereford)"}
MANUAL_COLUMNS = tuple(f"manual_{m}" for m in COMMON_MANUAL)
# Pre-registered margin for H3b: recalibrated transfer is "as good" as
# within-herd CV when its MAPE is at most this many points higher.
H3B_MARGIN_MAPE = 1.0
RECAL_KS = (5, 10, 20, 30)
# H4 on the deployed procedure: reference-set sizes, draws per size, and the
# seeds of the external within-herd CV (each fold trains its own WeightModel).
DEPLOYED_KS = (5, 8, 9, 10, 20, 30)
DEPLOYED_DRAWS = 500
DEPLOYED_CV_SEEDS = (0, 1, 2)


ENSEMBLE = "3-D ensemble (deployable)"
MANUAL = "manual measurements (robust linear)"
PHYSICS = "physics: a·volume + b"
LINEAR = "3-D robust linear"


def _physics(seed: int = 0):
    return physics_on(VOLUME_FEATURES)


MODELS: dict[str, tuple[ModelFactory, tuple[str, ...]]] = {
    "predict-mean": (lambda s: DummyRegressor(), VOLUME_FEATURES),
    MANUAL: (robust_linear_model, MANUAL_COLUMNS),
    PHYSICS: (_physics, VOLUME_FEATURES),
    LINEAR: (robust_linear_model, VOLUME_FEATURES),
    "3-D LightGBM (nested tuning)": (lgbm_model, VOLUME_FEATURES),
    ENSEMBLE: (deployable_model, VOLUME_FEATURES),
}


@dataclass
class HerdResult:
    herd: str
    n: int
    weight_kg: np.ndarray
    animal_ids: list[str]
    oof: dict[str, np.ndarray]  # seed-averaged OOF prediction per model
    seed_mae_mean: dict[str, float]  # mean over seeds of each seed's MAE (one deployed fit is one seed)
    seed_mae_sd: dict[str, float]
    mae_ci: dict[str, Interval]
    h1: dict[str, PairedComparison]
    conformal: tuple[float, float, float, float]


@dataclass
class TransferResult:
    source: str
    target: str
    zero_shot: dict[str, np.ndarray]
    bias_ci: dict[str, Interval]
    physics_vs_ensemble: PairedComparison
    recalibration: list
    within_target_mape: float
    recalibrated_conformal: tuple[float, float, float, float]


@dataclass(frozen=True)
class DeployedInterval:
    """Coverage of the interval the deployed system shows (T02).

    Within a herd: an external CV in which every training fold fits its own
    WeightModel (and so its own conformal width) and the held-out fold is
    scored. After transfer: the WeightModel trained on the source herd,
    calibrated with ``fit_correction`` on k random target animals exactly as
    the API does (rule by k, LOO residuals, never narrower than the model
    interval), scored on the other target animals. Spreads are 2.5-97.5
    percentiles over folds or draws.
    """

    setting: str
    k: int | None  # reference animals (None: within herd / no calibration)
    groups: int  # folds or draws
    n_test: float  # mean animals scored per group
    coverage: float | None  # mean over groups that had an interval
    coverage_low: float | None
    coverage_high: float | None
    half_width: float | None  # mean half-width in kg (full width is twice this)
    half_width_low: float | None
    half_width_high: float | None
    share_unavailable: float  # groups without an interval (too few reference animals)
    mae: float  # of the shown weight, mean over groups
    method: str


@dataclass
class StudyResult:
    herds: dict[str, HerdResult]
    transfers: list[TransferResult]
    pooled: dict[str, dict[str, float]]
    h1_holm: dict[str, float] = field(default_factory=dict)
    h3_holm: dict[str, float] = field(default_factory=dict)
    deployed_intervals: list[DeployedInterval] = field(default_factory=list)


def _xy(df: pd.DataFrame, cols: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    return df[list(cols)].to_numpy(float), df["weight_kg"].to_numpy(float)


def within_herd(df: pd.DataFrame, herd: str, seeds: tuple[int, ...]) -> HerdResult:
    y = df["weight_kg"].to_numpy(float)
    oof, mean, sd, ci = {}, {}, {}, {}
    for name, (factory, cols) in MODELS.items():
        X, _ = _xy(df, cols)
        per_seed = oof_predictions(factory, X, y, seeds=seeds)
        oof[name] = per_seed.mean(axis=0)
        seed_maes = [np.abs(p - y).mean() for p in per_seed]
        mean[name] = float(np.mean(seed_maes))
        sd[name] = float(np.std(seed_maes, ddof=1)) if len(seeds) > 1 else 0.0
        ci[name] = bootstrap_ci(np.abs(oof[name] - y))
    h1 = {
        "ensemble vs manual": paired_comparison(y, oof[ENSEMBLE], oof[MANUAL]),
        "physics vs manual": paired_comparison(y, oof[PHYSICS], oof[MANUAL]),
        "ensemble vs physics": paired_comparison(y, oof[ENSEMBLE], oof[PHYSICS]),
    }
    return HerdResult(
        herd=herd, n=int(y.size), weight_kg=y, animal_ids=df["animal_id"].astype(str).tolist(),
        oof=oof, seed_mae_mean=mean, seed_mae_sd=sd, mae_ci=ci, h1=h1,
        conformal=conformal_coverage(oof[ENSEMBLE], y, alpha=0.1, calib_size=30),
    )


def transfer(source: pd.DataFrame, target: pd.DataFrame, target_within: HerdResult) -> TransferResult:
    Xs, ys = _xy(source, VOLUME_FEATURES)
    Xt, yt = _xy(target, VOLUME_FEATURES)
    zero = {
        name: fit_predict(MODELS[name][0], Xs, ys, Xt) for name in (PHYSICS, LINEAR, ENSEMBLE)
    }
    bias = {name: bootstrap_ci(pred - yt) for name, pred in zero.items()}
    within_mape = metrics(yt, target_within.oof[ENSEMBLE]).mape

    # Recalibrated transfer conformal check: calibrate offset and interval on
    # 20 target animals, measure coverage on the rest.
    rng = np.random.default_rng(0)
    covs, widths = [], []
    for _ in range(500):
        ref, rest = draw_reference(rng, yt.size, 20)
        corrected = zero[ENSEMBLE] + (yt[ref] - zero[ENSEMBLE][ref]).mean()
        res = np.abs(corrected - yt)
        q = conformal_quantile(res[ref], alpha=0.1)
        covs.append((res[rest] <= q).mean())
        widths.append(q)
    lo, hi = np.percentile(covs, [2.5, 97.5])
    return TransferResult(
        source=str(source["herd"].iloc[0]),
        target=str(target["herd"].iloc[0]),
        zero_shot=zero,
        bias_ci=bias,
        physics_vs_ensemble=paired_comparison(yt, zero[PHYSICS], zero[ENSEMBLE]),
        recalibration=recalibration_curve(
            zero[ENSEMBLE], yt, RECAL_KS, mape_threshold=within_mape + H3B_MARGIN_MAPE
        ),
        within_target_mape=within_mape,
        recalibrated_conformal=(float(np.mean(covs)), float(lo), float(hi), float(np.mean(widths))),
    )


def _spread(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(np.mean(values)), float(lo), float(hi)


def _deployed(setting: str, k: int | None, n_test: list[int], covs: list[float], widths: list[float],
              unavailable: int, maes: list[float], method: str) -> DeployedInterval:
    groups = len(maes)
    return DeployedInterval(setting, k, groups, float(np.mean(n_test)), *_spread(covs), *_spread(widths),
                            unavailable / groups, float(np.mean(maes)), method)


def deployed_within_herd(df: pd.DataFrame, herd: str, seeds: tuple[int, ...] = DEPLOYED_CV_SEEDS) -> DeployedInterval:
    """External CV of the deployed model and its interval: no residual of a
    scored animal is ever used to set the width it is scored with."""
    from cattle3d.modeling.weight_model import WeightModel

    y = df["weight_kg"].to_numpy(float)
    n_test, covs, widths, maes = [], [], [], []
    for seed in seeds:
        for train, test in KFold(5, shuffle=True, random_state=seed).split(df):
            model = WeightModel.fit(df.iloc[train].reset_index(drop=True), seed=seed)
            pred = model.raw_predict(df.iloc[test])
            err = np.abs(pred - y[test])
            n_test.append(test.size)
            covs.append(float((err <= model.interval_half_width_kg).mean()))
            widths.append(model.interval_half_width_kg)
            maes.append(float(err.mean()))
    return _deployed(f"within {HERD_NAMES[herd]}", None, n_test, covs, widths, 0, maes,
                     "external 5-fold CV; WeightModel.fit on each training fold")


def deployed_transfer(
    source: pd.DataFrame, target: pd.DataFrame, ks: tuple[int, ...] = DEPLOYED_KS, draws: int = DEPLOYED_DRAWS,
) -> list[DeployedInterval]:
    """The source-herd WeightModel on the target herd, before and after the
    herd calibration the API does, with its interval."""
    from cattle3d.modeling.weight_model import WeightModel

    name = f"{source['herd'].iloc[0]} -> {target['herd'].iloc[0]}"
    model = WeightModel.fit(source)
    raw = model.raw_predict(target)
    y = target["weight_kg"].to_numpy(float)
    err = np.abs(raw - y)
    hw = model.interval_half_width_kg
    out = [_deployed(f"{name}, not calibrated", 0, [y.size], [float((err <= hw).mean())], [hw], 0,
                     [float(err.mean())], "model interval only")]
    rng = np.random.default_rng(0)
    for k in ks:
        n_test, covs, widths, maes, unavailable, methods = [], [], [], [], 0, set()
        for _ in range(draws):
            ref, rest = draw_reference(rng, y.size, k)
            c = model.fit_herd_correction(raw[ref], y[ref])
            methods.add(c.method)
            e = np.abs(c.apply(raw[rest]) - y[rest])
            n_test.append(rest.size)
            maes.append(float(e.mean()))
            if c.half_width_kg is None:
                unavailable += 1
            else:
                covs.append(float((e <= c.half_width_kg).mean()))
                widths.append(c.half_width_kg)
        out.append(_deployed(f"{name}, k = {k}", k, n_test, covs, widths, unavailable, maes,
                             "calibrated: " + " / ".join(sorted(methods))))
    return out


def pooled(table: pd.DataFrame, seeds: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """Grouped CV on both herds together, scored per herd (H3d)."""
    X, y = _xy(table, VOLUME_FEATURES)
    pred = oof_predictions(deployable_model, X, y, seeds=seeds).mean(axis=0)
    out = {}
    for herd in table["herd"].unique():
        mask = (table["herd"] == herd).to_numpy()
        out[herd] = metrics(y[mask], pred[mask]).as_row()
    out["both"] = metrics(y, pred).as_row()
    return out


def run_study(
    table: pd.DataFrame, seeds: tuple[int, ...] = (0, 1, 2, 3, 4), deployed: bool = True
) -> StudyResult:
    require_one_row_per_animal(table)
    rows = {herd: table[table["herd"] == herd].reset_index(drop=True) for herd in (HERD_A, HERD_B)}
    herds = {herd: within_herd(df, herd, seeds) for herd, df in rows.items()}
    a, b = rows[HERD_A], rows[HERD_B]
    transfers = [transfer(a, b, herds[HERD_B]), transfer(b, a, herds[HERD_A])]

    h1_p = {f"{h}: {k}": v.wilcoxon_p for h, r in herds.items() for k, v in r.h1.items()}
    h3_p = {f"{t.source}->{t.target}: physics vs ensemble": t.physics_vs_ensemble.wilcoxon_p for t in transfers}
    intervals: list[DeployedInterval] = []
    if deployed:
        intervals = [deployed_within_herd(df, herd) for herd, df in rows.items()]
        intervals += deployed_transfer(a, b) + deployed_transfer(b, a)
    return StudyResult(herds, transfers, pooled(table, seeds), holm(h1_p), holm(h3_p), intervals)
