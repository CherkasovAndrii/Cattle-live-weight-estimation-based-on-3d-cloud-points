"""E03: can a new farm weigh fewer reference animals if it picks them well?

The deployed model of one herd is moved to the other. The target herd is split
at random into a candidate pool (weights hidden) and an independent test set.
A strategy picks k animals from the pool using only what the farm knows before
weighing (the model's prediction and the trunk volume); only their weights are
opened, a correction is fitted and scored on the test set. Repeated over many
random pool/test splits; every strategy sees the same splits, so differences
are paired. The repetitions reuse the same ~100 animals: their spread says how
much the choice of animals matters in these herds, not how farms differ.

    python -m cattle3d.research.reference_selection
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cattle3d.evaluation.experiments import oof_predictions
from cattle3d.evaluation.stats import metrics
from cattle3d.io.datasets import HERD_A, HERD_B
from cattle3d.modeling.calibration import fit_correction
from cattle3d.modeling.models import PHYSICS_FEATURE, VOLUME_FEATURES, deployable_model
from cattle3d.modeling.weight_model import WeightModel
from cattle3d.research.common import EXPERIMENTS, FEATURES, load_table, md_table, write_manifest

KS = (3, 5, 7, 10, 15, 20, 30)
POOL_SHARE = 0.6
MARGIN_MAPE = 1.0  # as H3b: within-herd MAPE + 1 point, fixed before the run


def _quantile_pick(score: np.ndarray, k: int) -> np.ndarray:
    """k animals at evenly spaced quantiles of a score (both ends included)."""
    order = np.argsort(score)
    return order[np.unique(np.round(np.linspace(0, score.size - 1, k)).astype(int))]


def _extremes(score: np.ndarray, k: int) -> np.ndarray:
    order = np.argsort(score)
    return np.concatenate([order[: k // 2], order[score.size - (k - k // 2):]])


def _farthest_point(x: np.ndarray, k: int) -> np.ndarray:
    """Greedy max-min spread in standardised (prediction, volume) space,
    starting from the animal closest to the centre."""
    z = (x - x.mean(0)) / x.std(0)
    chosen = [int(np.argmin((z**2).sum(1)))]
    dist = ((z - z[chosen[0]]) ** 2).sum(1)
    while len(chosen) < k:
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, ((z - z[nxt]) ** 2).sum(1))
    return np.array(chosen)


STRATEGIES = {
    "random": None,  # handled with the split's own generator
    "prediction quantiles": lambda raw, vol, k: _quantile_pick(raw, k),
    "volume quantiles": lambda raw, vol, k: _quantile_pick(vol, k),
    "prediction extremes (D-optimal for a line)": lambda raw, vol, k: _extremes(raw, k),
    "farthest point": lambda raw, vol, k: _farthest_point(np.column_stack([raw, vol]), k),
}


def _correct(raw_ref, y_ref, raw_test, mode, floor):
    if mode == "deployed rule":
        c = fit_correction(raw_ref, y_ref, min_half_width_kg=floor)
        return c.apply(raw_test), c.half_width_kg
    if np.ptp(raw_ref) == 0:
        return raw_test + np.mean(y_ref - raw_ref), None
    s, b = np.polyfit(raw_ref, y_ref, 1)
    return s * raw_test + b, None


def run_direction(source: pd.DataFrame, target: pd.DataFrame, reps: int, seed: int) -> pd.DataFrame:
    model = WeightModel.fit(source)
    raw = model.raw_predict(target)
    vol = target[PHYSICS_FEATURE].to_numpy(float)
    y = target["weight_kg"].to_numpy(float)
    # The farm's own model on k weighed animals: a·volume + b fitted on the same k.
    rng = np.random.default_rng(seed)
    n_pool = int(round(POOL_SHARE * y.size))
    rows = []
    for rep in range(reps):
        perm = rng.permutation(y.size)
        pool, test = perm[:n_pool], perm[n_pool:]
        for k in KS:
            picks = {"random": rng.choice(n_pool, k, replace=False)}
            for name, pick in STRATEGIES.items():
                if pick is not None:
                    picks[name] = pick(raw[pool], vol[pool], k)
            for name, idx in picks.items():
                ref = pool[idx]
                for mode in ("deployed rule", "slope + intercept"):
                    pred, hw = _correct(raw[ref], y[ref], raw[test], mode, model.interval_half_width_kg)
                    err = pred - y[test]
                    rows.append({"rep": rep, "k": k, "strategy": name, "correction": mode,
                                 "mae": np.abs(err).mean(), "mape": (np.abs(err) / y[test]).mean() * 100,
                                 "covered": np.nan if hw is None else float((np.abs(err) <= hw).mean()),
                                 "half_width": np.nan if hw is None else hw})
                if np.ptp(vol[ref]) > 0:
                    a, b = np.polyfit(vol[ref], y[ref], 1)
                    err = a * vol[test] + b - y[test]
                    rows.append({"rep": rep, "k": k, "strategy": name, "correction": "local a·volume + b (no transfer)",
                                 "mae": np.abs(err).mean(), "mape": (np.abs(err) / y[test]).mean() * 100,
                                 "covered": np.nan, "half_width": np.nan})
    return pd.DataFrame(rows)


def _fmt(column: str, value: object) -> object:
    if not isinstance(value, float):
        return value
    if column in ("share within margin", "coverage", "no interval"):
        return "—" if np.isnan(value) else f"{value:.2f}"
    return f"{value:.1f}"


def summarise(runs: pd.DataFrame, within_mape: float) -> pd.DataFrame:
    base = runs[runs["strategy"] == "random"].set_index(["rep", "k", "correction"])["mae"]
    out = []
    for (k, strategy, correction), g in runs.groupby(["k", "strategy", "correction"], sort=True):
        paired = g.set_index(["rep", "k", "correction"])["mae"] - base.reindex(g.set_index(["rep", "k", "correction"]).index)
        lo, hi = np.percentile(paired, [2.5, 97.5])
        out.append({
            "k": k, "strategy": strategy, "correction": correction,
            "MAE median": g["mae"].median(), "MAE p95 over splits": np.percentile(g["mae"], 95),
            "ΔMAE vs random (mean)": paired.mean(), "ΔMAE range": f"[{lo:+.1f}, {hi:+.1f}]",
            "share within margin": float((g["mape"] <= within_mape + MARGIN_MAPE).mean()),
            "coverage": g["covered"].mean(), "no interval": float(g["half_width"].isna().mean()),
        })
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", default=FEATURES, type=Path)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--out", default=EXPERIMENTS / "reference_selection", type=Path)
    args = ap.parse_args(argv)
    table = load_table(args.features)
    herds = {h: table[table["herd"] == h].reset_index(drop=True) for h in (HERD_A, HERD_B)}
    args.out.mkdir(parents=True, exist_ok=True)

    report = ["# E03: choosing the reference animals of a new farm", "",
              "Generated by `python -m cattle3d.research.reference_selection`. Exploratory. "
              f"{args.reps} random pool/test splits per direction (pool {POOL_SHARE:.0%} of the target herd, "
              "weights hidden until chosen). 'Deployed rule' is `fit_correction` (intercept only below 5 animals; "
              "from 5 a slope too when it predicts the reference animals better leave-one-out; no interval below 9); 'slope + intercept' always fits both. Margin: target within-herd MAPE + "
              f"{MARGIN_MAPE:g} point, as H3b. ΔMAE is strategy minus random on the same split (negative = better); "
              "its range is the 2.5–97.5 percentile over splits. The test set holds only ~40 % of the target herd, so "
              "per-split MAPE is noisier than in H3b (scored on all other animals) and the share within margin is "
              "lower for every strategy: compare strategies by the paired ΔMAE, not by that share.", ""]
    for s, t in ((HERD_A, HERD_B), (HERD_B, HERD_A)):
        y = herds[t]["weight_kg"].to_numpy(float)
        within = oof_predictions(deployable_model, herds[t][list(VOLUME_FEATURES)].to_numpy(float), y).mean(0)
        within_mape = metrics(y, within).mape
        runs = run_direction(herds[s], herds[t], args.reps, seed=0)
        runs.to_csv(args.out / f"runs_{s}_to_{t}.csv", index=False)
        summary = summarise(runs, within_mape)
        summary.to_csv(args.out / f"summary_{s}_to_{t}.csv", index=False)
        shown = summary[summary["k"].isin((3, 5, 7, 10, 20))]
        rows = [{c: _fmt(c, v) for c, v in r.items()} for r in shown.to_dict("records")]
        report += [f"## {s} → {t} (target within-herd MAPE {within_mape:.2f} %)", "", md_table(rows), ""]
    (args.out / "report.md").write_text("\n".join(report))
    write_manifest(args.out, "reference_selection", {"reps": args.reps, "ks": KS, "pool_share": POOL_SHARE,
                                                     "margin_mape": MARGIN_MAPE, "features": str(args.features),
                                                     "strategies": list(STRATEGIES)})
    print("\n".join(report))


if __name__ == "__main__":
    main()
