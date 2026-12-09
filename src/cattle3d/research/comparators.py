"""Three checks of what the main claims depend on (handoff 5.3-5.4 and E02).

1. The manual comparator (Hereford): the study's manual model uses four tape
   measurements. With all nine, and with the one impossible value (row 31,
   oblique body length 452 cm; next largest 172) set to missing and imputed
   inside each training fold, the manual model is much better. Is the 3-D
   ensemble still better than tape?
2. Regressor in transfer: the robust linear model (Huber) against the deployed
   ensemble when the model moves to the other herd, before and after the herd
   calibration the API does, on the same random reference sets.
3. A within-herd shift: Hereford was recorded on two days (15 Aug: 43 animals,
   16 Aug: 58, heavier on average). Train on one day, score the other; the
   null is random splits of the same sizes. Day, composition and the station
   calibration change together, so this is a joint stress test.

    python -m cattle3d.research.comparators --cowdb1 ../CowDatabase
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cattle3d.evaluation.experiments import draw_reference, fit_predict, oof_predictions
from cattle3d.evaluation.stats import bootstrap_ci, holm, paired_comparison
from cattle3d.io.datasets import HERD_A, HERD_B
from cattle3d.modeling.calibration import fit_correction
from cattle3d.modeling.models import VOLUME_FEATURES, deployable_model, physics_on, robust_linear_model
from cattle3d.research.common import EXPERIMENTS, FEATURES, load_table, md_table, write_manifest
from cattle3d.research.join_days import row_dates

MANUAL_4 = ("withers_height", "hip_height", "chest_width", "heart_girth")
MANUAL_9 = ("withers_height", "hip_height", "chest_depth", "chest_width", "ilium_width", "hip_joint_width",
            "oblique_body_length", "hip_length", "heart_girth")
IMPOSSIBLE = {"oblique_body_length": 300.0}  # cm; larger values are typos, set to missing
KS = (0, 5, 10, 20, 30)


def manual_model(seed: int = 0):
    """The study's manual model with a median imputer in front (fit on the training fold)."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         HuberRegressor(epsilon=1.5, alpha=1.0, max_iter=2000))


def _ci(i) -> str:
    return f"{i.estimate:+.2f} [{i.low:+.2f}, {i.high:+.2f}]"


def manual_comparator(df: pd.DataFrame, seeds: tuple[int, ...]) -> list[dict]:
    y = df["weight_kg"].to_numpy(float)
    X3d = df[list(VOLUME_FEATURES)].to_numpy(float)
    ens = oof_predictions(deployable_model, X3d, y, seeds=seeds).mean(0)
    hub = oof_predictions(robust_linear_model, X3d, y, seeds=seeds).mean(0)
    m9 = df[[f"manual_{c}" for c in MANUAL_9]].copy()
    cleaned = m9.copy()
    for col, limit in IMPOSSIBLE.items():
        cleaned.loc[cleaned[f"manual_{col}"] > limit, f"manual_{col}"] = np.nan
    variants = {
        "4 measurements (study)": df[[f"manual_{c}" for c in MANUAL_4]],
        "9 measurements, as published": m9,
        "9 measurements, impossible value missing": cleaned,
    }
    keep74 = (df["animal_id"].astype(str) != "74").to_numpy()
    rows = []
    for name, X in variants.items():
        man = oof_predictions(manual_model, X.to_numpy(float), y, seeds=seeds).mean(0)
        vs_ens, vs_hub = paired_comparison(y, ens, man), paired_comparison(y, hub, man)
        no74 = paired_comparison(y[keep74], ens[keep74], man[keep74])
        rows.append({"manual model": name, "MAE manual": f"{np.abs(man - y).mean():.2f}",
                     "ΔMAE manual − ensemble": _ci(vs_ens.mae_difference), "p (ens)": f"{vs_ens.wilcoxon_p:.3f}",
                     "ΔMAE manual − 3-D Huber": _ci(vs_hub.mae_difference), "p (Huber)": f"{vs_hub.wilcoxon_p:.3f}",
                     "ΔMAE vs ensemble without row 74": _ci(no74.mae_difference)})
    rows.append({"manual model": "(3-D, same seeds)", "MAE manual": f"ens {np.abs(ens - y).mean():.2f} / Huber "
                 f"{np.abs(hub - y).mean():.2f}", "ΔMAE manual − ensemble": "", "p (ens)": "",
                 "ΔMAE manual − 3-D Huber": "", "p (Huber)": "", "ΔMAE vs ensemble without row 74": ""})
    return rows


def transfer_regressors(source: pd.DataFrame, target: pd.DataFrame, draws: int) -> tuple[list[dict], dict]:
    Xs, ys = source[list(VOLUME_FEATURES)].to_numpy(float), source["weight_kg"].to_numpy(float)
    Xt, yt = target[list(VOLUME_FEATURES)].to_numpy(float), target["weight_kg"].to_numpy(float)
    raw = {"Huber": fit_predict(robust_linear_model, Xs, ys, Xt), "ensemble": fit_predict(deployable_model, Xs, ys, Xt)}
    overlap = (yt >= ys.min()) & (yt <= ys.max())
    rng = np.random.default_rng(0)
    rows, pvals = [], {}
    name = f"{source['herd'].iloc[0]} → {target['herd'].iloc[0]}"
    for k in KS:
        if k == 0:
            err = {m: np.abs(p - yt) for m, p in raw.items()}
            d = bootstrap_ci(err["ensemble"] - err["Huber"])
            row = {"direction": name, "k": 0, "MAE Huber": f"{err['Huber'].mean():.1f}",
                   "MAE ensemble": f"{err['ensemble'].mean():.1f}", "ΔMAE ens − Huber": _ci(d),
                   "share of draws Huber better": "—",
                   "overlap only (n)": f"{err['Huber'][overlap].mean():.1f} / {err['ensemble'][overlap].mean():.1f} "
                                       f"({int(overlap.sum())})"}
            pvals[f"{name} k=0"] = paired_comparison(yt, raw["Huber"], raw["ensemble"]).wilcoxon_p
            rows.append(row)
            continue
        maes = {"Huber": [], "ensemble": []}
        for _ in range(draws):
            ref, rest = draw_reference(rng, yt.size, k)
            for m, p in raw.items():
                c = fit_correction(p[ref], yt[ref])
                maes[m].append(float(np.abs(c.apply(p[rest]) - yt[rest]).mean()))
        diff = np.array(maes["ensemble"]) - np.array(maes["Huber"])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"direction": name, "k": k, "MAE Huber": f"{np.mean(maes['Huber']):.1f}",
                     "MAE ensemble": f"{np.mean(maes['ensemble']):.1f}",
                     "ΔMAE ens − Huber": f"{diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] (draws)",
                     "share of draws Huber better": f"{(diff > 0).mean():.2f}", "overlap only (n)": "—"})
    return rows, pvals


def day_split(df: pd.DataFrame, dates: pd.Series, null_splits: int) -> tuple[list[dict], list[dict]]:
    y = df["weight_kg"].to_numpy(float)
    X = df[list(VOLUME_FEATURES)].to_numpy(float)
    day = dates.reindex(df["animal_id"].astype(int)).to_numpy()
    days = sorted(set(day))
    models = {"physics a·V + b": lambda s: physics_on(VOLUME_FEATURES), "Huber": robust_linear_model,
              "ensemble": deployable_model}
    rows = []
    for a, b in ((days[0], days[1]), (days[1], days[0])):
        tr, te = day == a, day == b
        inside = (y[te] >= y[tr].min()) & (y[te] <= y[tr].max())
        for name, factory in models.items():
            p = fit_predict(factory, X[tr], y[tr], X[te])
            err = p - y[te]
            rows.append({"train → test": f"{a} ({tr.sum()}) → {b} ({te.sum()})", "model": name,
                         "MAE": f"{np.abs(err).mean():.1f}", "bias (pred − weight)": f"{err.mean():+.1f}",
                         "MAE inside train weight range (n)": f"{np.abs(err[inside]).mean():.1f} ({int(inside.sum())})"})
    # Null: random splits of the same sizes, Huber (fast, deterministic).
    rng = np.random.default_rng(0)
    n_a = int((day == days[0]).sum())
    null = {"bias": [], "mae": []}
    for _ in range(null_splits):
        perm = rng.permutation(y.size)
        tr, te = perm[:n_a], perm[n_a:]
        err = fit_predict(robust_linear_model, X[tr], y[tr], X[te]) - y[te]
        null["bias"].append(err.mean())
        null["mae"].append(np.abs(err).mean())
    real = fit_predict(robust_linear_model, X[day == days[0]], y[day == days[0]], X[day == days[1]]) - y[day == days[1]]
    nulls = [{"statistic": "Huber, day 1 → day 2", "real": f"{real.mean():+.1f} bias / {np.abs(real).mean():.1f} MAE",
              "random splits of the same sizes: bias 2.5–97.5 %": "[{:+.1f}, {:+.1f}]".format(*np.percentile(null["bias"], [2.5, 97.5])),
              "MAE 2.5–97.5 %": "[{:.1f}, {:.1f}]".format(*np.percentile(null["mae"], [2.5, 97.5])),
              "share of random |bias| ≥ real": f"{np.mean(np.abs(null['bias']) >= abs(real.mean())):.3f}"}]
    return rows, nulls


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", default=FEATURES, type=Path)
    ap.add_argument("--cowdb1", type=Path, help="CowDatabase checkout, for the capture dates (part 3)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--null-splits", type=int, default=500)
    ap.add_argument("--out", default=EXPERIMENTS / "comparators", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(range(args.seeds))
    table = load_table(args.features)
    herds = {h: table[table["herd"] == h].reset_index(drop=True) for h in (HERD_A, HERD_B)}

    report = ["# What the main claims depend on", "",
              "Generated by `python -m cattle3d.research.comparators`. Exploratory: these animals were already used "
              "to choose features and models. Paired bootstrap over animals (10,000), Wilcoxon p unadjusted unless "
              "stated.", "",
              "## 1. Manual comparator, CowDatabase (Hereford)", "",
              "ΔMAE = MAE(manual) − MAE(3-D); positive means 3-D is better.", "",
              md_table(manual_comparator(herds[HERD_B], seeds)), "",
              "## 2. Huber versus the deployed ensemble in transfer", "",
              "k = 0: no target data (bootstrap CI over animals). k > 0: the API's correction (`fit_correction`) "
              f"fitted on the same k random target animals for both models, {args.draws} draws; the range is over "
              "draws. 'Overlap only': target animals inside the source herd's weight range (Huber / ensemble MAE).", ""]
    rows, pvals = [], {}
    for s, t in ((HERD_A, HERD_B), (HERD_B, HERD_A)):
        r, p = transfer_regressors(herds[s], herds[t], args.draws)
        rows += r
        pvals.update(p)
    report += [md_table(rows), "", "Holm over the two zero-shot comparisons: "
               + "; ".join(f"{k}: {v:.2e}" for k, v in holm(pvals).items()) + ".", ""]
    if args.cowdb1:
        day_rows, nulls = day_split(herds[HERD_B], row_dates(args.cowdb1), args.null_splits)
        report += ["## 3. Hereford by capture day", "", md_table(day_rows), "", md_table(nulls), ""]
    else:
        report += ["## 3. Hereford by capture day", "", "Skipped: give --cowdb1 for the capture dates.", ""]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(report))
    write_manifest(args.out, "comparators", {"seeds": seeds, "draws": args.draws, "null_splits": args.null_splits,
                                             "impossible_values": IMPOSSIBLE, "ks": KS},
                   {"cowdb1": args.cowdb1})
    print("\n".join(report))


if __name__ == "__main__":
    main()
