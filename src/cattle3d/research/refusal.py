"""E05: when to withhold a weight. Risk against coverage within a herd and in transfer.

A refusal rule ranks scans by a score and withholds the worst share. It is
worth having only if the scans it withholds really are the badly predicted
ones: the mean error of the scans that keep a weight must fall faster than
when the same share is withheld at random (which leaves the error unchanged
on average). The oracle, which withholds by the true error, is the floor.

Scores, all computed without the animal's weight (fold-internal where they
need training data):

- members: spread (SD) of the three ensemble members' predictions;
- novelty: Mahalanobis distance from the training animals in the standardised
  principal components that keep 95 % of the feature variance;
- volume: distance of the trunk volume from the training median, in IQRs;
- border: largest share of animal pixels on the frame edge over the 3 views;
- lr: disagreement of the left and right silhouette areas;
- app rule: the API's flag today (volume outside the training range or too
  few points), a yes/no rule, reported as a share and the error on each side.

    python -m cattle3d.research.refusal
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from cattle3d.evaluation.experiments import draw_reference
from cattle3d.io.datasets import HERD_A, HERD_B
from cattle3d.modeling.calibration import fit_correction
from cattle3d.modeling.models import PHYSICS_FEATURE, VOLUME_FEATURES, deployable_model
from cattle3d.modeling.weight_model import MIN_POINTS, RANGE_TOLERANCE
from cattle3d.research.common import EXPERIMENTS, FEATURES, load_table, md_table, write_manifest

NAMES = {HERD_A: "Angus", HERD_B: "Hereford"}
SCORES = ("members", "novelty", "volume", "border", "lr")
COVERAGES = (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5)
REPORT_COVERAGES = (0.95, 0.9, 0.8)
TRANSFER_K = 20


def _fold_scores(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Fit the deployable ensemble on the training animals; prediction and the
    model-side scores of the test animals."""
    model = deployable_model(seed).fit(Xtr, ytr)
    members = np.array([m.predict(Xte) for m in model.members_])
    scaler = StandardScaler().fit(Xtr)
    pca = PCA(n_components=0.95, svd_solver="full").fit(scaler.transform(Xtr))
    ztr, zte = pca.transform(scaler.transform(Xtr)), pca.transform(scaler.transform(Xte))
    sd = ztr.std(axis=0, ddof=1)
    vol = VOLUME_FEATURES.index(PHYSICS_FEATURE)
    q1, med, q3 = np.percentile(Xtr[:, vol], [25, 50, 75])
    lo, hi = Xtr[:, vol].min(), Xtr[:, vol].max()
    tol = RANGE_TOLERANCE * (hi - lo)
    return {
        "pred": members.mean(axis=0),
        "members": members.std(axis=0),
        "novelty": np.sqrt(((zte / sd) ** 2).sum(axis=1)),
        "volume": np.abs(Xte[:, vol] - med) / (q3 - q1),
        "app_volume_flag": ((Xte[:, vol] < lo - tol) | (Xte[:, vol] > hi + tol)).astype(float),
    }


def _quality(df: pd.DataFrame) -> dict[str, np.ndarray]:
    border = df[["top_border_fraction", "left_border_fraction", "right_border_fraction"]].max(axis=1)
    points = np.zeros(len(df), bool)
    for name, minimum in MIN_POINTS.items():
        points |= (df[name] < minimum).to_numpy()
    return {"border": border.to_numpy(float), "lr": df["lr_side_area_disagreement"].to_numpy(float),
            "app_points_flag": points.astype(float)}


def within(df: pd.DataFrame, seeds: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Seed-averaged out-of-fold prediction and scores (same KFold as the study)."""
    X, y = df[list(VOLUME_FEATURES)].to_numpy(float), df["weight_kg"].to_numpy(float)
    acc: dict[str, np.ndarray] = {}
    for seed in seeds:
        for train, test in KFold(5, shuffle=True, random_state=seed).split(X):
            for key, value in _fold_scores(X[train], y[train], X[test], seed).items():
                acc.setdefault(key, np.zeros(y.size))[test] += value / len(seeds)
    out = {**acc, **_quality(df), "y": y}
    out["app"] = np.maximum(out.pop("app_volume_flag") > 0.5, out.pop("app_points_flag")).astype(float)
    return out


def risk_at(err: np.ndarray, score: np.ndarray, coverage: float) -> float:
    """Mean error of the scans that keep a weight when the highest-scoring
    share 1 - coverage is withheld (ties broken by position, deterministic)."""
    keep = max(1, int(round(coverage * err.size)))
    order = np.argsort(score, kind="stable")
    return float(err[order[:keep]].mean())


def gain_ci(err: np.ndarray, score: np.ndarray, coverage: float, n_boot: int = 2000, seed: int = 0):
    """MAE(all) - MAE(kept), bootstrap over animals. Random withholding has
    expected gain 0."""
    rng = np.random.default_rng(seed)
    point = err.mean() - risk_at(err, score, coverage)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, err.size, err.size)
        boots.append(err[i].mean() - risk_at(err[i], score[i], coverage))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def curve_rows(setting: str, err: np.ndarray, scores: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for name, score in {**{s: scores[s] for s in SCORES}, "oracle": err}.items():
        for c in COVERAGES:
            rows.append({"setting": setting, "score": name, "coverage": c, "mae_kg": risk_at(err, score, c)})
    return rows


def summary_rows(setting: str, err: np.ndarray, scores: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for name in (*SCORES, "oracle"):
        score = err if name == "oracle" else scores[name]
        row = {"setting": setting, "score": name, "MAE all, kg": f"{err.mean():.1f}"}
        for c in REPORT_COVERAGES:
            g, lo, hi = gain_ci(err, score, c)
            row[f"gain at {int(c * 100)} % [95% CI]"] = f"{g:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        rho = pd.Series(score).corr(pd.Series(err), method="spearman")
        row["Spearman ρ(score, |error|)"] = f"{rho:+.2f}"
        rows.append(row)
    return rows


def app_rule_row(setting: str, err: np.ndarray, flag: np.ndarray) -> dict:
    f = flag > 0.5
    return {"setting": setting, "flagged": f"{int(f.sum())} of {f.size}",
            "MAE flagged, kg": f"{err[f].mean():.1f}" if f.any() else "–",
            "MAE not flagged, kg": f"{err[~f].mean():.1f}" if (~f).any() else "–"}


def transfer(source: pd.DataFrame, target: pd.DataFrame, draws: int, k: int = TRANSFER_K):
    """Source model on the target herd after the API correction on k random
    target animals; risk on the rest, averaged over draws."""
    Xs, ys = source[list(VOLUME_FEATURES)].to_numpy(float), source["weight_kg"].to_numpy(float)
    Xt, yt = target[list(VOLUME_FEATURES)].to_numpy(float), target["weight_kg"].to_numpy(float)
    sc = _fold_scores(Xs, ys, Xt, seed=0)
    q = _quality(target)
    scores = {**{s: sc[s] for s in ("members", "novelty", "volume")}, **{s: q[s] for s in ("border", "lr")}}
    flag = np.maximum(sc["app_volume_flag"], q["app_points_flag"])
    rng = np.random.default_rng(k)
    curves: dict[tuple[str, float], list[float]] = {}
    gains: dict[tuple[str, float], list[float]] = {}
    errs = []
    for _ in range(draws):
        ref, rest = draw_reference(rng, yt.size, k)
        corr = fit_correction(sc["pred"][ref], yt[ref])
        err = np.abs(corr.apply(sc["pred"][rest]) - yt[rest])
        errs.append(err.mean())
        for name, score in {**{s: scores[s][rest] for s in SCORES}, "oracle": err}.items():
            for c in COVERAGES:
                r = risk_at(err, score, c)
                curves.setdefault((name, c), []).append(r)
                gains.setdefault((name, c), []).append(err.mean() - r)
    return scores, flag, sc["pred"], curves, gains, float(np.mean(errs))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", default=FEATURES, type=Path)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--out", default=EXPERIMENTS / "refusal", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(range(args.seeds))
    table = load_table(args.features)
    herds = {h: table[table["herd"] == h].reset_index(drop=True) for h in (HERD_A, HERD_B)}

    args.out.mkdir(parents=True, exist_ok=True)
    curves, summary, app_rows = [], [], []
    for herd in (HERD_A, HERD_B):
        r = within(herds[herd], seeds)
        err = np.abs(r["pred"] - r["y"])
        setting = f"within {NAMES[herd]}"
        curves += curve_rows(setting, err, r)
        summary += summary_rows(setting, err, r)
        app_rows.append(app_rule_row(setting, err, r["app"]))
        pd.DataFrame({"animal_id": herds[herd]["animal_id"], "weight_kg": r["y"], "pred": r["pred"],
                      **{s: r[s] for s in SCORES}, "app_flag": r["app"]}).to_csv(args.out / f"within_{herd}.csv",
                                                                                index=False)

    transfer_rows = []
    for s, t in ((HERD_A, HERD_B), (HERD_B, HERD_A)):
        scores, flag, pred, tc, tg, mae = transfer(herds[s], herds[t], args.draws)
        setting = f"{NAMES[s]} → {NAMES[t]}, k = {TRANSFER_K}"
        for (name, c), values in tc.items():
            curves.append({"setting": setting, "score": name, "coverage": c, "mae_kg": float(np.mean(values))})
        for name in (*SCORES, "oracle"):
            row = {"setting": setting, "score": name, "MAE all, kg": f"{mae:.1f}"}
            for c in REPORT_COVERAGES:
                g = np.array(tg[(name, c)])
                lo, hi = np.percentile(g, [2.5, 97.5])
                row[f"gain at {int(c * 100)} % [95% CI]"] = f"{g.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
            if name == "oracle":
                row["Spearman ρ(score, |error|)"] = "+1.00"
            else:
                yt = herds[t]["weight_kg"].to_numpy(float)
                # rank agreement with the zero-shot error after a global offset (k = all)
                e = np.abs(pred - yt - np.mean(pred - yt))
                row["Spearman ρ(score, |error|)"] = f"{pd.Series(scores[name]).corr(pd.Series(e), method='spearman'):+.2f}"
            transfer_rows.append(row)
        yt = herds[t]["weight_kg"].to_numpy(float)
        app_rows.append(app_rule_row(f"{NAMES[s]} → {NAMES[t]} (zero-shot)", np.abs(pred - yt), flag))

    pd.DataFrame(curves).to_csv(args.out / "risk_coverage.csv", index=False)
    report = [
        "# E05: when to withhold a weight", "",
        "Generated by `python -m cattle3d.research.refusal`. Exploratory: the scores were chosen after seeing "
        "these herds. Gain = MAE of all scans minus MAE of the scans that keep a weight at the given coverage; "
        "withholding at random has expected gain 0, the oracle (withhold by true error) is the ceiling.", "",
        "## Within herd (nested CV, out-of-fold, bootstrap over animals)", "",
        md_table(summary), "",
        f"## Transfer, the API correction on k = {TRANSFER_K} target animals ({args.draws} draws; range over draws)",
        "", md_table(transfer_rows), "",
        "## The API's flag today", "",
        "Volume outside the training range (with the API tolerance) or too few points in a view.", "",
        md_table(app_rows), "",
        "The curves (MAE of kept scans by coverage, every score) are in `risk_coverage.csv`.", "",
    ]
    (args.out / "report.md").write_text("\n".join(report))
    write_manifest(args.out, "refusal", {"seeds": seeds, "draws": args.draws, "k": TRANSFER_K,
                                         "coverages": COVERAGES, "scores": SCORES})
    print(f"wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
