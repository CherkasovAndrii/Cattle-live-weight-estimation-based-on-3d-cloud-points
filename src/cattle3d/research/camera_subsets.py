"""E04: how many cameras does the weight need?

Every view is segmented on its own (``pipeline.analyse_clouds``), so a camera
that is not installed means its columns are absent: no other feature depends
on it. 41 of the 44 model inputs, including the trunk volume, come from the
top camera; the side cameras add three (mid side area, mid height, length).
Each subset is scored with the same nested CV as the study; differences are
paired against all three cameras. Margin fixed before the run: 2.5 kg, the
sensor-study criterion. A subset is called non-inferior when the upper 95 %
bound of ΔMAE (subset − TLR) is below the margin. Side-only subsets have no
volume at all, so they test this feature design, not what a camera could see.

    python -m cattle3d.research.camera_subsets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import pandas as pd

from cattle3d.evaluation.experiments import draw_reference, fit_predict, oof_predictions
from cattle3d.evaluation.stats import bootstrap_ci, holm, paired_comparison
from cattle3d.io.datasets import HERD_A, HERD_B
from cattle3d.modeling.calibration import fit_correction
from cattle3d.modeling.models import VOLUME_FEATURES, deployable_model, ensemble_model, robust_linear_model
from cattle3d.research.common import EXPERIMENTS, FEATURES, load_table, md_table, write_manifest

MARGIN_KG = 2.5
SIDE_IN_MODEL = ("side_mean_mid_side_area", "side_mean_mid_height", "side_max_length")
TOP = tuple(c for c in VOLUME_FEATURES if c not in SIDE_IN_MODEL)


def _one_side(side: str) -> tuple[str, ...]:
    return (f"{side}_mid_side_area", f"{side}_mid_height", f"{side}_length")


def _side_only(prefix: str) -> tuple[str, ...]:
    names = ("length", "height", "side_area", "mid_side_area", "mid_height")
    return tuple(f"{prefix}_{n}" for n in names)


SUBSETS: dict[str, tuple[str, ...]] = {
    "TLR (deployed)": VOLUME_FEATURES,
    "T": TOP,
    "TL": TOP + _one_side("left"),
    "TR": TOP + _one_side("right"),
    "LR": _side_only("side_mean"),
    "L": _side_only("left"),
    "R": _side_only("right"),
}
CONFIRMATORY = ("T", "TL", "TR")
TRANSFER_SUBSETS = ("TLR (deployed)", "T", "TL", "TR")
TRANSFER_KS = (0, 10, 20)
NAMES = {HERD_A: "Angus", HERD_B: "Hereford"}


def transfer_subsets(herds: dict[str, pd.DataFrame], draws: int) -> list[dict]:
    """Each subset's ensemble trained on one herd, scored on the other:
    zero-shot and after the API correction on k random target animals (the
    same draws for every subset). ΔMAE = subset − TLR; its range over draws
    (k > 0) or bootstrap CI over animals (k = 0)."""
    rows = []
    for s, t in ((HERD_A, HERD_B), (HERD_B, HERD_A)):
        src, tgt = herds[s], herds[t]
        y = tgt["weight_kg"].to_numpy(float)
        raw = {name: fit_predict(lambda seed, c=SUBSETS[name]: ensemble_model(c, seed),
                                 src[list(SUBSETS[name])].to_numpy(float), src["weight_kg"].to_numpy(float),
                                 tgt[list(SUBSETS[name])].to_numpy(float)) for name in TRANSFER_SUBSETS}
        for k in TRANSFER_KS:
            if k == 0:
                errs = {n: np.abs(raw[n] - y) for n in TRANSFER_SUBSETS}
                for n in TRANSFER_SUBSETS:
                    row = {"direction": f"{NAMES[s]} → {NAMES[t]}", "k": 0, "cameras": n,
                           "MAE kg": f"{errs[n].mean():.1f}"}
                    if n != TRANSFER_SUBSETS[0]:
                        d = bootstrap_ci(errs[n] - errs[TRANSFER_SUBSETS[0]])
                        row["ΔMAE vs TLR"] = f"{d.estimate:+.2f} [{d.low:+.2f}, {d.high:+.2f}]"
                        row["non-inferior (≤ 2.5 kg)"] = "yes" if d.high < MARGIN_KG else "no"
                    else:
                        row["ΔMAE vs TLR"], row["non-inferior (≤ 2.5 kg)"] = "—", "—"
                    rows.append(row)
                continue
            rng = np.random.default_rng(k)
            maes: dict[str, list[float]] = {n: [] for n in TRANSFER_SUBSETS}
            for _ in range(draws):
                ref, rest = draw_reference(rng, y.size, k)
                for n in TRANSFER_SUBSETS:
                    c = fit_correction(raw[n][ref], y[ref])
                    maes[n].append(float(np.abs(c.apply(raw[n][rest]) - y[rest]).mean()))
            base = np.array(maes[TRANSFER_SUBSETS[0]])
            for n in TRANSFER_SUBSETS:
                m = np.array(maes[n])
                row = {"direction": f"{NAMES[s]} → {NAMES[t]}", "k": k, "cameras": n, "MAE kg": f"{m.mean():.1f}"}
                if n != TRANSFER_SUBSETS[0]:
                    d = m - base
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    row["ΔMAE vs TLR"] = f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
                    row["non-inferior (≤ 2.5 kg)"] = "yes" if hi < MARGIN_KG else "no"
                else:
                    row["ΔMAE vs TLR"], row["non-inferior (≤ 2.5 kg)"] = "—", "—"
                rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", default=FEATURES, type=Path)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--out", default=EXPERIMENTS / "camera_subsets", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(range(args.seeds))
    table = load_table(args.features)

    rows, pvals, records = [], {}, []
    for herd in (HERD_A, HERD_B):
        df = table[table["herd"] == herd].reset_index(drop=True)
        y = df["weight_kg"].to_numpy(float)
        preds = {}
        for name, cols in SUBSETS.items():
            X = df[list(cols)].to_numpy(float)
            preds[(name, "Huber")] = oof_predictions(robust_linear_model, X, y, seeds=seeds).mean(0)
            if name in ("TLR (deployed)", "T", "TL", "TR"):
                preds[(name, "ensemble")] = oof_predictions(deployable_model, X, y, seeds=seeds).mean(0)
        for (name, model), p in preds.items():
            ref = preds[("TLR (deployed)", model)]
            err = np.abs(p - y)
            row = {"herd": herd, "cameras": name, "model": model, "features": len(SUBSETS[name]),
                   "MAE kg": f"{err.mean():.2f}", "P95 |err|": f"{np.percentile(err, 95):.0f}",
                   "max |err|": f"{err.max():.0f}"}
            if name != "TLR (deployed)":
                c = paired_comparison(y, ref, p)  # positive: TLR better
                d = c.mae_difference
                row["ΔMAE vs TLR [95% CI]"] = f"{d.estimate:+.2f} [{d.low:+.2f}, {d.high:+.2f}]"
                row["non-inferior (≤ 2.5 kg)"] = "yes" if d.high < MARGIN_KG else "no"
                if name in CONFIRMATORY and model == "Huber":
                    pvals[f"{herd} {name}"] = c.wilcoxon_p
            else:
                row["ΔMAE vs TLR [95% CI]"], row["non-inferior (≤ 2.5 kg)"] = "—", "—"
            rows.append(row)
            records += [{"herd": herd, "animal_id": a, "cameras": name, "model": model, "weight_kg": w, "oof": q}
                        for a, w, q in zip(df["animal_id"], y, p)]
    adjusted = holm(pvals)
    args.out.mkdir(parents=True, exist_ok=True)
    herds = {h: table[table["herd"] == h].reset_index(drop=True) for h in (HERD_A, HERD_B)}
    transfer_rows = transfer_subsets(herds, args.draws)

    pd.DataFrame(records).to_csv(args.out / "predictions.csv", index=False)
    report = [
        "# E04: camera subsets", "",
        "Generated by `python -m cattle3d.research.camera_subsets`. Exploratory. Nested 5-fold CV, "
        f"{len(seeds)} seeds, seed-averaged predictions, 10,000 paired bootstrap resamples of animals. "
        f"ΔMAE = MAE(subset) − MAE(TLR); non-inferior when the upper bound is below {MARGIN_KG:g} kg (fixed before "
        "the run).", "", md_table(rows), "",
        "Holm-adjusted Wilcoxon p (difference from TLR, Huber, family {T, TL, TR} × 2 herds): "
        + "; ".join(f"{k}: {v:.3f}" for k, v in adjusted.items()) + ".", "",
        "Caveat: the side-camera features are the same three numbers in every subset that has a side camera; "
        "a model built for one or two cameras (e.g. a side-view volume) was not tried.", "",
        "## Transfer between herds", "",
        "Ensemble of each subset trained on the source herd. k = 0: zero-shot, bootstrap CI over target animals. "
        f"k > 0: the API correction on k random target animals, {args.draws} draws shared by all subsets; range "
        "over draws.", "", md_table(transfer_rows), "",
    ]
    (args.out / "report.md").write_text("\n".join(report))
    write_manifest(args.out, "camera_subsets", {"seeds": seeds, "margin_kg": MARGIN_KG, "draws": args.draws,
                                                "transfer_ks": TRANSFER_KS,
                                                "subsets": {k: list(v) for k, v in SUBSETS.items()}})
    print("\n".join(report))


if __name__ == "__main__":
    main()
