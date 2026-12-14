"""Head direction (handoff 5.6): the back profile read from the right end.

The 30 profile features run from the shoulders to the rump. The old rule
guessed the head end from shape (head and neck stick out further than the
tail) and was wrong for 6 Hereford and 2 Angus animals, checked on the RGB
frames. Both stations pass animals through in one direction, so the head
end is now taken from the station (``SegmentationConfig.head_toward``).

This run compares the two feature tables on the same folds and the same
reference draws, and checks a per-scan fallback for stations whose direction
is not known (shape guess, and the rump-height cue when the guess is close).

    python -m cattle3d.research.head_direction \\
        --before data/features_shape_head.csv --after data/features.csv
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
from cattle3d.modeling.models import VOLUME_FEATURES, deployable_model, robust_linear_model
from cattle3d.research.common import EXPERIMENTS, load_table, md_table, write_manifest

NAMES = {HERD_A: "Angus", HERD_B: "Hereford"}
MODELS = {
    "ensemble": (deployable_model, VOLUME_FEATURES),
    "Huber": (robust_linear_model, VOLUME_FEATURES),
}  # the physics model reads only the trunk volume, which the head end does not change
TAUS = (0.05, 0.1, 0.15, 0.2, 0.25)
TRANSFER_KS = (5, 10, 20)


def _pair(before: pd.DataFrame, after: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The same animals in the same order in both tables."""
    keys = before[["herd", "animal_id"]].merge(after[["herd", "animal_id"]])
    order = keys.sort_values(["herd", "animal_id"], key=lambda s: s.map(_id_key)).reset_index(drop=True)
    pick = lambda t: order.merge(t, on=["herd", "animal_id"], how="left")  # noqa: E731
    return pick(before), pick(after)


def _id_key(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _ci(i) -> str:
    return f"{i.estimate:+.2f} [{i.low:+.2f}, {i.high:+.2f}]"


def reoriented(after: pd.DataFrame) -> pd.DataFrame:
    return after[after["top_head_shape_agrees"] == 0][["herd", "animal_id", "weight_kg", "top_head_shape_margin"]]


def within(before: pd.DataFrame, after: pd.DataFrame, seeds: tuple[int, ...]) -> tuple[list[dict], dict, pd.DataFrame]:
    rows, pvals, per_animal = [], {}, []
    for herd in (HERD_A, HERD_B):
        b, a = before[before["herd"] == herd], after[after["herd"] == herd]
        y = a["weight_kg"].to_numpy(float)
        moved = (a["top_head_shape_agrees"] == 0).to_numpy()
        for name, (factory, cols) in MODELS.items():
            pb = oof_predictions(factory, b[list(cols)].to_numpy(float), y, seeds=seeds).mean(0)
            pa = oof_predictions(factory, a[list(cols)].to_numpy(float), y, seeds=seeds).mean(0)
            cmp = paired_comparison(y, pa, pb)  # MAE(before) - MAE(after): positive = the fix helps
            ea, eb = np.abs(pa - y), np.abs(pb - y)
            rows.append({
                "herd": NAMES[herd], "model": name,
                "MAE before, kg": f"{eb.mean():.2f}", "MAE after, kg": f"{ea.mean():.2f}",
                "gain (before − after) [95% CI]": _ci(cmp.mae_difference),
                "P95 before / after": f"{np.percentile(eb, 95):.1f} / {np.percentile(ea, 95):.1f}",
                "max before / after": f"{eb.max():.1f} / {ea.max():.1f}",
                "reoriented animals: MAE before / after": f"{eb[moved].mean():.1f} / {ea[moved].mean():.1f}",
                "Wilcoxon p": f"{cmp.wilcoxon_p:.3f}",
            })
            pvals[f"{NAMES[herd]} {name}"] = cmp.wilcoxon_p
            if name == "ensemble":
                per_animal.append(pd.DataFrame({"herd": herd, "animal_id": a["animal_id"].to_numpy(), "weight_kg": y,
                                                "reoriented": moved, "oof_before": pb, "oof_after": pa}))
    return rows, pvals, pd.concat(per_animal, ignore_index=True)


def transfer(before: pd.DataFrame, after: pd.DataFrame, draws: int) -> list[dict]:
    """Ensemble trained on one herd, scored on the other: zero-shot and after
    the API's correction on k target animals (same draws for both tables)."""
    rows = []
    for s, t in ((HERD_A, HERD_B), (HERD_B, HERD_A)):
        preds = {}
        for label, table in (("before", before), ("after", after)):
            src, tgt = table[table["herd"] == s], table[table["herd"] == t]
            preds[label] = fit_predict(deployable_model, src[list(VOLUME_FEATURES)].to_numpy(float),
                                       src["weight_kg"].to_numpy(float), tgt[list(VOLUME_FEATURES)].to_numpy(float))
        y = after[after["herd"] == t]["weight_kg"].to_numpy(float)
        zb, za = np.abs(preds["before"] - y), np.abs(preds["after"] - y)
        rows.append({"direction": f"{NAMES[s]} → {NAMES[t]}", "k": 0,
                     "MAE before, kg": f"{zb.mean():.1f}", "MAE after, kg": f"{za.mean():.1f}",
                     "gain [95% CI or range]": _ci(bootstrap_ci(zb - za))})
        for k in TRANSFER_KS:
            rng = np.random.default_rng(k)
            gains, mb, ma = [], [], []
            for _ in range(draws):
                ref, rest = draw_reference(rng, y.size, k)
                out = {}
                for label in ("before", "after"):
                    corr = fit_correction(preds[label][ref], y[ref])
                    out[label] = np.abs(corr.apply(preds[label][rest]) - y[rest]).mean()
                mb.append(out["before"])
                ma.append(out["after"])
                gains.append(out["before"] - out["after"])
            lo, hi = np.percentile(gains, [2.5, 97.5])
            rows.append({"direction": f"{NAMES[s]} → {NAMES[t]}", "k": k,
                         "MAE before, kg": f"{np.mean(mb):.1f}", "MAE after, kg": f"{np.mean(ma):.1f}",
                         "gain [95% CI or range]": f"{np.mean(gains):+.2f} [{lo:+.2f}, {hi:+.2f}]"})
    return rows


def fallback(after: pd.DataFrame) -> list[dict]:
    """A per-scan rule for a station of unknown direction, scored against the
    station direction. The cue: the rump stands higher than the withers in
    these young animals, so when the shape guess is close (margin < tau) the
    end with the higher back is the rump. Tau is picked on these animals:
    exploratory."""
    rows = []
    for herd in (HERD_A, HERD_B):
        a = after[after["herd"] == herd]
        shape_ok = (a["top_head_shape_agrees"] == 1).to_numpy()
        margin = a["top_head_shape_margin"].to_numpy(float)
        cue_ok = (a["top_profile_height_9"] > a["top_profile_height_0"]).to_numpy()  # rump higher, read head-first
        row = {"herd": NAMES[herd], "n": len(a), "shape guess wrong": int((~shape_ok).sum()),
               "rump cue alone wrong": int((~cue_ok).sum())}
        for tau in TAUS:
            ok = np.where(margin >= tau, shape_ok, cue_ok)
            row[f"τ={tau:.2f} m: wrong (cue used)"] = f"{int((~ok).sum())} ({int((margin < tau).sum())})"
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--before", required=True, type=Path, help="table extracted with --head-from-shape")
    ap.add_argument("--after", required=True, type=Path, help="table extracted with the station direction")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=300)
    ap.add_argument("--out", default=EXPERIMENTS / "head_direction", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(range(args.seeds))
    before, after = _pair(load_table(args.before), load_table(args.after))
    if not (before["weight_kg"].to_numpy() == after["weight_kg"].to_numpy()).all():
        raise SystemExit("the two tables disagree on weights; they must come from the same join")

    moved = reoriented(after)
    rows, pvals, per_animal = within(before, after, seeds)
    args.out.mkdir(parents=True, exist_ok=True)
    per_animal.to_csv(args.out / "oof_before_after.csv", index=False)
    report = [
        "# Head direction from the station", "",
        "Generated by `python -m cattle3d.research.head_direction`. Same animals, same folds (nested CV, "
        f"seeds {seeds}); only the end the back profile starts from differs. Exploratory: these animals were "
        "used to find the problem.", "",
        f"## Animals whose profile changed ({len(moved)})", "",
        md_table([{"herd": NAMES[r.herd], "animal": r.animal_id, "weight, kg": f"{r.weight_kg:.0f}",
                   "shape margin, m": f"{r.top_head_shape_margin:.3f}"} for r in moved.itertuples()]), "",
        "## Within herd", "",
        "Gain = MAE(before) − MAE(after), paired bootstrap over animals; positive means the fix helps.", "",
        md_table(rows), "",
        "Holm over the four 3-D model tests (ensemble, Huber × two herds): "
        + "; ".join(f"{k}: {v:.3f}" for k, v in holm(pvals).items()) + ".", "",
        "## Transfer between herds (ensemble)", "",
        f"k = 0: bootstrap CI over target animals. k > 0: the API's correction on k random target animals, "
        f"{args.draws} draws, the same draws for both tables; the range is over draws.", "",
        md_table(transfer(before, after, args.draws)), "",
        "## Per-scan fallback for a station of unknown direction", "",
        "Scored against the station direction. 'Rump cue': the end with the higher back (slice 9 vs 0) is the "
        "rump. τ is the shape margin below which the cue replaces the shape guess; picked on these animals.", "",
        md_table(fallback(after)), "",
    ]
    (args.out / "report.md").write_text("\n".join(report))
    write_manifest(args.out, "head_direction", {"seeds": seeds, "draws": args.draws, "taus": TAUS,
                                                "transfer_ks": TRANSFER_KS,
                                                "before": str(args.before), "after": str(args.after)})
    print(f"wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
