"""Which herd correction to fit from few reference weighings (handoff E03 follow-up).

The API used to fit only an offset below 10 reference animals and a slope
and an offset from 10 on (when their predictions span at least 30 kg). The
E03 run showed this costs about 30 kg MAE at 5-9 animals when the model moves
from Angus to Hereford, where the slope is far from 1. Candidate rules, all
fitted on the same random reference animals and scored on the rest:

- old API rule: offset; slope + offset from 10 animals spanning 30 kg;
- offset: always offset only;
- slope: always slope + offset by least squares;
- slope from 5: slope + offset from 5 animals spanning 30 kg, else offset;
- LOO choice: offset or slope + offset, whichever has the smaller
  leave-one-out error on the reference animals themselves (needs no extra
  data; offset below 5 animals). Adopted by the API after this run
  (``calibration.fit_correction``), so this rule calls it;
- shrunk slope: the least-squares slope pulled towards 1, as a normal prior
  on the slope with SD 0.3 and a residual SD of 25 kg. Weight
  Sxx / (Sxx + 25² / 0.3²): with few or similar animals the slope stays near
  1, with a wide spread it follows the data. Both numbers were fixed before
  this run (25 kg is about the within-herd error, 0.3 a broad range of
  slopes), not tuned on it.

    python -m cattle3d.research.calibration_rule
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cattle3d.evaluation.experiments import draw_reference, fit_predict, oof_predictions
from cattle3d.io.datasets import HERD_A, HERD_B
from cattle3d.modeling.calibration import fit_correction
from cattle3d.modeling.models import VOLUME_FEATURES, deployable_model
from cattle3d.research.common import EXPERIMENTS, FEATURES, load_table, md_table, write_manifest

NAMES = {HERD_A: "Angus", HERD_B: "Hereford"}
KS = (3, 4, 5, 6, 8, 10, 15, 20, 30)
PRIOR_SLOPE_SD = 0.3
RESIDUAL_SD_KG = 25.0
SPREAD_KG = 30.0
RULES = ("old API rule", "offset", "slope", "slope from 5", "LOO choice", "shrunk slope")


def _offset(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return 1.0, float(np.mean(y - x))


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if np.ptp(x) == 0:
        return _offset(x, y)
    s, b = np.polyfit(x, y, 1)
    return float(s), float(b)


def _shrunk(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xc, yc = x - x.mean(), y - y.mean()
    lam = (RESIDUAL_SD_KG / PRIOR_SLOPE_SD) ** 2
    slope = float((xc @ yc + lam) / (xc @ xc + lam))
    return slope, float(y.mean() - slope * x.mean())


def fit_rule(rule: str, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if rule == "old API rule":
        return _ols(x, y) if x.size >= 10 and np.ptp(x) >= SPREAD_KG else _offset(x, y)
    if rule == "offset":
        return _offset(x, y)
    if rule == "slope":
        return _ols(x, y)
    if rule == "slope from 5":
        return _ols(x, y) if x.size >= 5 and np.ptp(x) >= SPREAD_KG else _offset(x, y)
    if rule == "LOO choice":
        c = fit_correction(x, y)
        return c.slope, c.intercept_kg
    if rule == "shrunk slope":
        return _shrunk(x, y)
    raise ValueError(rule)


def score(raw: np.ndarray, y: np.ndarray, draws: int, setting: str) -> tuple[list[dict], list[dict]]:
    """Every rule on the same reference draws; MAE on the animals not drawn."""
    summary, curve = [], []
    for k in KS:
        rng = np.random.default_rng(1000 + k)
        maes: dict[str, list[float]] = {r: [] for r in RULES}
        slopes: dict[str, list[float]] = {r: [] for r in RULES}
        for _ in range(draws):
            ref, rest = draw_reference(rng, y.size, k)
            for rule in RULES:
                s, b = fit_rule(rule, raw[ref], y[ref])
                maes[rule].append(float(np.abs(s * raw[rest] + b - y[rest]).mean()))
                slopes[rule].append(s)
        for rule in RULES:
            m = np.array(maes[rule])
            curve.append({"setting": setting, "k": k, "rule": rule, "mae_mean": m.mean(),
                          "mae_p90": float(np.percentile(m, 90)), "slope_median": float(np.median(slopes[rule]))})
            summary.append({"setting": setting, "k": k, "rule": rule, "MAE mean, kg": f"{m.mean():.1f}",
                            "MAE P90 over draws, kg": f"{np.percentile(m, 90):.1f}",
                            "worst draw, kg": f"{m.max():.1f}",
                            "slope median [P10, P90]": f"{np.median(slopes[rule]):.2f} "
                            f"[{np.percentile(slopes[rule], 10):.2f}, {np.percentile(slopes[rule], 90):.2f}]"})
    return summary, curve


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", default=FEATURES, type=Path)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=EXPERIMENTS / "calibration_rule", type=Path)
    args = ap.parse_args(argv)
    table = load_table(args.features)
    herds = {h: table[table["herd"] == h].reset_index(drop=True) for h in (HERD_A, HERD_B)}

    summaries, curves, best = [], [], []
    settings = []
    for s, t in ((HERD_A, HERD_B), (HERD_B, HERD_A)):
        src, tgt = herds[s], herds[t]
        raw = fit_predict(deployable_model, src[list(VOLUME_FEATURES)].to_numpy(float),
                          src["weight_kg"].to_numpy(float), tgt[list(VOLUME_FEATURES)].to_numpy(float))
        settings.append((f"{NAMES[s]} → {NAMES[t]}", raw, tgt["weight_kg"].to_numpy(float)))
    for h in (HERD_A, HERD_B):
        # Same herd: the model is already right on average, so a correction can only add noise.
        df = herds[h]
        y = df["weight_kg"].to_numpy(float)
        raw = oof_predictions(deployable_model, df[list(VOLUME_FEATURES)].to_numpy(float), y,
                              seeds=tuple(range(args.seeds))).mean(0)
        settings.append((f"within {NAMES[h]} (out-of-fold)", raw, y))
    for setting, raw, y in settings:
        sm, cv = score(raw, y, args.draws, setting)
        summaries += sm
        curves += cv
    curve = pd.DataFrame(curves)
    args.out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(args.out / "curves.csv", index=False)
    # Minimax: for each rule and k, the worst setting's mean MAE relative to the best rule there.
    for k in KS:
        sub = curve[curve["k"] == k]
        rel = sub.pivot(index="rule", columns="setting", values="mae_mean")
        excess = rel - rel.min(axis=0)
        row = {"k": k}
        for rule in RULES:
            row[rule] = f"{excess.loc[rule].max():.1f}"
        best.append(row)
    report = [
        "# Herd correction from few reference weighings", "",
        "Generated by `python -m cattle3d.research.calibration_rule`. The deployable ensemble of one herd scores "
        "the other (or, for 'within', out-of-fold on its own herd); k random target animals are weighed, each rule "
        f"is fitted on them and scored on the rest. {args.draws} draws per k, the same draws for every rule. "
        "Exploratory: one pair of herds.", "",
        "## Worst-case excess MAE over the four settings", "",
        "For each k: how much worse the rule is than the best rule in its worst setting (kg). Small everywhere "
        "means the rule is safe whichever herd it meets.", "",
        md_table(best), "",
        "## Every setting", "",
        md_table(summaries), "",
    ]
    (args.out / "report.md").write_text("\n".join(report))
    write_manifest(args.out, "calibration_rule", {"draws": args.draws, "ks": KS, "rules": RULES,
                                                  "prior_slope_sd": PRIOR_SLOPE_SD, "residual_sd_kg": RESIDUAL_SD_KG,
                                                  "spread_kg": SPREAD_KG})
    print(f"wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
