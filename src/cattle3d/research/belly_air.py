"""E06 diagnostic: does the air under the belly explain the transfer error?

The trunk volume is computed from the top view down to the floor, so it
includes the air column between the belly and the floor. If one breed stands
higher on its legs relative to its depth, the same volume means less animal,
and a model moved between herds is biased. This run measures, per animal:

- back and belly height in the middle of the trunk (35-65 % of its length,
  between the legs) from the left and right views: the 95th and 5th
  percentile of point height in 5 cm slices, median over slices, mean of the
  two cameras;
- air volume = belly height x trunk footprint area (top view), and the
  trunk volume without it.

Then: do the herds differ in air share, and does the physics model (a·V + b)
moved between herds lose its bias when V excludes the air?

    python -m cattle3d.research.belly_air --cowdb2 ../CowDatabase2 --cowdb1 ../CowDatabase
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from cattle3d.evaluation.experiments import oof_predictions
from cattle3d.evaluation.stats import bootstrap_ci
from cattle3d.features.geometry_features import profile_area, trunk_interval
from cattle3d.io.datasets import HERD_A, HERD_B, load_cowdatabase, load_cowdatabase2
from cattle3d.modeling.models import physics_model
from cattle3d.pipeline import analyse_clouds, map_in_processes, read_views, station_config
from cattle3d.research.common import EXPERIMENTS, FEATURES, load_table, md_table, write_manifest
from cattle3d.types import AnimalRecord, View

NAMES = {HERD_A: "Angus", HERD_B: "Hereford"}
MID = (0.35, 0.65)
BIN_M = 0.05


def _back_and_belly(body: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(body[:, 0], [100 * MID[0], 100 * MID[1]])
    mid = body[(body[:, 0] >= lo) & (body[:, 0] <= hi)]
    bins = np.floor((mid[:, 0] - lo) / BIN_M).astype(int)
    backs, bellies = [], []
    for b in np.unique(bins):
        z = mid[bins == b, 2]
        if z.size >= 30:
            backs.append(np.percentile(z, 95))
            bellies.append(np.percentile(z, 5))
    return float(np.median(backs)), float(np.median(bellies))


def measure(record: AnimalRecord) -> dict[str, object]:
    row: dict[str, object] = {"herd": record.herd, "animal_id": record.animal_id}
    try:
        _, traces = analyse_clouds(read_views(record.view_paths), station_config(record.herd))
        sides = [_back_and_belly(traces[v].result.body_points) for v in (View.LEFT, View.RIGHT)]
        top = traces[View.TOP].result.body_points
        lo, hi = trunk_interval(top)
        trunk = top[(top[:, 0] >= lo) & (top[:, 0] <= hi)]
        row.update({
            "back_m": float(np.mean([s[0] for s in sides])),
            "belly_m": float(np.mean([s[1] for s in sides])),
            "belly_lr_diff_m": float(abs(sides[0][1] - sides[1][1])),
            "footprint_m2": profile_area(trunk, value_axis=1),
            "error": "",
        })
    except Exception as exc:  # reported per animal
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def physics_cv(v: np.ndarray, y: np.ndarray, seeds: tuple[int, ...]) -> np.ndarray:
    return oof_predictions(lambda seed: physics_model(), v.reshape(-1, 1), y, seeds=seeds).mean(0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cowdb2", required=True, type=Path)
    ap.add_argument("--cowdb1", required=True, type=Path)
    ap.add_argument("--features", default=FEATURES, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=EXPERIMENTS / "belly_air", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(range(args.seeds))
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "per_animal.csv"
    if cache.is_file():
        geo = pd.read_csv(cache, dtype={"animal_id": str, "error": str}).fillna({"error": ""})
    else:
        records = load_cowdatabase2(args.cowdb2).animals + load_cowdatabase(args.cowdb1).animals
        geo = pd.DataFrame(map_in_processes(partial(measure), records, args.workers))
        geo.to_csv(cache, index=False)
    table = load_table(args.features)
    df = table.merge(geo[geo["error"] == ""].drop(columns="error"), on=["herd", "animal_id"]).copy()
    df["air_m3"] = df["belly_m"] * df["footprint_m2"]
    df["air_share"] = df["air_m3"] / df["top_trunk_cs_volume"]
    df["volume_no_air"] = df["top_trunk_cs_volume"] - df["air_m3"]
    df["belly_to_back"] = df["belly_m"] / df["back_m"]

    herd_rows = []
    for herd in (HERD_A, HERD_B):
        d = df[df["herd"] == herd]
        herd_rows.append({"herd": NAMES[herd], "n": len(d), "weight, kg": f"{d['weight_kg'].mean():.0f}",
                          "back, m": f"{d['back_m'].mean():.3f}", "belly, m": f"{d['belly_m'].mean():.3f}",
                          "belly / back": f"{d['belly_to_back'].mean():.3f} ± {d['belly_to_back'].std():.3f}",
                          "air share of trunk volume": f"{d['air_share'].mean():.3f} ± {d['air_share'].std():.3f}",
                          "L−R belly gap, cm (median)": f"{100 * d['belly_lr_diff_m'].median():.1f}"})
    a, b = df[df["herd"] == HERD_A], df[df["herd"] == HERD_B]
    rng = np.random.default_rng(0)
    diff = [rng.choice(a["air_share"].to_numpy(), len(a)).mean() - rng.choice(b["air_share"].to_numpy(), len(b)).mean()
            for _ in range(5000)]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    herd_gap = f"{a['air_share'].mean() - b['air_share'].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"

    # Physics model a·V + b with and without the air: within herd (CV) and moved between herds.
    phys_rows = []
    for name, col in (("trunk volume (to the floor)", "top_trunk_cs_volume"), ("trunk volume without air", "volume_no_air")):
        for herd in (HERD_A, HERD_B):
            d = df[df["herd"] == herd]
            y = d["weight_kg"].to_numpy(float)
            p = physics_cv(d[col].to_numpy(float), y, seeds)
            r = np.corrcoef(d[col], y)[0, 1]
            phys_rows.append({"volume": name, "setting": f"within {NAMES[herd]}", "r(volume, weight)": f"{r:.3f}",
                              "MAE, kg": f"{np.abs(p - y).mean():.1f}", "bias, kg": f"{(p - y).mean():+.1f}"})
        for s, t in ((HERD_A, HERD_B), (HERD_B, HERD_A)):
            ds, dt = df[df["herd"] == s], df[df["herd"] == t]
            m = physics_model().fit(ds[[col]].to_numpy(float), ds["weight_kg"].to_numpy(float))
            yt = dt["weight_kg"].to_numpy(float)
            p = m.predict(dt[[col]].to_numpy(float))
            bias = bootstrap_ci(p - yt)
            ratio = (ds["weight_kg"] / ds[col]).median() / (dt["weight_kg"] / dt[col]).median()
            phys_rows.append({"volume": name, "setting": f"{NAMES[s]} → {NAMES[t]} (zero-shot)",
                              "r(volume, weight)": f"kg per m³ ratio {ratio:.3f}",
                              "MAE, kg": f"{np.abs(p - yt).mean():.1f}",
                              "bias, kg": f"{bias.estimate:+.1f} [{bias.low:+.1f}, {bias.high:+.1f}]"})
    # Density only: weight = c x V with c the source herd's median kg per m3 (no intercept,
    # no slope fitted on the source's weight range).
    density_rows = []
    for name, col in (("trunk volume (to the floor)", "top_trunk_cs_volume"), ("trunk volume without air", "volume_no_air")):
        for s, t in ((HERD_A, HERD_B), (HERD_B, HERD_A)):
            ds, dt = df[df["herd"] == s], df[df["herd"] == t]
            c = float((ds["weight_kg"] / ds[col]).median())
            yt = dt["weight_kg"].to_numpy(float)
            e = c * dt[col].to_numpy(float) - yt
            bias = bootstrap_ci(e)
            density_rows.append({"volume": name, "setting": f"{NAMES[s]} → {NAMES[t]} (zero-shot)",
                                 "kg per m³ (source)": f"{c:.0f}", "MAE, kg": f"{np.abs(e).mean():.1f}",
                                 "MAPE, %": f"{100 * np.mean(np.abs(e) / yt):.1f}",
                                 "bias, kg": f"{bias.estimate:+.1f} [{bias.low:+.1f}, {bias.high:+.1f}]"})
    failed = geo[geo["error"] != ""]
    report = [
        "# E06 diagnostic: air under the belly", "",
        "Generated by `python -m cattle3d.research.belly_air`. Exploratory. Back and belly height in the middle "
        "of the trunk from the side views; air = belly height × trunk footprint (top view).", "",
        "## The two herds", "", md_table(herd_rows), "",
        f"Angus − Hereford air share: {herd_gap} (bootstrap 95 % CI).", "",
        "## Physics model with and without the air", "",
        "Within herd: a·V + b, nested CV (5 seeds). Zero-shot: fitted on one herd, scored on the other; "
        "bias = prediction − weight with a bootstrap CI over target animals. 'kg per m³ ratio' = median weight per "
        "volume in the source over the target; 1.000 means the same density, so no bias from this source.", "",
        md_table(phys_rows), "",
        "## Density only: weight = c × volume", "",
        "c = the source herd's median weight per m³; nothing else is fitted, so the source's narrow weight range "
        "cannot set a slope. Exploratory: suggested by the table above.", "",
        md_table(density_rows), "",
        f"Animals measured: {len(geo) - len(failed)}; failed: {len(failed)}.", "",
    ]
    (args.out / "report.md").write_text("\n".join(report))
    write_manifest(args.out, "belly_air", {"mid": MID, "bin_m": BIN_M, "seeds": seeds},
                   {"cowdb2": args.cowdb2, "cowdb1": args.cowdb1})
    print("\n".join(report))


if __name__ == "__main__":
    main()
