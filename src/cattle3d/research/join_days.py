"""Is the audited CowDatabase join consistent with the two capture days?

Handoff item 5.1 asks to re-check the file-to-row join near its breaks. The
measurement table dates rows 1-45 to 15 August 2019 and rows 46-103 to
16 August; the per-capture station calibration (``Matrices/<file>.matrices``)
changes several times among files 1-45 and then stays fixed from file 46 to
103. Neither uses weight. If files 1-45 are day 1 and 46-103 day 2, a pair
that joins a day-1 file to a day-2 row is impossible. This run re-aligns each
day separately (same height-only signal and gap cost as ``cattle3d.audit``),
compares it with the packaged audited join, and shows how much the results
depend on the difference. Weight is only reported, never used to choose.

    python -m cattle3d.research.join_days --cowdb1 ../CowDatabase \
        --per-file data/cowdb1_published_join.csv

``--per-file`` is ``cattle3d extract --cowdb1 ... --join published`` output.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import resources
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from cattle3d.audit import DEFAULT_GAP_COST, _height_signals
from cattle3d.evaluation.experiments import oof_predictions
from cattle3d.evaluation.stats import bootstrap_ci, paired_comparison
from cattle3d.evaluation.study import ENSEMBLE, LINEAR, MANUAL, MODELS, PHYSICS
from cattle3d.io.alignment import monotone_alignment
from cattle3d.pipeline import read_feature_table
from cattle3d.research.common import EXPERIMENTS, md_table, write_manifest

GAP_COSTS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
# Independent of the heights the alignment used and of weight: extracted widths
# and lengths against other manual measurements (heart girth is left out, it is
# a weight proxy). Scored on the rows where the joins differ, +-1 row.
OTHER_SIGNALS = {
    "chest width": ("top_trunk_width", "manual_chest_width"),
    "ilium width": ("top_trunk_width", "manual_ilium_width"),
    "hip joint width": ("top_trunk_width", "manual_hip_joint_width"),
    "body length (top)": ("top_trunk_length", "manual_oblique_body_length"),
    "body length (side)": ("side_max_length", "manual_oblique_body_length"),
    "chest depth": ("side_mean_mid_height", "manual_chest_depth"),
}
SCORED = (MANUAL, PHYSICS, LINEAR, ENSEMBLE)


def row_dates(cowdb1: Path) -> pd.Series:
    """Capture date of every table row N (column 'Data' of Measurements.xlsx)."""
    sheet = openpyxl.load_workbook(cowdb1 / "Measurements.xlsx", read_only=True, data_only=True).worksheets[0]
    rows = list(sheet.iter_rows(values_only=True))
    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    n_col, d_col = header.index("N"), header.index("Data")
    out = {int(r[n_col]): str(r[d_col])[:10] for r in rows[1:] if isinstance(r[n_col], (int, float))}
    return pd.Series(out).sort_index()


def station_blocks(cowdb1: Path, files: list[int]) -> pd.Series:
    """Consecutive runs of identical station calibration, numbered from 0, per file."""
    block, last, out = -1, None, {}
    for f in sorted(files):
        digest = hashlib.sha256((cowdb1 / "Matrices" / f"{f}.matrices").read_bytes().strip()).hexdigest()
        if digest != last:
            block, last = block + 1, digest
        out[f] = block
    return pd.Series(out)


def _align(measured: np.ndarray, manual: np.ndarray, n: np.ndarray, files: np.ndarray, rows: np.ndarray,
           gap: float) -> pd.DataFrame:
    pairs = monotone_alignment(measured[files], manual[rows], gap)
    return pd.DataFrame({"row_n": [int(n[rows[j]]) for _, j in pairs], "file_id": [int(n[files[i]]) for i, _ in pairs]})


def mappings(per_file: pd.DataFrame, day_of_row: pd.Series, day_of_file: pd.Series, gap: float) -> dict[str, pd.DataFrame]:
    """The unconstrained alignment (as ``cattle3d audit-join``) and the one done per capture day."""
    table = per_file.assign(n=per_file["animal_id"].astype(int)).sort_values("n").reset_index(drop=True)
    measured, manual = _height_signals(table)
    n = table["n"].to_numpy()
    everything = np.arange(len(n))
    out = {"unconstrained": _align(measured, manual, n, everything, everything, gap)}
    parts = []
    for day in sorted(day_of_row.unique()):
        files = np.flatnonzero(day_of_file.reindex(n).to_numpy() == day)
        rows = np.flatnonzero(day_of_row.reindex(n).to_numpy() == day)
        parts.append(_align(measured, manual, n, files, rows, gap))
    out["per day"] = pd.concat(parts, ignore_index=True)
    return out


def labelled(per_file: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """One row per matched animal: label and manual measurements from the row,
    features from the file. ``animal_id`` stays the table row N."""
    p = per_file.set_index(per_file["animal_id"].astype(int))
    label_cols = ["herd", "animal_id", "weight_kg", *[c for c in per_file.columns if c.startswith("manual_")]]
    feature_cols = [c for c in per_file.columns if c not in label_cols]
    rows = [pd.concat([p.loc[r, label_cols], p.loc[f, feature_cols]]) for r, f in zip(mapping.row_n, mapping.file_id)]
    out = pd.DataFrame(rows).reset_index(drop=True)
    for c in out.columns:
        if c not in ("herd", "animal_id", "error"):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.assign(file_id=mapping.file_id.to_numpy())


def scores(table: pd.DataFrame, seeds: tuple[int, ...]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    y = table["weight_kg"].to_numpy(float)
    preds = {}
    for name in SCORED:
        factory, cols = MODELS[name]
        preds[name] = oof_predictions(factory, table[list(cols)].to_numpy(float), y, seeds=seeds).mean(axis=0)
    return preds, y


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cowdb1", required=True, type=Path)
    ap.add_argument("--per-file", default="data/cowdb1_published_join.csv", type=Path)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=EXPERIMENTS / "join_days", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(range(args.seeds))

    per_file = read_feature_table(args.per_file)
    per_file = per_file[per_file["error"].isna()].reset_index(drop=True)
    n = per_file["animal_id"].astype(int).tolist()
    dates = row_dates(args.cowdb1).reindex(n)
    blocks = station_blocks(args.cowdb1, n)
    days = sorted(dates.unique())
    boundary = int(blocks.index[blocks == blocks.max()].min())  # first file of the last station calibration
    day_of_file = pd.Series({f: days[0] if f < boundary else days[1] for f in n})
    n_day1_rows, n_day1_files = int((dates == days[0]).sum()), int((day_of_file == days[0]).sum())

    audited = pd.read_csv(Path(str(resources.files("cattle3d.resources").joinpath("cowdb1_audited_join.csv"))))
    found = mappings(per_file, dates, day_of_file, DEFAULT_GAP_COST)
    candidates = {"audited (packaged)": audited, "per day": found["per day"]}

    args.out.mkdir(parents=True, exist_ok=True)
    found["per day"].to_csv(args.out / "mapping_per_day.csv", index=False)

    # Evidence that does not use weight: cross-day pairs and height agreement.
    table = per_file.assign(n=per_file["animal_id"].astype(int)).set_index("n")
    measured, manual = _height_signals(table.reset_index(drop=True))
    pos = {f: i for i, f in enumerate(table.index)}
    evidence = []
    for name, m in candidates.items():
        cross = int(sum(dates[r] != day_of_file[f] for r, f in zip(m.row_n, m.file_id)))
        fi = np.array([pos[f] for f in m.file_id])
        ri = np.array([pos[r] for r in m.row_n])
        evidence.append({
            "join": name, "pairs": len(m), "cross-day pairs": cross,
            "height agreement (corr)": f"{corr(measured[fi].sum(1), manual[ri].sum(1)):.3f}",
            "rows without capture": ", ".join(str(r) for r in sorted(set(n) - set(m.row_n))),
            "files without row": ", ".join(str(f) for f in sorted(set(n) - set(m.file_id))),
            "weight vs volume (corr), not used": f"{corr(table.loc[m.file_id, 'top_trunk_cs_volume'].to_numpy(), table.loc[m.row_n, 'weight_kg'].to_numpy()):.3f}",
        })
    a_pairs = set(zip(audited.row_n, audited.file_id))
    d_pairs = set(zip(found["per day"].row_n, found["per day"].file_id))
    changed_rows = sorted({r for r, _ in a_pairs ^ d_pairs})

    stability = []
    for gap in GAP_COSTS:
        m = mappings(per_file, dates, day_of_file, gap)
        stability.append({
            "gap cost": gap,
            "unconstrained ≠ audited (pairs)": len(set(zip(m["unconstrained"].row_n, m["unconstrained"].file_id)) ^ a_pairs) // 2,
            "per day ≠ per day at 6 (pairs)": len(set(zip(m["per day"].row_n, m["per day"].file_id)) ^ d_pairs) // 2,
        })

    # Sensitivity of the accuracy results to the difference.
    results, preds_by = [], {}
    for name, m in candidates.items():
        t = labelled(per_file, m)
        preds, y = scores(t, seeds)
        preds_by[name] = (t, preds, y)
        cmp = paired_comparison(y, preds[ENSEMBLE], preds[MANUAL])
        results.append({"join": name, "n": len(y), **{f"MAE {k}": f"{np.abs(v - y).mean():.2f}" for k, v in preds.items()},
                        "ensemble vs manual ΔMAE [95% CI]": str(cmp.mae_difference)})
    rows_out = []
    for name, (t, preds, y) in preds_by.items():
        for k, v in preds.items():
            rows_out.append(pd.DataFrame({"join": name, "model": k, "row_n": t["animal_id"], "file_id": t["file_id"],
                                          "weight_kg": y, "oof": v}))
    pd.concat(rows_out).to_csv(args.out / "predictions.csv", index=False)

    unchanged = (a_pairs & d_pairs)
    same_file = []
    for name, (t, preds, y) in preds_by.items():
        keep = np.array([(int(r), int(f)) in unchanged for r, f in zip(t["animal_id"], t["file_id"])])
        same_file.append({"join": name, "animals with the same pair in both joins": int(keep.sum()),
                          **{f"MAE {k}": f"{np.abs(v[keep] - y[keep]).mean():.2f}" for k, v in preds.items()}})

    changed = []
    for r in changed_rows:
        a = audited.loc[audited.row_n == r, "file_id"]
        d = found["per day"].loc[found["per day"].row_n == r, "file_id"]
        changed.append({"row": r, "date": dates.get(r, "?"), "audited file": a.iloc[0] if len(a) else "—",
                        "per-day file": d.iloc[0] if len(d) else "—"})

    def robust_z(v: pd.Series) -> pd.Series:
        v = v.where(v < 300)  # e.g. Hereford row 31 body length 452 cm (next largest 172): a typo
        return (v - v.median()) / (v.quantile(0.75) - v.quantile(0.25))

    region = range(min(changed_rows) - 1, max(changed_rows) + 2) if changed_rows else range(0)
    other = []
    for label, (feature, measure) in OTHER_SIGNALS.items():
        f, m = robust_z(table[feature]), robust_z(table[measure])
        row = {"signal": label}
        for name, mp in candidates.items():
            sub = mp[mp.row_n.isin(region)]
            a, b = f.loc[sub.file_id].to_numpy(), m.loc[sub.row_n].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            row[f"{name}: corr in region"] = f"{corr(a[ok], b[ok]):+.2f}"
            full = np.isfinite(m.loc[mp.row_n].to_numpy())
            row[f"{name}: corr all"] = f"{corr(f.loc[mp.file_id].to_numpy()[full], m.loc[mp.row_n].to_numpy()[full]):.3f}"
        other.append(row)

    ens = {name: np.abs(preds[ENSEMBLE] - y) for name, (t, preds, y) in preds_by.items()}
    ens_ci = {name: bootstrap_ci(v) for name, v in ens.items()}

    report = [
        "# CowDatabase join: one alignment per capture day",
        "",
        "Generated by `python -m cattle3d.research.join_days`. Exploratory. Weight is reported, never used to choose.",
        "",
        f"Table dates: {n_day1_rows} rows on {days[0]}, {len(n) - n_day1_rows} on {days[1]}. Station calibration "
        f"(Matrices): {int(blocks.max()) + 1} blocks; the last one starts at file {boundary} and holds files "
        f"{boundary}–{max(n)} ({len(n) - n_day1_files} files), so files before {boundary} ({n_day1_files}) are taken as "
        f"day 1. Counts per day {'match' if n_day1_rows == n_day1_files else 'do not match'}.",
        "",
        "## Evidence without weight",
        "",
        md_table(evidence),
        "",
        "Pairs that differ between the two joins:",
        "",
        md_table(changed),
        "",
        f"## Independent check: widths and lengths (rows {region.start}–{region.stop - 1} and all rows)",
        "",
        md_table(other),
        "",
        "## Stability over the gap cost",
        "",
        md_table(stability),
        "",
        "## How much the results depend on it (5 seeds, nested CV as in the study)",
        "",
        md_table(results),
        "",
        "Ensemble MAE with 95 % bootstrap CI: " + "; ".join(f"{k}: {v}" for k, v in ens_ci.items()) + ".",
        "",
        "Only animals whose pair is the same in both joins:",
        "",
        md_table(same_file),
        "",
    ]
    (args.out / "report.md").write_text("\n".join(report))
    write_manifest(args.out, "join_days", {"gap_cost": DEFAULT_GAP_COST, "gap_costs": GAP_COSTS, "seeds": seeds,
                                           "per_file": str(args.per_file)}, {"cowdb1": args.cowdb1})
    print("\n".join(report))


if __name__ == "__main__":
    main()
