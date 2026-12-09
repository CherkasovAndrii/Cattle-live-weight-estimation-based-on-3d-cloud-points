"""Shared plumbing of the research runs: the feature table and the manifest."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

from cattle3d.evaluation.experiments import require_one_row_per_animal
from cattle3d.pipeline import read_feature_table

FEATURES = Path("data/features.csv")
EXPERIMENTS = Path("reports/experiments")
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "cattle3d")


def load_table(path: Path = FEATURES) -> pd.DataFrame:
    """The per-animal feature table without failed segmentations, one row per animal."""
    table = read_feature_table(Path(path))
    table = table[table["error"].isna()].reset_index(drop=True)
    require_one_row_per_animal(table)
    return table


def _git(*args: str, cwd: Path | None = None) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_manifest(out: Path, name: str, params: dict, datasets: dict[str, Path | None] | None = None) -> Path:
    """manifest.json: what produced the run, so another person can repeat it."""
    out.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    manifest = {
        "experiment": name,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "code_sha": _git("rev-parse", "HEAD"),
        "code_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "datasets": {k: None if p is None else {"path": str(p), "sha": _git("rev-parse", "HEAD", cwd=Path(p))}
                     for k, p in (datasets or {}).items()},
        "python": platform.python_version(),
        "packages": versions,
        "params": params,
        "exploratory": True,
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return path


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)
