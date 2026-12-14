"""SQLite storage for herds, scans, scale weighings and herd calibrations.

Owns: the schema and every SQL statement. Must not know about the model,
features or HTTP. One connection per operation, so the store is safe to share
between the server's worker threads.
"""

from __future__ import annotations

import json
import sqlite3
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS herds (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    created_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS calibrations (
    id              INTEGER PRIMARY KEY,
    herd_id         INTEGER NOT NULL REFERENCES herds(id),
    created_utc     TEXT NOT NULL,
    slope           REAL NOT NULL,
    intercept_kg    REAL NOT NULL,
    n_reference     INTEGER NOT NULL,
    half_width_kg   REAL,                       -- NULL: too few reference animals for the level
    alpha           REAL NOT NULL DEFAULT 0.1,
    method          TEXT NOT NULL DEFAULT 'intercept',
    interval_method TEXT NOT NULL DEFAULT 'loo-split-conformal',
    raw_min_kg      REAL,                       -- model outputs of the reference animals
    raw_max_kg      REAL,
    model_id        TEXT                        -- NULL: made before calibrations named their model
);
CREATE TABLE IF NOT EXISTS scans (
    id              INTEGER PRIMARY KEY,
    herd_id         INTEGER NOT NULL REFERENCES herds(id),
    animal_tag      TEXT NOT NULL,
    created_utc     TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('trusted', 'flagged', 'refused')),
    reasons         TEXT NOT NULL,              -- JSON list of strings
    raw_weight_kg   REAL,                       -- model output before herd correction
    weight_kg       REAL,
    lower_kg        REAL,
    upper_kg        REAL,
    calibration_id  INTEGER REFERENCES calibrations(id),
    features        TEXT,                       -- JSON object, kept for retraining
    model_version   TEXT NOT NULL,
    scale_weight_kg REAL,
    weighed_utc     TEXT
);
CREATE INDEX IF NOT EXISTS scans_by_animal ON scans (herd_id, animal_tag, id);
CREATE TABLE IF NOT EXISTS scan_previews (
    scan_id INTEGER PRIMARY KEY REFERENCES scans(id),
    preview BLOB NOT NULL                       -- zlib-compressed JSON object
);
"""
# What the cameras saw is kept for an animal's latest scans only. One preview
# (24 000 points and three depth thumbnails) takes about 170 KB, so a herd of
# 300 animals needs about 1 GB however long it is scanned.
PREVIEWS_PER_ANIMAL = 20

SCHEMA_VERSION = 2

# Version 1 kept only slope, intercept, n and a NOT NULL width per calibration.
# Its widths for fewer than 9 animals were the largest LOO residual, not a
# 90 % interval, so they are dropped; the others are kept and labelled.
_MIGRATE_TO_2 = """
BEGIN;
CREATE TABLE calibrations_v2 (
    id              INTEGER PRIMARY KEY,
    herd_id         INTEGER NOT NULL REFERENCES herds(id),
    created_utc     TEXT NOT NULL,
    slope           REAL NOT NULL,
    intercept_kg    REAL NOT NULL,
    n_reference     INTEGER NOT NULL,
    half_width_kg   REAL,
    alpha           REAL NOT NULL DEFAULT 0.1,
    method          TEXT NOT NULL DEFAULT 'intercept',
    interval_method TEXT NOT NULL DEFAULT 'loo-split-conformal',
    raw_min_kg      REAL,
    raw_max_kg      REAL,
    model_id        TEXT
);
INSERT INTO calibrations_v2 (id, herd_id, created_utc, slope, intercept_kg, n_reference, half_width_kg,
                             method, interval_method)
SELECT id, herd_id, created_utc, slope, intercept_kg, n_reference,
       CASE WHEN n_reference >= 9 THEN half_width_kg END,
       CASE WHEN slope = 1.0 THEN 'intercept' ELSE 'intercept+slope' END,
       'legacy-loo'
FROM calibrations;
DROP TABLE calibrations;
ALTER TABLE calibrations_v2 RENAME TO calibrations;
COMMIT;
"""


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Herd:
    id: int
    name: str
    created_utc: str


@dataclass(frozen=True)
class Calibration:
    id: int
    herd_id: int
    created_utc: str
    slope: float
    intercept_kg: float
    n_reference: int
    half_width_kg: float | None
    alpha: float = 0.1
    method: str = "intercept"
    interval_method: str = "loo-split-conformal"
    raw_min_kg: float | None = None
    raw_max_kg: float | None = None
    model_id: str | None = None


_CALIBRATION_COLUMNS = (
    "id, herd_id, created_utc, slope, intercept_kg, n_reference, half_width_kg, alpha, method, "
    "interval_method, raw_min_kg, raw_max_kg, model_id"
)


@dataclass(frozen=True)
class Scan:
    id: int
    herd_id: int
    animal_tag: str
    created_utc: str
    status: str
    reasons: list[str]
    raw_weight_kg: float | None
    weight_kg: float | None
    lower_kg: float | None
    upper_kg: float | None
    calibration_id: int | None
    model_version: str
    scale_weight_kg: float | None
    weighed_utc: str | None


@dataclass(frozen=True)
class NewScan:
    herd_id: int
    animal_tag: str
    status: str
    reasons: list[str]
    raw_weight_kg: float | None
    weight_kg: float | None
    lower_kg: float | None
    upper_kg: float | None
    calibration_id: int | None
    features: dict[str, float] | None
    model_version: str


class DuplicateError(ValueError):
    """A herd with this name already exists."""


_SCAN_COLUMNS = (
    "id, herd_id, animal_tag, created_utc, status, reasons, raw_weight_kg, weight_kg, lower_kg, "
    "upper_kg, calibration_id, model_version, scale_weight_kg, weighed_utc"
)


def _scan(row: sqlite3.Row) -> Scan:
    return Scan(**{**dict(row), "reasons": json.loads(row["reasons"])})


class Store:
    """``previews_per_animal``: how many of an animal's latest scans keep their
    preview; older previews are dropped when a new one is stored."""

    def __init__(self, path: Path, previews_per_animal: int = PREVIEWS_PER_ANIMAL) -> None:
        self.path = Path(path)
        self.previews_per_animal = previews_per_animal
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _migrate(self) -> None:
        """Bring a database written by an older version up to SCHEMA_VERSION."""
        db = sqlite3.connect(self.path, timeout=30)  # foreign keys off while tables are rebuilt
        try:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            old = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'calibrations'").fetchone()
            if old and version < 2:
                db.executescript(_MIGRATE_TO_2)
        finally:
            db.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    def _scans(self, where: str, params: tuple[object, ...]) -> list[Scan]:
        """Scans matching an SQL condition (with ORDER BY / LIMIT if needed)."""
        with self._connect() as db:
            rows = db.execute(f"SELECT {_SCAN_COLUMNS} FROM scans WHERE {where}", params).fetchall()
        return [_scan(r) for r in rows]

    # ---- herds ---------------------------------------------------------------
    def add_herd(self, name: str) -> Herd:
        created = now_utc()
        try:
            with self._connect() as db:
                cur = db.execute("INSERT INTO herds (name, created_utc) VALUES (?, ?)", (name, created))
        except sqlite3.IntegrityError as exc:
            raise DuplicateError(f"herd {name!r} already exists") from exc
        return Herd(int(cur.lastrowid), name, created)

    def herd(self, herd_id: int) -> Herd | None:
        with self._connect() as db:
            row = db.execute("SELECT id, name, created_utc FROM herds WHERE id = ?", (herd_id,)).fetchone()
        return Herd(**dict(row)) if row else None

    def herds(self) -> list[Herd]:
        with self._connect() as db:
            rows = db.execute("SELECT id, name, created_utc FROM herds ORDER BY id").fetchall()
        return [Herd(**dict(r)) for r in rows]

    # ---- calibrations ------------------------------------------------------------
    def add_calibration(
        self, herd_id: int, slope: float, intercept_kg: float, n_reference: int, half_width_kg: float | None,
        alpha: float = 0.1, method: str = "intercept", interval_method: str = "loo-split-conformal",
        raw_min_kg: float | None = None, raw_max_kg: float | None = None, model_id: str | None = None,
    ) -> Calibration:
        created = now_utc()
        values = (slope, intercept_kg, n_reference, half_width_kg, alpha, method, interval_method,
                  raw_min_kg, raw_max_kg, model_id)
        with self._connect() as db:
            cur = db.execute(
                f"INSERT INTO calibrations ({_CALIBRATION_COLUMNS.removeprefix('id, ')})"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (herd_id, created, *values),
            )
        return Calibration(int(cur.lastrowid), herd_id, created, *values)

    def current_calibration(self, herd_id: int) -> Calibration | None:
        with self._connect() as db:
            row = db.execute(
                f"SELECT {_CALIBRATION_COLUMNS} FROM calibrations WHERE herd_id = ? ORDER BY id DESC LIMIT 1",
                (herd_id,),
            ).fetchone()
        return Calibration(**dict(row)) if row else None

    # ---- scans -------------------------------------------------------------------
    def add_scan(self, scan: NewScan, preview: dict[str, object] | None = None) -> Scan:
        """Store a scan, with what the cameras saw when it is known (one
        transaction, so a scan never refers to half a preview)."""
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO scans (herd_id, animal_tag, created_utc, status, reasons, raw_weight_kg, weight_kg,"
                " lower_kg, upper_kg, calibration_id, features, model_version)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    scan.herd_id, scan.animal_tag, now_utc(), scan.status, json.dumps(scan.reasons),
                    scan.raw_weight_kg, scan.weight_kg, scan.lower_kg, scan.upper_kg, scan.calibration_id,
                    None if scan.features is None else json.dumps(scan.features), scan.model_version,
                ),
            )
            if preview is not None:
                db.execute("INSERT INTO scan_previews (scan_id, preview) VALUES (?, ?)",
                           (cur.lastrowid, zlib.compress(json.dumps(preview).encode(), 6)))
                db.execute(
                    "DELETE FROM scan_previews WHERE scan_id IN (SELECT id FROM scans WHERE herd_id = ?"
                    " AND animal_tag = ? ORDER BY id DESC LIMIT -1 OFFSET ?)",
                    (scan.herd_id, scan.animal_tag, self.previews_per_animal),
                )
        found = self.scan(int(cur.lastrowid))
        assert found is not None
        return found

    def scan(self, scan_id: int) -> Scan | None:
        found = self._scans("id = ?", (scan_id,))
        return found[0] if found else None

    def preview(self, scan_id: int) -> dict[str, object] | None:
        """What the cameras saw at this scan, None when it was not kept."""
        with self._connect() as db:
            row = db.execute("SELECT preview FROM scan_previews WHERE scan_id = ?", (scan_id,)).fetchone()
        return None if row is None else json.loads(zlib.decompress(row["preview"]))

    def set_scale_weight(self, scan_id: int, weight_kg: float) -> Scan | None:
        with self._connect() as db:
            db.execute(
                "UPDATE scans SET scale_weight_kg = ?, weighed_utc = ? WHERE id = ?",
                (weight_kg, now_utc(), scan_id),
            )
        return self.scan(scan_id)

    def animal_scans(self, herd_id: int, animal_tag: str) -> list[Scan]:
        return self._scans("herd_id = ? AND animal_tag = ? ORDER BY id", (herd_id, animal_tag))

    def herd_scans(self, herd_id: int, limit: int = 50) -> list[Scan]:
        """The herd's most recent scans, newest first."""
        return self._scans("herd_id = ? ORDER BY id DESC LIMIT ?", (herd_id, limit))

    def reference_weighings(self, herd_id: int) -> list[Scan]:
        """The latest weighed, usable scan of each animal in the herd."""
        return self._scans(
            "id IN (SELECT MAX(id) FROM scans WHERE herd_id = ? AND scale_weight_kg IS NOT NULL"
            " AND raw_weight_kg IS NOT NULL GROUP BY animal_tag) ORDER BY id",
            (herd_id,),
        )

    def scan_features(self, scan_ids: list[int]) -> dict[int, dict[str, float]]:
        """The stored feature rows of these scans (scans without features are left out)."""
        if not scan_ids:
            return {}
        marks = ", ".join("?" * len(scan_ids))
        with self._connect() as db:
            rows = db.execute(
                f"SELECT id, features FROM scans WHERE id IN ({marks}) AND features IS NOT NULL", tuple(scan_ids)
            ).fetchall()
        return {int(r["id"]): json.loads(r["features"]) for r in rows}

    def spot_weighings(self, calibration_id: int) -> list[Scan]:
        """Weighed scans predicted under a calibration, in weighing order."""
        return self._scans(
            "calibration_id = ? AND scale_weight_kg IS NOT NULL AND weight_kg IS NOT NULL ORDER BY weighed_utc, id",
            (calibration_id,),
        )

    def count_scans(self, herd_id: int) -> dict[str, int]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT status, COUNT(*) AS n FROM scans WHERE herd_id = ? GROUP BY status", (herd_id,)
            ).fetchall()
        return {r["status"]: int(r["n"]) for r in rows}
