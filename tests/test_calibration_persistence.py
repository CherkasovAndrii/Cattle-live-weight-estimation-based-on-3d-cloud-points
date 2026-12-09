"""Herd corrections keep everything they need (T01) and say when they have no
interval (T03): the same reference animals give the same weight, bounds and
status before and after save/load, through the CLI and through the API."""

import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

from cattle3d.evaluation.experiments import conformal_quantile, min_conformal_size
from cattle3d.modeling.calibration import (
    INTERCEPT,
    INTERVAL_INSUFFICIENT,
    INTERVAL_LEGACY,
    INTERVAL_OK,
    SLOPE_AND_INTERCEPT,
    HerdCorrection,
    fit_correction,
)
from cattle3d.modeling.models import PHYSICS_FEATURE, VOLUME_FEATURES
from cattle3d.modeling.weight_model import STALE_CORRECTION, WeightModel


def _table(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    volume = rng.uniform(0.6, 1.1, n)
    data = {name: volume * rng.uniform(0.9, 1.1) + rng.normal(0, 0.01, n) for name in VOLUME_FEATURES}
    data[PHYSICS_FEATURE] = volume
    data.update({"left_n_points": 20_000, "right_n_points": 20_000, "top_n_points": 30_000})
    df = pd.DataFrame(data)
    df["weight_kg"] = 600 * volume + rng.normal(0, 10, n)
    df["herd"] = "synthetic"
    df["animal_id"] = [f"a{i}" for i in range(n)]
    return df


@pytest.fixture(scope="module")
def table():
    return _table()


@pytest.fixture(scope="module")
def model(table):
    return WeightModel.fit(table)


@pytest.fixture
def farm(table):
    """Another farm: same animals, heavier than the model expects."""
    return table.assign(weight_kg=table["weight_kg"] * 1.1 + 30)


# ---- conformal rank (T03) ---------------------------------------------------------------
def test_conformal_needs_nine_residuals_at_ninety_percent():
    assert min_conformal_size(0.1) == 9
    r = np.arange(1.0, 9.0)  # 8 residuals
    assert conformal_quantile(r, 0.1) == float("inf")
    assert conformal_quantile(np.arange(1.0, 10.0), 0.1) == 9.0  # rank 9 of 9: the largest
    assert conformal_quantile(np.arange(1.0, 20.0), 0.1) == 18.0  # rank 18 of 19


def test_conformal_refuses_missing_values():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0, np.nan, 3.0]))


@pytest.mark.parametrize("k", [3, 8])
def test_too_few_reference_animals_give_a_weight_without_an_interval(k):
    raw = np.linspace(500, 650, k)
    c = fit_correction(raw, raw + 40, min_half_width_kg=42.0)
    assert c.intercept_kg == pytest.approx(40)
    assert c.half_width_kg is None and c.interval_status == INTERVAL_INSUFFICIENT
    assert "at least 9" in c.interval_note


@pytest.mark.parametrize("k", [9, 10, 11, 20])
def test_enough_reference_animals_give_an_interval(k):
    rng = np.random.default_rng(k)
    raw = np.linspace(500, 650, k)
    c = fit_correction(raw, raw + 40 + rng.normal(0, 15, k), min_half_width_kg=10.0)
    assert c.interval_status == INTERVAL_OK and c.half_width_kg >= 10.0


@pytest.mark.parametrize("k", [5, 6, 8, 12])
def test_a_slope_is_fitted_from_five_animals_when_it_predicts_them_better(k):
    """The farm's animals gain half as fast as the model says (another breed):
    an offset alone is wrong at both ends, so the leave-one-out check picks
    the slope even below 10 animals."""
    rng = np.random.default_rng(k)
    raw = np.linspace(450, 700, k)
    c = fit_correction(raw, 0.5 * raw + 300 + rng.normal(0, 5, k))
    assert c.method == SLOPE_AND_INTERCEPT and c.slope == pytest.approx(0.5, abs=0.15)


@pytest.mark.parametrize("k", [5, 8, 20])
def test_an_offset_is_kept_when_the_slope_does_not_predict_better(k):
    raw = np.linspace(450, 700, k)
    # Residuals that alternate in sign: no trend, so a slope only adds noise.
    c = fit_correction(raw, raw + 40 + 15 * (-1.0) ** np.arange(k))
    assert c.method == INTERCEPT and c.slope == 1.0


def test_four_animals_never_get_a_slope():
    raw = np.linspace(450, 700, 4)
    assert fit_correction(raw, 0.5 * raw + 300).method == INTERCEPT


def test_loo_refits_use_the_same_rule_as_the_full_fit():
    """At k = 10 the full fit has a slope; each 9-animal LOO refit must too,
    else the residuals describe another correction (they were ~50 kg here)."""
    rng = np.random.default_rng(0)
    raw = np.linspace(450, 700, 10)
    c = fit_correction(raw, 0.5 * raw + 300 + rng.normal(0, 2, 10))
    assert c.method == SLOPE_AND_INTERCEPT
    assert c.half_width_kg < 10


def test_identical_or_nearly_identical_outputs_fit_no_slope():
    for raw in (np.full(12, 600.0), 600 + np.linspace(0, 0.01, 12)):
        c = fit_correction(raw, raw + np.linspace(-20, 20, 12))
        assert c.method == INTERCEPT and c.slope == 1.0


def test_missing_values_in_reference_data_are_refused():
    raw = np.linspace(500, 600, 12)
    with pytest.raises(ValueError, match="finite"):
        fit_correction(np.where(raw > 590, np.nan, raw), raw)


def test_correction_round_trips_through_a_dict():
    c = fit_correction(np.linspace(480, 680, 20), np.linspace(500, 690, 20), model_id="abc")
    back = HerdCorrection.from_dict(json.loads(json.dumps(c.to_dict())))
    assert back == c


# ---- the model keeps the whole correction (T01) -------------------------------------------
def _same(p, q):
    return (p.weight_kg, p.lower_kg, p.upper_kg, p.interval_status, p.reason) == (
        q.weight_kg, q.lower_kg, q.upper_kg, q.interval_status, q.reason
    )


@pytest.mark.parametrize("k", [5, 20])
def test_save_and_load_keep_the_weight_bounds_and_status(model, farm, table, tmp_path, k):
    c = model.calibrate_herd("farm", farm.iloc[:k])
    assert c.model_id == model.model_id and c.n_reference == k
    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = WeightModel.load(path)
    assert loaded.herd_corrections["farm"] == c
    rows = table.iloc[30:40]
    for p, q in zip(model.predict(rows, herd="farm"), loaded.predict(rows, herd="farm")):
        assert _same(p, q)
        if k < min_conformal_size():
            assert p.lower_kg is None and p.interval_status == INTERVAL_INSUFFICIENT and not p.in_operating_range
        else:
            assert p.upper_kg - p.lower_kg == pytest.approx(2 * c.half_width_kg)
            assert c.half_width_kg >= model.interval_half_width_kg
    model.herd_corrections.pop("farm")


def test_a_new_calibration_replaces_the_old_one(model, farm):
    model.calibrate_herd("farm", farm.iloc[:5])
    c = model.calibrate_herd("farm", farm.iloc[:20])
    assert model.herd_corrections["farm"] is c and c.n_reference == 20
    model.herd_corrections.pop("farm")


def test_repeated_reference_animals_are_refused(model, farm):
    rows = pd.concat([farm.iloc[:10], farm.iloc[:1]])
    with pytest.raises(ValueError, match="must not repeat"):
        model.calibrate_herd("farm", rows)


def test_an_unknown_herd_is_reported_not_silently_uncorrected(model, table):
    p = model.predict_row(table.iloc[3].to_dict(), herd="never-calibrated")
    assert not p.in_operating_range and "not calibrated" in p.reason
    assert p.weight_kg == pytest.approx(model.predict_row(table.iloc[3].to_dict()).weight_kg)


def test_a_correction_for_another_model_is_not_applied(model, farm, table):
    c = fit_correction(model.raw_predict(farm.iloc[:20]), farm["weight_kg"].to_numpy()[:20], model_id="other-model")
    p = model.predict_row(table.iloc[3].to_dict(), correction=c)
    assert STALE_CORRECTION in p.reason
    assert p.weight_kg == pytest.approx(model.predict_row(table.iloc[3].to_dict()).weight_kg)


def test_models_saved_by_the_old_version_load_with_legacy_corrections(model, table, tmp_path):
    """Old pickles stored (slope, intercept) and had no model id: the weight is
    still corrected, the lost width is not invented, and the operator is told."""
    state = dict(model.__dict__)
    state["herd_corrections"] = {"old-farm": (1.05, 12.0)}
    state.pop("model_id")
    legacy = object.__new__(WeightModel)
    legacy.__dict__.update(state)
    path = tmp_path / "old.joblib"
    joblib.dump(legacy, path)

    loaded = WeightModel.load(path)
    assert loaded.model_id  # filled in on load
    c = loaded.herd_corrections["old-farm"]
    assert c.interval_status == INTERVAL_LEGACY and c.n_reference == 0
    row = table.iloc[7].to_dict()
    p = loaded.predict_row(row, herd="old-farm")
    assert p.weight_kg == pytest.approx(1.05 * loaded.raw_predict(pd.DataFrame([row]))[0] + 12.0)
    assert p.lower_kg is None and "recalibrate" in p.reason
    assert loaded.card()["herd_corrections"]["old-farm"]["interval_status"] == INTERVAL_LEGACY


# ---- CLI end to end -------------------------------------------------------------------
def test_cli_calibrate_and_predict_keep_the_interval(model, farm, tmp_path, monkeypatch, capsys):
    from cattle3d import cli, pipeline

    by_name = {f"{aid}.ply": row for aid, row in zip(farm["animal_id"], farm.to_dict("records"))}

    def fake_features(views):
        return {k: v for k, v in by_name[next(iter(views.values())).name].items() if k not in ("weight_kg", "herd")}

    monkeypatch.setattr(pipeline, "features_from_files", fake_features)
    model_path = tmp_path / "m.joblib"
    fresh = WeightModel.load(_saved(model, tmp_path))
    fresh.save(model_path)
    ref = farm.iloc[:20]
    pd.DataFrame({"animal_id": ref["animal_id"], "left": ref["animal_id"] + ".ply", "right": ref["animal_id"] + ".ply",
                  "top": ref["animal_id"] + ".ply", "weight_kg": ref["weight_kg"]}).to_csv(tmp_path / "ref.csv", index=False)
    cli.main(["calibrate", "--model", str(model_path), "--herd", "farm", "--reference", str(tmp_path / "ref.csv")])
    out = capsys.readouterr().out
    assert "interval" in out
    cli.main(["predict", "--model", str(model_path), "--left", "a40.ply", "--right", "a40.ply", "--top", "a40.ply",
              "--herd", "farm"])
    shown = json.loads(capsys.readouterr().out)
    expected = WeightModel.load(model_path).predict_row(fake_features({"top": tmp_path / "a40.ply"}), herd="farm")
    assert shown["weight_kg"] == pytest.approx(expected.weight_kg)
    assert shown["upper_kg"] - shown["lower_kg"] == pytest.approx(expected.upper_kg - expected.lower_kg)
    assert shown["interval_status"] == INTERVAL_OK


def _saved(model, tmp_path):
    path = tmp_path / "base.joblib"
    model.save(path)
    return path


# ---- the API gives the same answer as the CLI ---------------------------------------------
def test_api_and_cli_give_the_same_weight_bounds_and_status(model, farm, tmp_path):
    pytest.importorskip("fastapi")
    from cattle3d.api.service import WeightService
    from cattle3d.api.store import Store

    cli_model = WeightModel.load(_saved(model, tmp_path))
    for k in (5, 20):
        service = WeightService(cli_model, Store(tmp_path / f"farm{k}.sqlite3"))
        herd = service.create_herd("farm")
        features = farm.drop(columns=["weight_kg", "herd", "animal_id"]).to_dict("records")
        for i in range(k):
            service.scan_from_features(herd.id, f"a{i}", features[i], float(farm["weight_kg"].iloc[i]))
        cal = service.calibrate(herd.id)
        c = cli_model.calibrate_herd(f"farm{k}", farm.iloc[:k])
        assert (cal.slope, cal.intercept_kg, cal.half_width_kg, cal.method, cal.model_id) == (
            pytest.approx(c.slope), pytest.approx(c.intercept_kg),
            None if c.half_width_kg is None else pytest.approx(c.half_width_kg), c.method, c.model_id,
        )
        for i in range(40, 45):
            scan = service.scan_from_features(herd.id, f"a{i}", features[i])
            p = cli_model.predict_row(features[i], herd=f"farm{k}")
            assert scan.weight_kg == pytest.approx(p.weight_kg)
            assert (scan.lower_kg is None) == (p.lower_kg is None)
            if p.lower_kg is not None:
                assert (scan.lower_kg, scan.upper_kg) == (pytest.approx(p.lower_kg), pytest.approx(p.upper_kg))
            else:
                assert scan.status == "flagged" and any("at least 9" in r for r in scan.reasons)


def test_old_databases_are_migrated(model, tmp_path):
    """A version-1 database: widths for fewer than 9 animals were the largest
    LOO residual, not an interval, so they are dropped; the others are kept."""
    from cattle3d.api.store import Store

    path = tmp_path / "old.sqlite3"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE herds (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, created_utc TEXT NOT NULL);
        CREATE TABLE calibrations (id INTEGER PRIMARY KEY, herd_id INTEGER NOT NULL REFERENCES herds(id),
            created_utc TEXT NOT NULL, slope REAL NOT NULL, intercept_kg REAL NOT NULL,
            n_reference INTEGER NOT NULL, half_width_kg REAL NOT NULL);
        INSERT INTO herds VALUES (1, 'north', '2026-01-01');
        INSERT INTO calibrations VALUES (1, 1, '2026-01-02', 1.0, 35.0, 5, 61.0);
        INSERT INTO calibrations VALUES (2, 1, '2026-01-03', 0.9, 80.0, 20, 47.0);
    """)
    db.close()
    store = Store(path)
    current = store.current_calibration(1)
    assert (current.half_width_kg, current.interval_method, current.method, current.model_id) == (
        47.0, "legacy-loo", "intercept+slope", None
    )
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert db.execute("SELECT half_width_kg FROM calibrations WHERE id = 1").fetchone()[0] is None
    Store(path)  # opening again is a no-op
    assert store.current_calibration(1) == current
