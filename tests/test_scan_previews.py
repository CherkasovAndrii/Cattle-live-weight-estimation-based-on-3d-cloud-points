"""What the cameras saw is kept with each scan, so the animal's history can
show the 3-D model of an earlier weighing, built from the points uploaded then."""

import sqlite3

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from cattle3d.api.app import create_app
from cattle3d.api.service import WeightService
from cattle3d.api.store import NewScan, Store
from cattle3d.geometry.rig import Rig
from cattle3d.pipeline import features_from_clouds
from cattle3d.types import View
from tests.conftest import plane_hit, render_depth, station_rig_matrices
from tests.test_api import AUTH, KEY, _files, _herd, _ply, _scan, client, model, plys, table  # noqa: F401


@pytest.fixture
def station(model, tmp_path):  # noqa: F811
    """A farm whose station calibration is known, as the demo farms."""
    service = WeightService(model, Store(tmp_path / "station.sqlite3"), extract=features_from_clouds)
    c = TestClient(create_app(service, api_key=KEY))
    herd = _herd(c)
    service.station_rigs[herd] = Rig({View(v): m for v, m in station_rig_matrices().items()})
    return c, herd


def _preview(c, scan_id):
    return c.get(f"/v1/scans/{scan_id}/preview", headers=AUTH)


def test_the_history_shows_what_the_weighing_showed(station, plys):  # noqa: F811
    c, herd = station
    r = c.post(f"/v1/herds/{herd}/scans", data={"animal_tag": "UA-1", "preview": "true"}, files=_files(plys),
               headers=AUTH)
    assert r.status_code == 201, r.text
    shown = r.json()["preview"]
    kept = _preview(c, r.json()["id"])
    assert kept.status_code == 200
    assert kept.json() == {k: v for k, v in shown.items() if k != "timing_ms"}  # the same points, not rebuilt
    assert kept.json()["views_merged"] and set(kept.json()["view_order"]) == {"left", "right", "top"}


def test_a_scan_keeps_its_preview_even_when_none_was_asked_for(station, plys):  # noqa: F811
    c, herd = station
    scan = _scan(c, herd, plys, "UA-1")
    kept = _preview(c, scan["id"]).json()
    assert kept["n_points"] > 1_000 and set(kept["views"]) == {"left", "right", "top"}


def test_scans_without_a_preview_say_so(station, client, plys):  # noqa: F811
    c, herd = station
    empty = _ply(render_depth([plane_hit([0, 0, -1], 3.0)]))
    refused = c.post(f"/v1/herds/{herd}/scans", data={"animal_tag": "UA-1"}, files=_files({**plys, "top": empty}),
                     headers=AUTH).json()
    assert refused["status"] == "refused"  # no animal in the top view: nothing to show
    assert _preview(c, refused["id"]).status_code == 404
    assert _preview(c, refused["id"]).json()["detail"] == f"scan {refused['id']} has no stored preview"
    assert _preview(c, 999).json()["detail"] == "scan 999 not found"

    features_only = _scan(client, _herd(client), plys, "UA-2")  # extracted elsewhere, no views to show
    assert _preview(client, features_only["id"]).status_code == 404


def _new(tag: str) -> NewScan:
    return NewScan(1, tag, "trusted", [], 600.0, 600.0, 560.0, 640.0, None, None, "test")


def test_only_the_latest_previews_of_an_animal_are_kept(tmp_path):
    store = Store(tmp_path / "farm.sqlite3", previews_per_animal=2)
    with sqlite3.connect(store.path) as db:
        db.execute("INSERT INTO herds (id, name, created_utc) VALUES (1, 'North barn', 'now')")
    first, second, third = (store.add_scan(_new("UA-1"), {"n": n}) for n in range(3))
    other = store.add_scan(_new("UA-2"), {"n": 9})
    assert store.preview(first.id) is None  # dropped: UA-1 has two newer scans
    assert [store.preview(s.id) for s in (second, third, other)] == [{"n": 1}, {"n": 2}, {"n": 9}]
    assert store.scan(first.id) is not None  # the scan itself stays


def test_a_database_from_before_previews_gets_the_table(tmp_path):
    path = tmp_path / "farm.sqlite3"
    store = Store(path)
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO herds (id, name, created_utc) VALUES (1, 'North barn', 'now')")
    old = store.add_scan(_new("UA-1"))
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE scan_previews")
    reopened = Store(path)
    assert reopened.preview(old.id) is None
    assert reopened.preview(reopened.add_scan(_new("UA-1"), {"n": 1}).id) == {"n": 1}
