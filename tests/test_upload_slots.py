"""Every way three clouds can land in the three upload slots.

The public datasets name the three views of a capture alike (``cloud.ply`` in
CowDatabase2, ``22.ply`` in CowDatabase) and all frames have the same size, so
choosing files one at a time makes it easy to put the same file into two slots
or to swap left and right. Before the slot checks such uploads were reported as
"views of different animals". A correct upload must be handled as before; each
mix-up of one capture must be named, and nothing is stored for it.
"""

import itertools

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from cattle3d.api.app import create_app
from cattle3d.api.service import MIXED_VIEWS, SWAPPED_SIDES, WeightService
from cattle3d.api.store import Store
from cattle3d.geometry.rig import Rig
from cattle3d.geometry.segment import seen_from_above
from cattle3d.pipeline import features_from_clouds
from cattle3d.types import OrganizedCloud, View
from tests.conftest import STATION_TRUNK, station_rig_matrices, station_scenes
from tests.test_api import AUTH, KEY, _files, _herd, _ply, client, model, plys, table  # noqa: F401

VIEWS = ("left", "right", "top")
# Which camera's cloud lands in the left, right and top slot: 27 ways, one right.
ASSIGNMENTS = list(itertools.product(VIEWS, repeat=3))


@pytest.fixture(params=["station", "new farm"])
def farm(request, model, tmp_path):  # noqa: F811
    """A farm whose station calibration is known (as the demo farms), and a
    new farm without one."""
    service = WeightService(model, Store(tmp_path / "farm.sqlite3"), extract=features_from_clouds)
    c = TestClient(create_app(service, api_key=KEY))
    herd = _herd(c)
    if request.param == "station":
        service.station_rigs[herd] = Rig({View(v): m for v, m in station_rig_matrices().items()})
    return c, herd, request.param == "station"


def _upload(c, herd, slots: dict[str, bytes], tag="UA-1"):
    return c.post(f"/v1/herds/{herd}/scans", data={"animal_tag": tag, "preview": "true"}, files=_files(slots),
                  headers=AUTH)


def _expected_error(left: str, right: str, top: str) -> str | None:
    slots = {"left": left, "right": right, "top": top}
    for a, b in itertools.combinations(VIEWS, 2):
        if slots[a] == slots[b]:
            return f"the {a} and {b} clouds are the same file: each slot needs the cloud of its own camera"
    if top != "top":
        where = next(slot for slot, cloud in slots.items() if cloud == "top")
        return f"the cloud in the top slot was taken by a side camera; the top camera's cloud is in the {where} slot"
    return None


def test_the_right_slots_give_one_animal(farm, plys):  # noqa: F811
    c, herd, station = farm
    r = _upload(c, herd, plys)
    assert r.status_code == 201, r.text
    assert MIXED_VIEWS not in r.json()["reasons"]
    agreement = r.json()["preview"]["view_agreement"]
    assert (agreement is not None and agreement["same_animal"]) if station else agreement is None


@pytest.mark.parametrize("assignment", [a for a in ASSIGNMENTS if a != VIEWS], ids="-".join)
def test_every_slot_mix_up_is_named(farm, plys, assignment):  # noqa: F811
    c, herd, station = farm
    r = _upload(c, herd, {slot: plys[cloud] for slot, cloud in zip(VIEWS, assignment)})
    expected = _expected_error(*assignment)
    if expected is None:  # left and right swapped
        if station:
            assert r.status_code == 422 and r.json()["detail"] == SWAPPED_SIDES
        else:  # nothing to check against, and the weight does not depend on the side order
            assert r.status_code == 201, r.text
            assert r.json()["weight_kg"] == _upload(c, herd, plys, "UA-2").json()["weight_kg"]
            return
    else:
        assert r.status_code == 422 and r.json()["detail"] == expected
    assert c.get(f"/v1/herds/{herd}", headers=AUTH).json()["scans_by_status"] == {}  # nothing stored


def test_a_file_chosen_twice_is_caught_with_any_extractor(client, plys):  # noqa: F811
    herd = _herd(client)
    r = client.post(f"/v1/herds/{herd}/scans", data={"animal_tag": "UA-1"},
                    files=_files({**plys, "right": plys["left"]}), headers=AUTH)
    assert r.status_code == 422 and r.json()["detail"].startswith("the left and right clouds are the same file")


def test_another_animal_in_a_side_slot_is_not_taken_for_a_swap(farm, plys):  # noqa: F811
    c, herd, station = farm
    if not station:
        pytest.skip("without a station calibration nothing tells animals apart")
    other = station_scenes(trunk=STATION_TRUNK + [0.0, -0.35, 0.0])  # stands 35 cm further left
    r = _upload(c, herd, {**plys, "left": _ply(other["left"])})
    assert r.status_code == 201, r.text
    assert MIXED_VIEWS in r.json()["reasons"] or r.json()["status"] == "refused"


def test_the_camera_of_a_cloud_is_told_by_its_floor():
    clouds = {v: OrganizedCloud(scene) for v, scene in station_scenes().items()}
    assert [seen_from_above(clouds[v]) for v in VIEWS] == [False, False, True]
    assert seen_from_above(OrganizedCloud(np.zeros((424, 512, 3)))) is None  # nothing in range: segmentation refuses
