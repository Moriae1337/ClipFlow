import json
from copy import deepcopy

import pytest

from clipflow.animation.edit import revision
from clipflow.animation.model import Animation, catalog
from clipflow.animation.otio import read_timeline, timeline


def bundle():
    effects = [{"id": f"e{i}", "kind": k} for i, k in enumerate(catalog())]
    effects[0]["params"] = {"value": {"keys": [{"at": 0, "value": 0, "hold": True},
                                               {"at": .5, "value": 1}, {"at": 1, "value": .25}]}}
    effects[1]["mask"] = {"shape": "ellipse", "width": .65}
    effects[2]["mix"] = {"keys": [{"at": 0, "value": 0, "outgoing": {"value": .1}},
                                   {"at": 1, "value": 1}]}
    next(e for e in effects if e["kind"] == "grain")["seed"] = 2026
    effects[-1]["enabled"] = False
    plan = Animation(video="clip.mp4", source_start=1.2345, frames=60,
                     rate={"numerator": 30000, "denominator": 1001}, effects=effects)
    return plan, timeline(plan, "file:///example/clip.mp4", True)


def test_changes_and_loss():
    plan, data = bundle()
    assert revision(plan) == revision(read_timeline(data))
    new = deepcopy(data)
    clip = new["tracks"]["children"][0]["children"][0]
    clip["effects"][0]["metadata"]["ClipFlow"]["params"]["value"]["keys"][0]["value"] = .7
    changed = read_timeline(new)
    assert revision(plan) != revision(changed)
    assert changed.sample(0)[0]["params"]["value"] == .7
    assert changed.effects[1:] == plan.effects[1:]
    clip["effects"][0]["metadata"].clear()
    with pytest.raises(ValueError):
        read_timeline(new)
    clip["effects"].pop(0)
    with pytest.raises(ValueError, match="dropped"):
        read_timeline(new)


def test_external_otio_round_trip():
    otio = pytest.importorskip("opentimelineio")
    plan, data = bundle()
    native = otio.adapters.read_from_string(json.dumps(data), adapter_name="otio_json")
    assert len(native.tracks[0][0].effects) == 20
    assert native.duration().value == 60
    rewritten = json.loads(otio.adapters.write_to_string(native, adapter_name="otio_json"))
    assert revision(plan) == revision(read_timeline(rewritten))
