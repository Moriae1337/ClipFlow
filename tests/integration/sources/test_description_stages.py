"""Cache identity, batch publication and failure boundaries with fake providers."""

import json
from types import SimpleNamespace

import pytest

from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.scenes import vlm as descriptions


def observed(index):
    return dict(scene_id=index, subject="Bird", action="Motion ambiguous",
                final_visible_state="On a branch", action_completion="uncertain", uncertainty="")


def inputs():
    candidates = [CandidateSegment(asset_id="v", file_path="fake", source_start=i,
                                    source_end=i + 1.234567) for i in range(3)]
    return candidates, [SceneCard(i, f"image-{i}".encode(), "image/jpeg") for i in [2, 0, 1]]


class Cache:
    def __init__(self, events):
        self.values = {}
        self.events = events

    def read_description(self, key):
        self.events.append(("read", key))
        return self.values.get(key)

    def write_description(self, key, value):
        self.events.append(("write", key))
        self.values[key] = value


class Provider:
    name = "fake"
    model = "model-a"

    def __init__(self, events, transform=None):
        self.events = events
        self.requests = []
        self.transform = transform

    def generate(self, request):
        self.requests.append(request)
        ids = [card.candidate_index for card in request.scene_cards]
        self.events.append(("generate", ids))
        result = [observed(i) for i in reversed(ids)]
        if self.transform:
            result = self.transform(result)
        return json.dumps({"descriptions": result})


def test_cache_reads_precede_batches_and_provider_order_is_retained_in_writes():
    events = []
    cache, provider = Cache(events), Provider(events)
    candidates, cards = inputs()
    service = descriptions.SceneDescriber(provider, batch_size=2, cache=cache)
    assert [item.scene_id for item in service.describe(candidates, cards)] == [0, 1, 2]
    keys = [event[1] for event in events[:3]]
    assert events == [("read", key) for key in keys] + [
        ("generate", [0, 1]), ("write", keys[1]), ("write", keys[0]),
        ("generate", [2]), ("write", keys[2]),
    ]
    assert all("scene_id" not in value for value in cache.values.values())
    events.clear()
    assert [item.scene_id for item in service.describe(candidates, cards)] == [0, 1, 2]
    assert events == [("read", key) for key in keys]


def test_corrupt_cached_description_regenerates_only_its_candidate():
    events = []
    cache, provider = Cache(events), Provider(events)
    candidates, cards = inputs()
    service = descriptions.SceneDescriber(provider, cache=cache)
    service.describe(candidates, cards)
    key = next(iter(cache.values))
    cache.values[key] = {"subject": ""}
    events.clear()
    service.describe(candidates, cards)
    assert [event for event in events if event[0] == "generate"] == [("generate", [2])]


def test_refresh_skips_reads_and_preserves_keys():
    events = []
    cache, provider = Cache(events), Provider(events)
    candidates, cards = inputs()
    descriptions.SceneDescriber(provider, cache=cache).describe(candidates, cards)
    keys = set(cache.values)
    events.clear()
    descriptions.SceneDescriber(provider, cache=cache, refresh=True).describe(candidates, cards)
    assert all(event[0] != "read" for event in events)
    assert {event[1] for event in events if event[0] == "write"} == keys


@pytest.mark.parametrize("transform", [
    lambda result: result[:-1],
    lambda result: [result[0], result[0]],
    lambda result: [{**result[0], "scene_id": 90}, result[1]],
])
def test_invalid_scene_coverage_does_not_publish_any_part_of_batch(transform):
    events = []
    cache, provider = Cache(events), Provider(events, transform)
    with pytest.raises(ValueError, match="missing, duplicate or unknown scene IDs"):
        descriptions.SceneDescriber(provider, cache=cache).describe(*inputs())
    assert cache.values == {}
    assert not any(event[0] == "write" for event in events)


def test_failed_second_batch_keeps_successfully_published_first_batch():
    events = []
    cache, provider = Cache(events), Provider(events)
    original_generate = provider.generate

    def generate(request):
        if len(provider.requests) == 1:
            raise RuntimeError("provider failed")
        return original_generate(request)

    provider.generate = generate
    with pytest.raises(RuntimeError, match="provider failed"):
        descriptions.SceneDescriber(provider, batch_size=2, cache=cache).describe(*inputs())
    assert len(cache.values) == 2
    assert [event[0] for event in events] == ["read", "read", "read", "generate", "write", "write"]


def test_cache_identity_ignores_scene_id_but_uses_global_prompt(monkeypatch):
    candidates, cards = inputs()
    card = cards[1]
    provider = SimpleNamespace(name="fake", model="model")
    metadata = {"scene_id": 0, "duration": 1.235, "card_layout": "layout", "sample_times": [.1]}
    key = descriptions._description_cache_key(provider, candidates[0], card, metadata)
    assert key == descriptions._description_cache_key(provider, candidates[0], card, {**metadata, "scene_id": 4})
    monkeypatch.setattr(descriptions, "DESCRIPTION_PROMPT", "patched prompt")
    assert key != descriptions._description_cache_key(provider, candidates[0], card, metadata)
    events = []
    fake = Provider(events)
    descriptions.SceneDescriber(fake).describe(*inputs())
    assert fake.requests[0].system_prompt == "patched prompt"


@pytest.mark.parametrize("sample_times,layout", [
    (None, "Left=start, center=peak motion or midpoint, right=end."),
    ([[.1], [1.1], [2.1]], "Chronological grid: left to right, then top to bottom. "
     "Labels are source timestamps in seconds. Ignore blank padding."),
])
def test_request_metadata_keeps_rounded_duration_and_sample_layout(sample_times, layout):
    provider = Provider([])
    descriptions.SceneDescriber(provider).describe(*inputs(), sample_times)
    scenes = provider.requests[0].storyboard["scenes"]
    assert scenes == [dict(scene_id=i, duration=1.235, card_layout=layout,
                           sample_times=sample_times[i] if sample_times is not None else None)
                      for i in range(3)]
