from clipflow.application.editing import dialogue_timing


class Catalog:
    def __init__(self, path):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def descriptions_for(self, shot_id):
        return [] if shot_id.endswith("x") else [dict(status="ready")]


def snapshot(count):
    # Shot i covers source seconds 2i..2i+2; every tenth shot has no description.
    return dict(shots=[dict(shot_id=f"{i}" + ("x" if i % 10 == 9 else ""),
                            candidate=dict(source_start=2.0 * i, source_end=2.0 * i + 2)) for i in range(count)])


def test_large_catalogs_keep_the_described_shots_nearest_the_lines(monkeypatch):
    monkeypatch.setattr(dialogue_timing, "SourceCatalog", Catalog)
    line = dict(source_start=201.0, source_end=203.5)  # inside shots 100 and 101
    scope = dialogue_timing.voice_episode_shots("catalog.sqlite3", snapshot(300), [line], limit=10)
    assert scope[:2] == ["100", "101"]
    assert len(scope) == 10 and not any(s.endswith("x") for s in scope)
    assert {int(s) for s in scope} == {96, 97, 98, 100, 101, 102, 103, 104, 105, 106}


def test_small_catalogs_keep_the_whole_catalog(monkeypatch):
    monkeypatch.setattr(dialogue_timing, "SourceCatalog", Catalog)
    line = dict(source_start=1.0, source_end=2.0)
    assert dialogue_timing.voice_episode_shots("catalog.sqlite3", snapshot(11), [line], limit=10) is None
