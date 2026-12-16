"""Check full-library candidate selection and isolated credit sheets."""

import numpy as np

from clipflow.application.editing.sfx_metadata import credits
from clipflow.application.editing.sfx_retrieval import Snapshot, hybrid_top
from clipflow.application.mcp.local_sfx import LocalSFX
from clipflow.application.mcp.workspace import Workspace


def test_join_and_filter(tmp_path):
    names = [f"sfx/{i}/same.wav" for i in range(12)]
    local = LocalSFX(Workspace(tmp_path), ["sfx"])
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.touch()
    table = tmp_path / "sfx/11/CREDITS.csv"
    header = "path,sound_id,author,license,tags,labels,title\n"
    table.write_text(header + "same.wav,7,Lee,CC0,storm;boom,Rolling_thunder,storm\n")
    (tmp_path / "sfx/10/CREDITS.csv").write_text(
        "path,keywords,caption_5\nsame.wav,rain;sky,heavy downpour\n../11/same.wav,sky,wrong\n"
    )
    snapshot = Snapshot(tuple(names), tuple(names), np.ones((12, 1)), (), (1, 1))
    vector = np.ones(1)

    def result(query, tags=None):
        records = credits(local, snapshot.paths)
        return [r for r, _ in hybrid_top(snapshot, vector, query, 5, records, tags)]

    assert result("heavy downpour")[0]["path"] == names[10]
    (hit,) = result("storm", ["ROLLING Thunder", "boom"])
    assert (hit["path"], hit["author"], hit["sound_id"], hit["license"]) == (names[11], "Lee", "7", "CC0")
    assert result("storm")[0]["path"] == names[11]
    assert result("sky", ["rain", "boom"]) == []
    table.write_text(header + "same.wav,8,Kim,CC0,wind,leaves,autumn\n")
    assert result("storm", ["boom"]) == []
    assert result("wind")[0]["sound_id"] == "8"
    table.write_text(header + "same.wav,8,Kim,CC0,wind,,\nsame.wav,9,Lee,CC0,wind,,\n")
    assert result("wind", ["wind"]) == []
    table.unlink()
    assert result("storm")[0]["path"] == names[0]
