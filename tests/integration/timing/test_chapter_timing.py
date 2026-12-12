"""Selected chapter assemblies compile to music clocks without losing the ending."""

import json
from types import SimpleNamespace

import pytest

from clipflow.contracts.music import MusicAnalysis, BeatPoint
from tests.helpers.catalog_fixtures import library as library
from tests.integration.editing.test_assemble_outline import candidates as candidates


def test_forty_seconds_preserves_twenty_shots_and_four_chapters():
    from clipflow.planning import time_ordered_sequence
    music=MusicAnalysis(file_path="song.mp3",duration=60,bpm=120,best_start=10,best_end=50,
        beats=[BeatPoint(time=10+i*.5) for i in range(81)])
    r=time_ordered_sequence(music,[[(i*3,i*3+2.2)] for i in range(20)],duration=40,
        fixed_start=10,chapter_indices=[i//5 for i in range(20)],chapter_durations=[10,10,10,10])
    assert len(r["placements"])==20 and len(r["chapters"])==4
    assert r["boundaries"][0]==10 and r["boundaries"][-1]==50
    assert [c["actual_duration"] for c in r["chapters"]]==pytest.approx([10]*4)
    assert r["chapters"][-1]["part_indices"]==list(range(15,20))


class Selector:
    name,model="fake","chapter-timing"
    def generate(self,request):
        return json.dumps(dict(status="ready",proposal_index=0,summary="Complete portrait",reasons=[
            dict(part_index=i,purpose="Show the requested need",transition_reason="Continue the whole portrait")
            for i in range(3)]))


def assembled(library,candidates):
    from clipflow.application.editing.planning import assemble_outline
    assemble_outline(candidates,library[1],output_path=library[2],provider=Selector(),max_model_dispatches=1)
    return library[2]


def test_selected_assembly_flows_into_standard_edit_plan(library,candidates,tmp_path,monkeypatch):
    from clipflow.application.editing import timing as module
    sequence=assembled(library,candidates)
    audio=tmp_path/"song.mp3"
    audio.write_bytes(b"audio")
    music=MusicAnalysis(file_path=str(audio),duration=30,bpm=120,best_start=10,best_end=20,
        beats=[BeatPoint(time=10+i*.5) for i in range(21)])
    monkeypatch.setattr(module,"inspect_visual_sources",lambda ids,shots,**k:
        {str(i):[(s.source_start,s.source_end)] for i,s in enumerate(shots)})
    monkeypatch.setattr(module,"analyze_music_with_activity",lambda *a,**k:SimpleNamespace(music=music))
    renders=[]
    monkeypatch.setattr(module,"render_preview",lambda plan,path:renders.append(plan))
    result=module.time_sequence(sequence,audio,tmp_path/"timed.mp4",catalog_path=library[1],duration=4.5,render=True)
    report=json.loads(open(result["timing"]).read())
    assert len(renders)==1 and len(renders[0].clips)==3
    assert len(report["chapter_timing"])==3
    assert sum(c["actual_duration"] for c in report["chapter_timing"])==pytest.approx(4.5)
    assert result["model_dispatches"]==0
    assert not renders[0].dialogue_overlays


def test_missing_ending_or_invalid_budget_fails_before_any_pacing_request(library,candidates,tmp_path):
    from clipflow.application.editing.timing import time_sequence
    sequence=assembled(library,candidates)
    original=json.loads(sequence.read_text())
    changed=dict(original,chapter_durations=[1,1,1])
    sequence.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="budgets"):
        time_sequence(sequence,"unused.mp3",tmp_path/"bad.mp4",catalog_path=library[1],duration=4.5)
    changed=dict(original,shots=original["shots"][:-1])
    sequence.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match="retain every chapter"):
        time_sequence(sequence,"unused.mp3",tmp_path/"bad2.mp4",catalog_path=library[1],duration=4.5)
