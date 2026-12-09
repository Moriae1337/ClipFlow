"""Catalog orchestration conserves paid requests and completed work across resumes."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.catalog_fixtures import library
from tests.test_semantic_catalog_search import Encoder

from clipflow.contracts.music import BeatPoint, MusicAnalysis
from clipflow.interfaces.commands import generation as generation_commands
from clipflow.interfaces.commands import providers as command_providers


class Provider:
    name, model = 'fake', 'catalog-command'
    attempts = 2

    def __init__(self, short=False):
        self.requests = []
        self.short = short

    def generate(self, request):
        self.requests.append(request)
        kind = request.response_schema.__name__
        if kind == 'SequenceOutline':
            scenes = request.storyboard['scenes']
            count = 1 if self.short and len(self.requests) == 1 else 3
            return json.dumps(dict(status='ready', summary='Supported portrait', focus=['Blond man'], chapters=[dict(
                purpose='Show the portrait', duration_budget_seconds=4.5, needs=[dict(
                    purpose='Show the man', visual_query='Blond man raises hand',
                    supporting_shot_ids=[s['shot_id']]) for s in scenes[:count]])]))
        if kind == 'SearchVerification':
            return json.dumps(dict(decisions=[dict(p, seen=f"Frames of scene {p['scene_id']}", verdict='confirmed',
                                                   reason=f"Visible hand in scene {p['scene_id']}")
                                             for p in request.storyboard['pairs']]))
        if kind == 'AssemblyDecision':
            return json.dumps(dict(status='ready', proposal_index=0, summary='Whole portrait', reasons=[
                dict(part_index=i,purpose='Show the man',transition_reason='Continue the portrait')
                for i in range(3)]))
        raise AssertionError(kind)


@pytest.fixture
def setup(library, monkeypatch, tmp_path):
    from clipflow.application.editing import edit as module
    from clipflow.application.editing import preflight
    from clipflow.application.editing import planning as assemble_outline
    from clipflow.application.editing import timing as time_sequence
    inspect = lambda ids,shots,**k: {str(i):[(s.source_start,s.source_end)] for i,s in enumerate(shots)}
    for owner in (preflight, assemble_outline, time_sequence):
        monkeypatch.setattr(owner,'inspect_visual_sources',inspect)
    audio = tmp_path/'song.mp3'
    audio.write_bytes(b'audio')
    music = MusicAnalysis(file_path=str(audio),duration=30,bpm=120,best_start=10,best_end=20,
        beats=[BeatPoint(time=10+i*.5) for i in range(21)])
    monkeypatch.setattr(time_sequence,'analyze_music_with_activity',lambda *a,**k:SimpleNamespace(music=music))
    renders = []
    def render(plan,path):
        renders.append(plan)
        Path(path).write_bytes(b'rendered')
    monkeypatch.setattr(module,'render_preview',render)
    return module, dict(video_path=library[0],audio_path=audio,catalog_path=library[1],
        output_path=tmp_path/'edit.mp4',theme='Portrait',duration=4.5,chapter_count=1,encoder=Encoder()),renders


def test_one_command_and_resume_do_not_repeat_completed_paid_stages(setup):
    module,options,renders=setup
    provider=Provider()
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=3,render=True)
    assert result['status']=='rendered' and result['clips']==3
    assert result['model_dispatches']==3 and len(renders)==1
    resumed=module.catalog_edit(**options,provider=provider,max_model_dispatches=0,render=True)
    assert resumed['status']=='rendered' and resumed['new_model_dispatches']==0
    assert len(provider.requests)==3 and len(renders)==1
    assert Path(result['plan']).is_file() and Path(result['timing']).is_file()


def test_a_fast_edit_cuts_the_outline_shots_with_one_model_request(setup):
    # Live c00e: 31 requests in 22 min; the image check confirmed 52 of 71 cited shots and code the rest.
    module,options,renders=setup
    provider=Provider()
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=3,trust_outline=True)
    assert result['status']=='planned' and result['model_dispatches']==1
    assert [r.response_schema.__name__ for r in provider.requests]==['SequenceOutline']
    outline=json.loads(Path(options['output_path']).with_suffix('.catalog-job').joinpath('outline-0.json').read_text())
    cited=[n['supporting_shot_ids'][0] for c in outline['chapters'] for n in c['needs']]
    plan=json.loads(Path(result['plan']).read_text())
    assert len(plan['clips'])==3
    trusted=json.loads(Path(options['output_path']).with_suffix('.catalog-job').joinpath('trusted-0.json').read_text())
    assert [p['verified_shot_ids'] for p in trusted['parts']]==[[sid] for sid in cited]


@pytest.mark.parametrize("workers", [1, 4])
def test_catalog_inspections_receive_scene_workers(setup, monkeypatch, workers):
    from clipflow.application.editing import planning, preflight

    module, options, _ = setup
    calls = []

    def inspect(ids, shots, **kwargs):
        calls.append(kwargs["scene_workers"])
        return {str(i): [(s.source_start, s.source_end)] for i, s in enumerate(shots)}

    for owner in (planning, preflight):
        monkeypatch.setattr(owner, "inspect_visual_sources", inspect)
    result = module.catalog_edit(
        **options, provider=Provider(), max_model_dispatches=3, scene_workers=workers
    )
    assert result["status"] == "planned"
    # Preflight inspects; the verification-time and confirmed-only checks reuse its cached spans
    # (33c6c1bb: each chapter re-inspected the same scenes three times, ~80 s per chapter).
    assert calls == [workers]


def test_budget_is_durable_and_resumes_from_completed_outline(setup):
    module,options,_=setup
    provider=Provider()
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=1)
    assert result['status']=='budget_exhausted' and len(provider.requests)==1
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    assert result['status']=='planned' and len(provider.requests)==3
    assert result['new_model_dispatches']==2


def test_capacity_repair_precedes_paid_visual_checks(setup):
    module,options,_=setup
    provider=Provider(short=True)
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=4)
    assert result['status']=='planned'
    assert [r.response_schema.__name__ for r in provider.requests]==[
        'SequenceOutline','SequenceOutline','SearchVerification','AssemblyDecision']
    # The free supporting-shot check catches the one-shot outline before any search.
    assert 'gives at most 1.97 of 4.50 s' in provider.requests[1].storyboard['theme']


def test_changed_inputs_or_completed_artifacts_are_not_silently_reused(setup):
    module,options,_=setup
    provider=Provider()
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    with pytest.raises(ValueError,match='identity'):
        module.catalog_edit(**dict(options,theme='Another story'),provider=provider,max_model_dispatches=3)
    Path(result['plan']).write_text('{}')
    with pytest.raises(ValueError,match='changed|overwrite'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    assert len(provider.requests)==3


def test_failed_dispatch_consumes_budget_but_not_a_second_hidden_attempt(setup):
    module,options,_=setup
    class Broken(Provider):
        def generate(self,request):
            assert self.attempts==1
            self.requests.append(request)
            raise RuntimeError('provider unavailable')
    provider=Broken()
    with pytest.raises(RuntimeError,match='unavailable'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=1)
    assert provider.attempts==2
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=1)
    assert result['status']=='budget_exhausted' and len(provider.requests)==1


def test_zero_budget_and_disabled_repair_never_force_a_selection(setup):
    module,options,_=setup
    provider=Provider(short=True)
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=0,max_outline_repairs=0)
    assert result['status']=='budget_exhausted' and not provider.requests
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=1,max_outline_repairs=0)
    assert result['status']=='insufficient_capacity'
    assert [r.response_schema.__name__ for r in provider.requests]==['SequenceOutline']


def test_render_failure_can_resume_without_new_model_calls(setup,monkeypatch):
    module,options,renders=setup
    provider=Provider()
    original=module.render_preview
    monkeypatch.setattr(module,'render_preview',lambda *a:(_ for _ in ()).throw(RuntimeError('renderer unavailable')))
    with pytest.raises(RuntimeError,match='renderer unavailable'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=3,render=True)
    monkeypatch.setattr(module,'render_preview',original)
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=0,render=True)
    assert result['status']=='rendered' and len(provider.requests)==3 and len(renders)==1


def test_interrupted_timing_preserves_orphaned_sidecars_and_reuses_paid_stages(setup,monkeypatch):
    module,options,_=setup
    provider=Provider()
    original=module.time_sequence
    def interrupted(*args,**kwargs):
        original(*args,**kwargs)
        raise RuntimeError('interrupted after timing publication')
    monkeypatch.setattr(module,'time_sequence',interrupted)
    with pytest.raises(RuntimeError,match='interrupted'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    job=options['output_path'].with_suffix('.catalog-job')
    orphan=(job/'timed-0.edit_plan.json').read_bytes()
    monkeypatch.setattr(module,'time_sequence',original)
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=0)
    assert result['status']=='planned' and len(provider.requests)==3
    assert (job/'timed-0.edit_plan.json').read_bytes()==orphan
    assert (job/'timed-1.edit_plan.json').is_file()


def test_partial_final_publication_can_resume_without_replanning(setup,monkeypatch):
    module,options,_=setup
    provider=Provider()
    original=module.write_json_atomic
    def fail_timing(path,*args,**kwargs):
        if path==options['output_path'].with_suffix('.timing.json'):
            raise OSError('disk unavailable')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(module,'write_json_atomic',fail_timing)
    with pytest.raises(OSError,match='disk unavailable'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    monkeypatch.setattr(module,'write_json_atomic',original)
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=0)
    assert result['status']=='planned' and len(provider.requests)==3


def test_existing_outputs_and_wrong_audio_cache_fail_before_any_dispatch(setup,tmp_path):
    module,options,_=setup
    provider=Provider()
    cache=tmp_path/'wrong-audio.json'
    cache.write_text(json.dumps(dict(identity=dict(content_sha256='other-audio'))))
    with pytest.raises(ValueError,match='different audio'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=3,interpretation_path=cache)
    options['output_path'].write_bytes(b'valuable video')
    with pytest.raises(ValueError,match='overwrite'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    assert not provider.requests


def test_too_short_same_track_interpretation_is_rejected_before_paid_planning(setup,tmp_path):
    from clipflow.catalog import fingerprint_source
    module,options,_=setup
    provider=Provider()
    cache=tmp_path/'short.json'
    cache.write_text(json.dumps(dict(identity=dict(content_sha256=fingerprint_source(options['audio_path']),
        requested_start=10,requested_end=12,model='audio-model'))))
    with pytest.raises(ValueError,match='cover'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=3,interpretation_path=cache)
    assert not provider.requests


def test_exact_request_caches_can_build_a_new_job_with_zero_dispatches(setup):
    module,options,_=setup
    provider=Provider()
    module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    options['output_path']=options['output_path'].with_name('cached-edit.mp4')
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=0)
    assert result['status']=='planned' and result['model_dispatches']==0
    assert len(provider.requests)==3


def test_successful_raw_response_reaches_cache_before_post_dispatch_ledger_writes(setup,monkeypatch):
    from clipflow.application.editing import job
    module,options,_=setup
    provider=Provider()
    original=job.write_json_atomic
    state_path=options['output_path'].with_suffix('.catalog-job')/'state.json'
    def interrupt_after_response(path,value,**kwargs):
        if path==state_path and any(x['status']=='received' for x in value['attempts']):
            raise OSError('ledger unavailable after response')
        return original(path,value,**kwargs)
    monkeypatch.setattr(job,'write_json_atomic',interrupt_after_response)
    with pytest.raises(OSError,match='ledger unavailable'):
        module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    assert list((options['catalog_path'].parent/'sequence-outlines').glob('*.json'))
    monkeypatch.setattr(job,'write_json_atomic',original)
    result=module.catalog_edit(**options,provider=provider,max_model_dispatches=3)
    assert result['status']=='planned' and len(provider.requests)==3


def test_cli_routes_existing_catalog_and_explicit_budget(monkeypatch,tmp_path,capsys):
    from clipflow.application.editing import edit as module
    from clipflow.interfaces import cli
    seen=[]
    monkeypatch.setattr(command_providers, 'create_director_provider',lambda *a,**k:Provider())
    monkeypatch.setattr(generation_commands, 'generate_edit',lambda **k:seen.append(k) or dict(status='planned'))
    assert cli.main(['generate','--video','video.mp4','--audio','song.mp3',
        '--output',str(tmp_path/'edit.mp4'),'--theme','Portrait','--duration','40',
        '--max-model-dispatches','7','--render-preview'])==0
    assert seen[0]['max_model_dispatches']==7 and seen[0]['render'] is True
    assert json.loads(capsys.readouterr().out)['status']=='planned'



@pytest.mark.parametrize('status,code', [('draft_needs_review', 0), ('verified_capacity_short', 1)])
def test_cli_treats_a_review_draft_as_a_delivered_plan(monkeypatch, tmp_path, capsys, status, code):
    from clipflow.interfaces import cli
    monkeypatch.setattr(command_providers, 'create_director_provider', lambda *a, **k: Provider())
    monkeypatch.setattr(generation_commands, 'generate_edit', lambda **k: dict(status=status, review=[]))
    assert cli.main(['generate', '--video', 'video.mp4', '--audio', 'song.mp3',
        '--output', str(tmp_path / 'edit.mp4'), '--theme', 'Portrait', '--duration', '40']) == code
    assert json.loads(capsys.readouterr().out)['status'] == status

class ScopedProvider(Provider):
    def generate(self, request):
        if request.response_schema.__name__ == 'AssemblyDecision':
            self.requests.append(request)
            return json.dumps(dict(status='ready', proposal_index=0, summary='Whole portrait', reasons=[
                dict(part_index=i,purpose='Show the man',transition_reason='Continue the portrait')
                for i in range(2)]))
        return super().generate(request)


def test_shot_scope_keeps_outline_search_and_cuts_inside_the_scope(setup, library, monkeypatch):
    from clipflow.application.editing import retrieval
    module,options,_=setup
    ids=[s['shot_id'] for s in library[3]['shots']]
    scope=[ids[0],ids[2]]
    searched=[]
    real=retrieval.hybrid_search
    monkeypatch.setattr(retrieval,'hybrid_search',lambda *a,**k: searched.append((k['shot_ids'],k['min_similarity'])) or real(*a,**k))
    provider=ScopedProvider()
    result=module.catalog_edit(**dict(options,duration=3.0),provider=provider,max_model_dispatches=3,
                               shot_scope=scope)
    assert result['status']=='planned', result
    outline_request=provider.requests[0]
    # The model sees short IDs; source times show which catalog shots were offered.
    starts=[s['candidate']['source_start'] for s in library[3]['shots']]
    assert [s['source_start'] for s in outline_request.storyboard['scenes']]==[round(starts[0],2),round(starts[2],2)]
    # Text search runs over the scope; the outline's own picks are looked up only inside it.
    assert searched and all(sorted(s)==sorted(scope) for s, m in searched if m >= 0)
    assert all(set(s) <= set(scope) for s, m in searched if m < 0)
    plan=json.loads(Path(result['plan']).read_text(encoding='utf-8'))
    assert plan['clips'] and {c['source_start'] for c in plan['clips']} <= {0.0, 4.0}
    with pytest.raises(ValueError,match='identity'):
        module.catalog_edit(**dict(options,duration=3.0),provider=provider,shot_scope=[ids[0],ids[1]])


def test_shot_scope_and_prepared_outline_are_exclusive(setup,tmp_path):
    module,options,_=setup
    prepared=tmp_path/'prepared.json'
    prepared.write_text('{}')
    with pytest.raises(ValueError,match='either'):
        module.catalog_edit(**options,provider=Provider(),prepared_outline_path=prepared,shot_scope=['x'])


def test_fixed_music_window_places_the_edit_and_is_checked_before_requests(setup):
    module, options, _ = setup
    result = module.catalog_edit(**options, provider=Provider(), max_model_dispatches=3, music_start=12)
    assert result['status'] == 'planned'
    plan = json.loads(Path(result['plan']).read_text())
    assert (plan['music_start'], plan['music_end']) == pytest.approx((12, 16.5))
    provider = Provider()
    late = dict(options, output_path=options['output_path'].with_name('late.mp4'))
    with pytest.raises(ValueError, match='within'):
        module.catalog_edit(**late, provider=provider, max_model_dispatches=3, music_start=28)
    assert not provider.requests and not late['output_path'].with_suffix('.catalog-job').exists()


def test_fixed_window_preflight_revises_off_music_outline_then_allows_off_beat_cuts(setup, monkeypatch):
    from clipflow.application.editing import timing

    module, options, _ = setup
    # One event inside 12-16.5 s gives two on-beat slots for three shots, though raw capacity fits.
    music = MusicAnalysis(file_path=str(options['audio_path']), duration=30, bpm=120, best_start=10,
        best_end=20, beats=[BeatPoint(time=10), BeatPoint(time=13), BeatPoint(time=20)])
    monkeypatch.setattr(timing, 'analyze_music_with_activity', lambda *a, **k: SimpleNamespace(music=music))
    provider = Provider()
    result = module.catalog_edit(**options, provider=provider, max_model_dispatches=4, music_start=12)
    assert result['status'] == 'planned'
    assert [r.response_schema.__name__ for r in provider.requests] == [
        'SequenceOutline', 'SequenceOutline', 'SearchVerification', 'AssemblyDecision']
    assert 'capacity' in provider.requests[1].storyboard['theme'].lower()
    timing_report = json.loads(Path(result['timing']).read_text())
    assert timing_report['timing']['offbeat_cuts']



def test_capacity_feedback_names_a_long_eventless_intro(setup, monkeypatch):
    from clipflow.application.editing import timing

    module, options, _ = setup
    music = MusicAnalysis(file_path=str(options['audio_path']), duration=30, bpm=120, best_start=10,
        best_end=20, beats=[BeatPoint(time=10), BeatPoint(time=14), BeatPoint(time=20)])
    monkeypatch.setattr(timing, 'analyze_music_with_activity', lambda *a, **k: SimpleNamespace(music=music))
    provider = Provider()
    module.catalog_edit(**options, provider=provider, max_model_dispatches=4, music_start=12)
    assert 'no beat or onset for the first 2.00 s' in provider.requests[1].storyboard['theme']

def test_last_outline_with_untimed_preflight_goes_on_to_a_draft(setup, monkeypatch):
    module, options, _ = setup
    real = module._capacity_preflight

    def never_times(retrieved, database, output, **kw):
        real(retrieved, database, output, **kw)
        data = json.loads(Path(output).read_text(encoding='utf-8'))
        data.update(status='timing_infeasible', proposals=[], offbeat_feasible=False)
        Path(output).unlink()
        Path(output).write_text(json.dumps(data), encoding='utf-8')

    monkeypatch.setattr(module, '_capacity_preflight', never_times)
    provider = Provider()
    result = module.catalog_edit(**options, provider=provider, max_model_dispatches=4, music_start=12)
    # Footage suffices, only timing is in doubt: verify and hand over a draft instead of stopping.
    assert result['status'] == 'draft_needs_review'
    assert [r.response_schema.__name__ for r in provider.requests] == [
        'SequenceOutline', 'SequenceOutline', 'SearchVerification', 'AssemblyDecision']


def test_short_footage_stops_before_paid_checks_with_the_exact_shortfall(setup, monkeypatch):
    module, options, _ = setup
    real = module._capacity_preflight
    calls = []

    def short(retrieved, database, output, **kw):
        real(retrieved, database, output, **kw)
        calls.append(output)
        data = json.loads(Path(output).read_text(encoding='utf-8'))
        data.update(status='insufficient_capacity', proposals=[], max_distinct_capacity=4.0)
        Path(output).unlink()
        Path(output).write_text(json.dumps(data), encoding='utf-8')

    monkeypatch.setattr(module, '_capacity_preflight', short)
    provider = Provider()
    result = module.catalog_edit(**options, provider=provider, max_model_dispatches=4)
    assert (result['status'], result['stage'], result['max_distinct_capacity']) == ('insufficient_capacity', 'preflight', 4.0)
    # Each outline gets a free wide retry; no image checks are paid for.
    assert len(calls) == 4
    assert [r.response_schema.__name__ for r in provider.requests] == ['SequenceOutline', 'SequenceOutline']
    assert 'fill at most 4.00 of 4.50 s' in provider.requests[1].storyboard['theme']
    assert 'plan at least 4 needs' in provider.requests[1].storyboard['theme']


def test_exhausted_capacity_search_revises_the_outline(setup, monkeypatch):
    module, options, _ = setup
    real = module._capacity_preflight
    calls = []

    def first_exhausted(retrieved, database, output, **kw):
        real(retrieved, database, output, **kw)
        calls.append(output)
        if len(calls) == 1:
            data = json.loads(Path(output).read_text(encoding='utf-8'))
            data.update(status='search_budget_exhausted', proposals=[])
            Path(output).unlink()
            Path(output).write_text(json.dumps(data), encoding='utf-8')

    monkeypatch.setattr(module, '_capacity_preflight', first_exhausted)
    provider = Provider()
    result = module.catalog_edit(**options, provider=provider, max_model_dispatches=4)
    # Two outline preflights plus the confirmed-only check after verification.
    assert result['status'] == 'planned' and len(calls) == 3
    assert [r.response_schema.__name__ for r in provider.requests][:2] == ['SequenceOutline', 'SequenceOutline']


def _short_confirmed_capacity(module, monkeypatch, failing_outputs):
    real = module._capacity_preflight

    def short(retrieved, database, output, **kw):
        real(retrieved, database, output, **kw)
        if kw.get('confirmed_only') and Path(output).stem in failing_outputs:
            data = json.loads(Path(output).read_text(encoding='utf-8'))
            data.update(status='insufficient_capacity', proposals=[])
            Path(output).unlink()
            Path(output).write_text(json.dumps(data), encoding='utf-8')

    monkeypatch.setattr(module, '_capacity_preflight', short)


def test_short_verified_capacity_repairs_the_outline_with_feedback(setup, monkeypatch):
    module, options, _ = setup
    _short_confirmed_capacity(module, monkeypatch, {'verified-capacity-0'})
    provider = Provider()
    result = module.catalog_edit(**options, provider=provider, max_model_dispatches=8)
    assert result['status'] == 'planned'
    kinds = [r.response_schema.__name__ for r in provider.requests]
    # The fake repair repeats the same needs, so the identical verification request is a cache hit.
    assert kinds == ['SequenceOutline', 'SearchVerification', 'SequenceOutline', 'AssemblyDecision']
    assert 'Verified capacity feedback' in provider.requests[2].storyboard['theme']


def test_short_verified_capacity_without_repairs_left_publishes_a_full_draft(setup, monkeypatch):
    module, options, _ = setup
    _short_confirmed_capacity(module, monkeypatch, {'verified-capacity-0'})
    provider = Provider()
    result = module.catalog_edit(**options, provider=provider, max_model_dispatches=8, max_outline_repairs=0)
    assert result['status'] == 'draft_needs_review' and result['review'] == []
    assert Path(result['plan']).is_file() and result['duration'] == 4.5
    assert (Path(result['job']) / 'draft-assembly.json').is_file()


def test_draft_that_still_cannot_cover_the_song_stops_without_a_plan(setup, monkeypatch):
    module, options, _ = setup
    _short_confirmed_capacity(module, monkeypatch, {'verified-capacity-0'})
    from clipflow.application.editing import planning
    monkeypatch.setattr(planning, 'inspect_visual_sources', lambda ids, shots, **k:
        {str(i): [(s.source_start, s.source_start + .3)] for i, s in enumerate(shots)})
    # Assembly must measure differently from the preflight here, which the shared cache prevents.
    monkeypatch.setattr(planning, 'cached_safe_spans', lambda shots, *a, inspect, scene_workers:
        inspect(list(range(len(shots))), shots, scene_workers=scene_workers))
    result = module.catalog_edit(**options, provider=Provider(), max_model_dispatches=8, max_outline_repairs=0)
    assert (result['status'], result['stage']) == ('verified_capacity_short', 'assembly')
    assert 'plan' not in result and (Path(result['job']) / 'draft-assembly.json').is_file()



class RejectFirstNeed(Provider):
    def generate(self, request):
        if request.response_schema.__name__ == 'SearchVerification':
            self.requests.append(request)
            return json.dumps(dict(decisions=[
                dict(p, seen="Sampled frames", verdict='rejected' if p['query_index'] == 0 else 'confirmed', reason='Checked')
                for p in request.storyboard['pairs']]))
        return super().generate(request)


def test_a_rejected_outline_pick_is_kept_instead_of_a_draft_or_a_new_outline(setup):
    # Live cf04: the check rejected the outline's own picks and two voiced chapters lost their lines.
    module, options, _ = setup
    provider = RejectFirstNeed()
    result = module.catalog_edit(**options, provider=provider, max_model_dispatches=8)
    assert result['status'] == 'planned', result
    outlines = [r for r in provider.requests if r.response_schema.__name__ == 'SequenceOutline']
    assert len(outlines) == 1


def test_verified_repair_feedback_names_missing_seconds_thin_needs_rejected_shots_and_first_event(tmp_path):
    from clipflow.application.editing.preflight import verified_repair_feedback

    def shot(sid, start, end, verdict, reason=''):
        return dict(shot_id=sid, source_start=start, source_end=end, verdict=verdict, reason=reason)

    verified = tmp_path / 'verified.json'
    verified.write_text(json.dumps(dict(target_duration=5.0, parts=[
        dict(purpose='Show Mira towering over the assassin', candidates=[
            shot('a', 0, 1.0, 'confirmed'), shot('long', 10, 13.29, 'rejected', 'No tall man in frame.')]),
        dict(purpose='Show the assassin striking', candidates=[
            shot('b', 20, 21.42, 'confirmed'), shot('a', 0, 1.0, 'rejected', 'Already used elsewhere.')]),
    ])), encoding='utf-8')
    text = verified_repair_feedback(verified, dict(capacities=dict(a=1.0, b=1.42)), points=[0.0, 2.3, 2.8])
    assert 'confirmed 2.42 of 5.00 seconds; 2.58 seconds are missing' in text
    assert 'Show Mira towering over the assassin (1.00)' in text
    assert '3.29 s shot: No tall man in frame.' in text and 'Already used' not in text
    assert 'first 2.30 s' in text


def test_verified_repair_feedback_names_needs_without_a_shot_and_needs_sharing_one(tmp_path):
    from clipflow.application.editing.preflight import verified_repair_feedback

    def shot(sid, verdict):
        return dict(shot_id=sid, source_start=0, source_end=2.0, verdict=verdict, reason='')

    def feedback(parts, **extra):
        path = tmp_path / 'verified.json'
        path.write_text(json.dumps(dict(target_duration=3.0, parts=parts, **extra)), encoding='utf-8')
        return verified_repair_feedback(path, dict(capacities=dict(a=2.0, b=2.0)))

    text = feedback([dict(purpose='Show the landing', candidates=[shot('x', 'rejected')]),
                     dict(purpose='Show the kick', candidates=[shot('a', 'confirmed'), shot('b', 'confirmed')])])
    assert '1 needs have no confirmed shot' in text and 'Show the landing.' in text
    text = feedback([dict(purpose='Show the dive', verified_shot_ids=['a'], candidates=[shot('a', 'confirmed')]),
                     dict(purpose='Show the flight', verified_shot_ids=['a'], candidates=[shot('a', 'confirmed')])],
                    distinct_assignment_possible=False, shared_candidates=dict(a=[0, 1]))
    assert 'can only use the same shots' in text and 'Show the dive; Show the flight' in text
    assert 'no confirmed shot' not in text


def test_wide_retrieval_rescues_a_short_outline_without_a_new_outline(setup, monkeypatch):
    module, options, _ = setup
    real_check, real_retrieve = module._capacity_preflight, module.retrieve_outline
    widths, batches = [], []

    def first_short(retrieved, database, output, **kw):
        real_check(retrieved, database, output, **kw)
        if Path(output).name == 'capacity-0.json':
            data = json.loads(Path(output).read_text(encoding='utf-8'))
            data.update(status='insufficient_capacity', proposals=[], max_distinct_capacity=4.0)
            Path(output).unlink()
            Path(output).write_text(json.dumps(data), encoding='utf-8')

    def recording(*args, **kw):
        widths.append(kw.get('hits_per_need', 6))
        batches.append(kw.get('batch_size', 8))
        return real_retrieve(*args, **kw)

    monkeypatch.setattr(module, '_capacity_preflight', first_short)
    monkeypatch.setattr(module, 'retrieve_outline', recording)
    provider = Provider()
    result = module.catalog_edit(**options, provider=provider, max_model_dispatches=4)
    assert result['status'] == 'planned'
    # Preflight, free wide retry, then paid checks over the same wide list.
    assert widths == [6, 10, 10] and batches == [8, 8, 4]
    assert [r.response_schema.__name__ for r in provider.requests][:1] == ['SequenceOutline']
    assert sum(r.response_schema.__name__ == 'SequenceOutline' for r in provider.requests) == 1


def test_paid_checks_put_twelve_needs_on_one_sheet(setup, monkeypatch):
    module, options, _ = setup
    real_retrieve, batches = module.retrieve_outline, []

    def recording(*args, **kw):
        if kw.get('provider') is not None:
            batches.append(kw.get('batch_size'))
        return real_retrieve(*args, **kw)

    monkeypatch.setattr(module, 'retrieve_outline', recording)
    assert module.catalog_edit(**options, provider=Provider(), max_model_dispatches=4)['status'] == 'planned'
    assert batches == [12]


def test_best_music_window_pins_only_windows_timing_cannot_slide(monkeypatch):
    from clipflow.application.editing import timing

    seen = []
    music = MusicAnalysis(file_path='song.mp3', duration=60, bpm=120, best_start=21, best_end=41,
        beats=[BeatPoint(time=i * .5) for i in range(120)])
    monkeypatch.setattr(timing, 'analyze_music_with_activity',
                        lambda *a, **k: seen.append(k['target_window']) or SimpleNamespace(music=music))
    window = timing.best_music_window('song.mp3', 20)
    # The same window unpinned timing searches, with the whole song's beats for assembly.
    assert (window.best_start, window.best_end, len(window.beats)) == (21, 41, 120) and seen == [20]
    assert timing.best_music_window('song.mp3', 8) is None and seen == [20]


def test_an_edit_without_music_start_hands_assembly_the_window_timing_will_use(setup, monkeypatch):
    module, options, _ = setup
    music = MusicAnalysis(file_path=str(options['audio_path']), duration=30, bpm=120, best_start=12,
        best_end=16.5, beats=[BeatPoint(time=10 + i * .5) for i in range(21)])
    monkeypatch.setattr(module, 'best_music_window', lambda audio, duration: music)
    windows = []
    real = module.assemble_outline
    monkeypatch.setattr(module, 'assemble_outline',
                        lambda *a, **k: windows.append(k['music_window']) or real(*a, **k))
    result = module.catalog_edit(**options, provider=Provider(), max_model_dispatches=3)
    assert result['status'] == 'planned' and windows == [music]
    plan = json.loads(Path(result['plan']).read_text())
    assert (plan['music_start'], plan['music_end']) == pytest.approx((12, 16.5))


class TalkingProvider(Provider):
    """Image checks see every confirmed shot with a talking face."""

    def generate(self, request):
        answer = super().generate(request)
        if request.response_schema.__name__ == 'SearchVerification':
            data = json.loads(answer)
            for d in data['decisions']:
                d['talking_mouth'] = 'yes'
            answer = json.dumps(data)
        return answer


def test_a_music_edit_rejects_talking_faces_and_asks_for_quiet_shots(setup):
    module, options, _ = setup
    provider = TalkingProvider()
    result = module.catalog_edit(options.pop('video_path'), options.pop('audio_path'), options.pop('output_path'),
                                 provider=provider, max_model_dispatches=10, **options)
    job = Path(result['job'])
    quiet = json.loads((job / 'quiet-0.json').read_text(encoding='utf-8'))
    # Live b047597c: no voice plays in a music edit, so a talking face moved without its sound.
    assert {c['verdict'] for p in quiet['parts'] for c in p['candidates'] if c['verdict'] != 'not_checked'} == {'rejected'}
    assert all(p['verified_shot_ids'] == [] for p in quiet['parts'])
    # The outline gets a repair, and the last resort is a draft that may still use the shots.
    kinds = [r.response_schema.__name__ for r in provider.requests]
    assert kinds.count('SequenceOutline') == 2
    assert result['status'] == 'draft_needs_review'


def test_known_talking_shots_count_even_when_this_check_saw_none(setup):
    module, options, _ = setup
    provider = Provider()
    seen = []

    def known():
        seen.append(True)
        return set()

    result = module.catalog_edit(options.pop('video_path'), options.pop('audio_path'), options.pop('output_path'),
                                 provider=provider, max_model_dispatches=10, known_talking=known, **options)
    assert seen and result['status'] in ('planned', 'rendered')
