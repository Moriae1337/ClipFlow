
import inspect
from pathlib import Path

import pytest

from clipflow.interfaces.commands import generation as generation_commands
from clipflow.interfaces.commands import providers as command_providers
from clipflow.interfaces.parser import build_parser


def test_generate_has_one_catalog_path_and_no_old_mode_flags():
    args = build_parser().parse_args(['generate', '--video', 'source.mp4', '--audio', 'song.mp3', '--output', 'edit.mp4'])
    assert args.video == Path('source.mp4')
    assert args.duration == 40
    assert args.dialogue is False and args.transcript is None
    for name in ('mode', 'pacing', 'visual_planner', 'scene_descriptions', 'refine_visuals', 'no_cache'):
        assert not hasattr(args, name)
    with pytest.raises(SystemExit):
        build_parser().parse_args(['generate', '--video', 'source.mp4', '--audio', 'song.mp3', '--output', 'edit.mp4', '--mode', 'vlm'])


def test_mcp_has_no_parallel_editing_modes():
    from clipflow.application.mcp.jobs import EditJobs
    parameters = inspect.signature(EditJobs.start_edit).parameters
    assert parameters['dialogue'].default is False
    assert not {'pacing', 'scene_descriptions', 'visual_planner', 'refine_visuals', 'catalog_chapters', 'catalog_description_limit'} & parameters.keys()


from tests.test_catalog_edit import Provider, library, setup


def test_catalog_generation_reuses_ready_evidence_and_completed_stages(setup):
    from clipflow.application.generate import generate_edit
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    provider = Provider()
    options['provider'] = provider
    result = generate_edit(**options, max_model_dispatches=3)
    assert result['status'] == 'planned' and result['model_dispatches'] == 3
    resumed = generate_edit(**options, max_model_dispatches=3)
    assert resumed['status'] == 'planned' and resumed['new_model_dispatches'] == 0
    assert len(provider.requests) == 3




def test_existing_outputs_and_changed_preparation_fail_before_dispatch(setup):
    from clipflow.application.generate import generate_edit
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    provider = Provider()
    options['provider'] = provider
    options['output_path'].write_bytes(b'keep existing video')
    with pytest.raises(ValueError, match='overwrite'):
        generate_edit(**options, max_model_dispatches=3)
    assert not provider.requests
    assert options['output_path'].read_bytes() == b'keep existing video'



def test_preparation_failures_consume_the_durable_total_budget(setup, monkeypatch):
    from tests.test_mcp_bridge import Answer

    from clipflow.application import generate
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.inference import ModelRequest
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    provider = Provider()
    options['provider'] = provider
    with SourceCatalog(options['catalog_path']) as store:
        store.connection.execute('DELETE FROM shot_descriptions')
        store.connection.commit()
    def describe(source, catalog, model, **kwargs):
        model.generate(ModelRequest('prepare', {}, [], Answer))
    monkeypatch.setattr(generate, 'describe_source', describe)
    def fail(request):
        raise RuntimeError('transport failure')
    monkeypatch.setattr(provider, 'generate', fail)
    with pytest.raises(RuntimeError, match='transport failure'):
        generate.generate_edit(**options, max_model_dispatches=1)
    exhausted = generate.generate_edit(**options, max_model_dispatches=1)
    assert exhausted['status'] == 'budget_exhausted' and exhausted['model_dispatches'] == 1
    assert exhausted['new_model_dispatches'] == 0
    monkeypatch.setattr(provider, 'generate', lambda request: '{}')
    seen = []
    def plan(*args, **kwargs):
        seen.append(kwargs)
        return dict(status='planned', model_dispatches=1, new_model_dispatches=1)
    monkeypatch.setattr(generate, 'catalog_edit', plan)
    result = generate.generate_edit(**options, max_model_dispatches=4)
    assert seen[0]['max_model_dispatches'] == 2
    assert result['model_dispatches'] == 3 and result['new_model_dispatches'] == 2


def test_missing_encoder_fails_before_indexing_or_paid_requests(setup, monkeypatch):
    from clipflow.application import generate
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k not in ('chapter_count', 'encoder')}
    provider = Provider()
    def unavailable():
        raise ValueError('missing weights')
    monkeypatch.setattr(generate, 'LocalTextEncoder', unavailable)
    monkeypatch.setattr(generate, 'index_source', lambda *a: pytest.fail('Indexed before encoder validation'))
    with pytest.raises(ValueError, match='No model request'):
        generate.generate_edit(**options, provider=provider, max_model_dispatches=3)
    assert not provider.requests


def test_frozen_planning_rejects_corrupt_evidence_before_another_request(setup):
    from clipflow.application.generate import generate_edit
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    provider = Provider()
    options['provider'] = provider
    assert generate_edit(**options, max_model_dispatches=3)['status'] == 'planned'
    images = list((options['catalog_path'].parent / 'assets').glob('*.jpg'))
    assert images
    images[0].write_bytes(b'corrupt evidence')
    with pytest.raises(ValueError, match='evidence changed'):
        generate_edit(**options, max_model_dispatches=10)
    assert len(provider.requests) == 3


def test_progress_is_derived_and_cannot_overwrite_music(tmp_path, monkeypatch):
    from clipflow.interfaces import cli
    monkeypatch.setattr(command_providers, 'create_director_provider', lambda *a, **k: Provider())
    monkeypatch.setattr(generation_commands, 'generate_edit', lambda **k: pytest.fail('Generation started'))
    music = tmp_path / 'edit.progress.json'
    music.write_bytes(b'keep music')
    assert cli.main(['generate', '--video', 'source.mp4', '--audio', str(music),
                     '--output', str(tmp_path / 'edit.mp4')]) == 1
    assert music.read_bytes() == b'keep music'


def _block_selection(tmp_path, catalog_path, video_path, indexes=(0,)):
    import json

    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
    from clipflow.catalog import SourceCatalog, fingerprint_source
    with SourceCatalog(catalog_path) as store:
        snapshot = store.get_source_analysis(fingerprint_source(video_path), SOURCE_ANALYSIS_VERSION)
    block_map = tmp_path / 'block_map.json'
    block_map.write_text(json.dumps(dict(source_id=snapshot['source_id'], analysis_id=snapshot['analysis_id'],
                                         block_seconds=1.0, blocks=[])), encoding='utf-8')
    selection = tmp_path / 'block_selection.json'
    selection.write_text(json.dumps(dict(status='ready', block_map=str(block_map),
                                         selected_blocks=[dict(index=i) for i in indexes])), encoding='utf-8')
    return snapshot, block_map, selection


def test_block_selection_scopes_descriptions_and_edit(setup, monkeypatch, tmp_path):
    import json

    from clipflow.application import generate
    from clipflow.application.editing.block_selection import block_shot_ids
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    options['provider'] = Provider()
    snapshot, block_map, selection = _block_selection(tmp_path, options['catalog_path'], options['video_path'])
    expected = block_shot_ids(snapshot, json.loads(block_map.read_text(encoding='utf-8')), [0],
                              generate.MIN_HOLD_SECONDS + 1 / 30)
    assert expected and len(expected) < len(snapshot['shots'])
    options['duration'] = _usable(snapshot, expected) / 4
    described, planned = [], []
    monkeypatch.setattr(generate, 'has_ready_description', lambda *a: False)
    monkeypatch.setattr(generate, 'describe_source', lambda *a, **k: described.append(k))
    def plan(*args, **kwargs):
        planned.append(kwargs)
        return dict(status='planned', model_dispatches=0, new_model_dispatches=0)
    monkeypatch.setattr(generate, 'catalog_edit', plan)
    result = generate.generate_edit(**options, max_model_dispatches=3, block_selection_path=selection)
    assert described[0]['selected_shot_ids'] == expected and 'limit' not in described[0]
    assert planned[0]['shot_scope'] == expected
    assert 'source_warning' not in result
    ledger = json.loads(options['output_path'].with_suffix('.catalog-job').joinpath('preparation.json')
                        .read_text(encoding='utf-8'))
    assert 'block_selection_sha256' in ledger['identity']
    (tmp_path / 'other').mkdir()
    _, _, changed = _block_selection(tmp_path / 'other', options['catalog_path'], options['video_path'], (1,))
    with pytest.raises(ValueError, match='identity changed'):
        generate.generate_edit(**options, max_model_dispatches=3, block_selection_path=changed)


def test_a_voice_story_without_dialogue_is_rejected_before_any_work(setup, tmp_path):
    from clipflow.application import generate
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    provider = Provider()
    options['provider'] = provider
    _, _, selection = _block_selection(tmp_path, options['catalog_path'], options['video_path'])
    with pytest.raises(ValueError, match='voice story requires explicit dialogue'):
        generate.generate_edit(**options, max_model_dispatches=3, block_selection_path=selection,
                               voice_story=selection)
    assert not provider.requests
    assert not options['output_path'].with_suffix('.catalog-job').exists()


def _usable(snapshot, ids):
    from clipflow.application.generate import source_coverage
    return source_coverage([x for x in snapshot['shots'] if x['shot_id'] in set(ids)], 1.0)['usable_seconds']


@pytest.mark.parametrize('ratio', [2.0, 0.5])
def test_short_block_selection_warns_or_refuses_before_any_request(setup, monkeypatch, tmp_path, ratio):
    import json

    from clipflow.application import generate
    from clipflow.application.editing.block_selection import block_shot_ids
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    provider = Provider()
    options['provider'] = provider
    snapshot, block_map, selection = _block_selection(tmp_path, options['catalog_path'], options['video_path'])
    ids = block_shot_ids(snapshot, json.loads(block_map.read_text(encoding='utf-8')), [0],
                         generate.MIN_HOLD_SECONDS + 1 / 30)
    options['duration'] = _usable(snapshot, ids) / ratio
    described, messages = [], []
    monkeypatch.setattr(generate, 'has_ready_description', lambda *a: False)
    monkeypatch.setattr(generate, 'describe_source', lambda *a, **k: described.append(k))
    monkeypatch.setattr(generate, 'catalog_edit',
                        lambda *a, **k: dict(status='planned', model_dispatches=0, new_model_dispatches=0))
    run = lambda: generate.generate_edit(**options, max_model_dispatches=3, block_selection_path=selection,  # noqa: E731
                                         progress=lambda percent, message: messages.append(message))
    if ratio < 1:
        with pytest.raises(ValueError, match='usable footage'):
            run()
        assert not described and not provider.requests
        return
    warning = run()['source_warning']
    assert warning['ratio'] < generate.SOURCE_COVERAGE_TARGET and 'recommended 3x' in warning['message']
    assert warning['message'] in messages and described


def test_music_start_rejects_dialogue_before_any_work(setup):
    from clipflow.application import generate
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    provider = Provider()
    options['provider'] = provider
    with pytest.raises(ValueError, match='dialogue'):
        generate.generate_edit(**options, max_model_dispatches=3, dialogue=True, music_start=1.0)
    assert not provider.requests
