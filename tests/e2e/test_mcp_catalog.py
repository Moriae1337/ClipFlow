"""Connected agents can drive the real catalog workflow without inference APIs."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.helpers.catalog_fixtures import library as library
from tests.e2e.test_catalog_edit import Provider, setup as setup
from tests.integration.catalog.test_semantic_catalog_search import Encoder



def submit_seen(jobs, job_id, request_id, response):
    """Hand out every scene card of the request, as an agent viewing it would, then submit."""
    for card in jobs.request(job_id, request_id).get("scene_cards", []):
        jobs.card(job_id, request_id, card["scene_id"])
    return jobs.submit(job_id, request_id, response)

def wait(jobs, job_id):
    stop=time.monotonic()+8
    while time.monotonic()<stop:
        state=jobs.status(job_id,wait_seconds=.02)
        if state['state'] in ('awaiting_model','completed','failed','cancelled'):
            return state
    pytest.fail('MCP catalog job did not advance')


def test_real_catalog_pipeline_uses_connected_requests_and_existing_render_protocol(setup,monkeypatch,tmp_path):
    from clipflow.application.editing import retrieval as retrieve_outline
    from clipflow.application.mcp import operations
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    module,options,_=setup
    from clipflow.application import generate
    monkeypatch.setattr(generate, "LocalTextEncoder", Encoder)
    def forbid_http(*args, **kwargs):
        pytest.fail("Unexpected HTTP connection during connected-agent edit")

    monkeypatch.setattr("http.client.HTTPConnection.connect", forbid_http)
    monkeypatch.setattr("http.client.HTTPSConnection.connect", forbid_http)
    monkeypatch.setattr(retrieve_outline,'LocalTextEncoder',Encoder)
    def render(plan,path):
        Path(path).write_bytes(b'preview')
        return path
    monkeypatch.setattr(operations,'render_preview',render)
    provider=Provider()
    jobs=EditJobs(Workspace(tmp_path))
    try:
        started=jobs.start_edit([str(options['video_path'])],str(options['audio_path']),
            brief='Portrait',duration=4.5,catalog_path=str(options['catalog_path']),
            max_model_requests=3)
        job_id=started['job_id']
        for _ in range(3):
            assert wait(jobs,job_id)['state']=='awaiting_model'
            pending=jobs.request(job_id)
            for card in pending['scene_cards']:
                assert jobs.card(job_id,pending['request_id'],card['scene_id']).image_bytes
            response=provider.generate(SimpleNamespace(storyboard=pending['storyboard'],
                response_schema=SimpleNamespace(__name__=pending['response_schema']['title'])))
            submit_seen(jobs, job_id, pending['request_id'],response)
        finished=wait(jobs,job_id)
        assert finished['state']=='completed',finished
        assert json.loads(Path(finished['outputs']['plan']).read_text())['clips']
        assert Path(finished['outputs']['catalog_timing']).is_file()
        assert 'draft_review' not in finished['outputs'] and 'draft' not in finished['message']
        assert len(provider.requests)==3
        assert jobs._jobs[job_id].model.model.endswith(job_id)
        jobs.render(job_id)
        rendered=wait(jobs,job_id)
        assert rendered['state']=='completed' and Path(rendered['outputs']['preview']).read_bytes()==b'preview'
    finally:
        jobs.close()



def test_mcp_publishes_a_review_draft_that_after_effects_can_import(setup, monkeypatch, tmp_path):
    from clipflow.application.editing import retrieval as retrieve_outline
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.application import generate
    from tests.e2e.test_catalog_edit import _short_confirmed_capacity
    module, options, _ = setup
    _short_confirmed_capacity(module, monkeypatch, {'verified-capacity-0', 'verified-capacity-1'})
    monkeypatch.setattr(generate, 'LocalTextEncoder', Encoder)
    monkeypatch.setattr(retrieve_outline, 'LocalTextEncoder', Encoder)
    provider = Provider()
    jobs = EditJobs(Workspace(tmp_path))
    try:
        job_id = jobs.start_edit([str(options['video_path'])], str(options['audio_path']), brief='Portrait',
            duration=4.5, catalog_path=str(options['catalog_path']), max_model_requests=8)['job_id']
        while (state := wait(jobs, job_id))['state'] == 'awaiting_model':
            pending = jobs.request(job_id)
            submit_seen(jobs, job_id, pending['request_id'], provider.generate(SimpleNamespace(
                storyboard=pending['storyboard'],
                response_schema=SimpleNamespace(__name__=pending['response_schema']['title']))))
        assert state['state'] == 'completed', state
        assert state['message'] == 'Generate completed as a draft: 0 shot(s) need review'
        report = json.loads(Path(state['outputs']['draft_review']).read_text())
        assert report['status'] == 'draft_needs_review' and report['review'] == []
        assert json.loads(Path(state['outputs']['plan']).read_text())['clips']
        bridge = SimpleNamespace(import_plan=lambda plan, request_id: dict(plan=str(plan), request=request_id))
        jobs._ae_bridge = bridge
        assert jobs.import_to_ae(job_id)['plan'] == state['outputs']['plan']
    finally:
        jobs.close()

@pytest.mark.parametrize('extra',[
    {'max_model_requests':-1},
    {'catalog_path':'../outside.sqlite3'},{'max_model_requests':0},
    {'max_model_requests':101}])
def test_invalid_catalog_modes_fail_before_starting_a_job(tmp_path,extra):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    (tmp_path/'source.mp4').touch()
    (tmp_path/'song.mp3').touch()
    jobs=EditJobs(Workspace(tmp_path))
    try:
        with pytest.raises((ValueError,FileNotFoundError)):
            jobs.start_edit(['source.mp4'],'song.mp3',**extra)
        assert not jobs._jobs
    finally:
        jobs.close()


def test_catalog_cancellation_does_not_publish_a_final_plan(setup,monkeypatch,tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    _,options,_=setup
    from clipflow.application import generate
    monkeypatch.setattr(generate, "LocalTextEncoder", Encoder)
    jobs=EditJobs(Workspace(tmp_path))
    try:
        job_id=jobs.start_edit([str(options['video_path'])],str(options['audio_path']),
            catalog_path=str(options['catalog_path']),
            duration=4.5)['job_id']
        assert wait(jobs,job_id)['state']=='awaiting_model'
        jobs.cancel(job_id)
        stop=time.monotonic()+5
        while jobs.status(job_id)['active'] and time.monotonic()<stop:
            time.sleep(.01)
        state=jobs.status(job_id)
        assert state['state']=='cancelled' and not state['outputs']
        assert not (Path(state['directory'])/'preview.edit_plan.json').exists()
    finally:
        jobs.close()


def test_catalog_cannot_reintroduce_an_outside_source_path(setup,tmp_path,monkeypatch):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.catalog import SourceCatalog
    _,options,_=setup
    from clipflow.application import generate
    monkeypatch.setattr(generate, "LocalTextEncoder", Encoder)
    outside=tmp_path.parent/'outside-catalog-video.mp4'
    outside.write_bytes(b'source')
    with SourceCatalog(options['catalog_path']) as catalog:
        catalog.connection.execute('UPDATE sources SET path=?',(str(outside),))
        catalog.connection.commit()
    jobs=EditJobs(Workspace(tmp_path))
    try:
        job_id=jobs.start_edit([str(options['video_path'])],str(options['audio_path']),
            catalog_path=str(options['catalog_path']),duration=4.5,
            )['job_id']
        state=wait(jobs,job_id)
        assert state['state']=='failed' and 'source path' in state['error']
        assert not state['outputs'] and jobs._jobs[job_id].model.pending() is None
    finally:
        jobs.close()


def test_connected_bridge_enforces_total_request_limit():
    from concurrent.futures import ThreadPoolExecutor

    from tests.integration.mcp.test_mcp_bridge import Answer, wait_pending

    from clipflow.application.mcp.bridge import ConnectedModel
    from clipflow.contracts.inference import ModelRequest
    model=ConnectedModel(timeout_seconds=3,max_requests=1)
    request=ModelRequest('Choose',{},[],Answer)
    with ThreadPoolExecutor() as executor:
        result=executor.submit(model.generate,request)
        pending=wait_pending(model)
        model.submit(pending['request_id'],'{"scene":1}')
        result.result(timeout=3)
    with pytest.raises(RuntimeError,match='limit'):
        model.generate(request)
    assert model.pending() is None


def test_description_handoffs_share_the_catalog_request_limit(setup,monkeypatch,tmp_path):
    from tests.integration.mcp.test_mcp_bridge import Answer

    from clipflow.application import generate as operations
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.contracts.inference import ModelRequest
    _,options,_=setup
    from clipflow.application import generate
    monkeypatch.setattr(generate, "LocalTextEncoder", Encoder)
    from clipflow.catalog import SourceCatalog
    with SourceCatalog(options['catalog_path']) as store:
        columns = [r[1] for r in store.connection.execute('PRAGMA table_info(shot_descriptions)')]
        rows = store.connection.execute('SELECT * FROM shot_descriptions').fetchall()
        store.connection.execute('DELETE FROM shot_descriptions')
        store.connection.commit()
    def describe(source,catalog,provider,**kwargs):
        assert kwargs['limit']==30
        provider.generate(ModelRequest('Description handoff',{},[],Answer))
        with SourceCatalog(catalog) as store:
            store.connection.executemany('INSERT INTO shot_descriptions VALUES (' + ','.join('?' for _ in columns) + ')', rows)
            store.connection.commit()
    monkeypatch.setattr(operations,'describe_source',describe)
    jobs=EditJobs(Workspace(tmp_path))
    try:
        job_id=jobs.start_edit([str(options['video_path'])],str(options['audio_path']),
            catalog_path=str(options['catalog_path']),
            duration=4.5,max_model_requests=1)['job_id']
        assert wait(jobs,job_id)['state']=='awaiting_model'
        pending=jobs.request(job_id)
        assert pending['response_schema']['title']=='Answer'
        submit_seen(jobs, job_id, pending['request_id'],'{"scene":1}')
        failed=wait(jobs,job_id)
        assert failed['state']=='failed' and 'budget_exhausted' in failed['error']
        assert not failed['outputs']
    finally:
        jobs.close()


def test_catalog_options_are_exposed_on_the_existing_mcp_tool(tmp_path):
    pytest.importorskip('mcp')
    import anyio

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.interfaces.mcp.tools import create_server
    async def check():
        jobs=EditJobs(Workspace(tmp_path))
        try:
            server=create_server(jobs)
            tools={t.name:t for t in await server.list_tools()}
            assert 'start_edit' in tools
            properties=tools['start_edit'].inputSchema['properties']
            assert properties['max_model_requests']['default'] is None
            assert 'catalog_description_limit' not in properties
            assert 'catalog_path' in properties and 'music_interpretation_path' in properties
            assert 'catalog' in tools['start_edit'].description
        finally:
            jobs.close()
    anyio.run(check)


@pytest.mark.parametrize("workers", [1, 4])
def test_mcp_tool_forwards_catalog_mode_and_limits(workers):
    pytest.importorskip('mcp')
    import anyio

    from clipflow.interfaces.mcp.tools import create_server
    seen=[]
    def start(videos,audio,**kwargs):
        seen.append((videos,audio,kwargs))
        return {'job_id':'fixture','state':'running'}
    async def check():
        server=create_server(SimpleNamespace(start_edit=start))
        await server.call_tool('start_edit',dict(videos=['source.mp4'],audio='song.mp3',
            catalog_path='catalog.sqlite3',max_model_requests=12,scene_workers=workers,
            description_workers=workers))
    anyio.run(check)
    assert seen[0][2]['catalog_path']=='catalog.sqlite3'
    assert seen[0][2]['max_model_requests']==12
    assert seen[0][2]['scene_workers']==workers
    assert seen[0][2]['description_workers']==workers
