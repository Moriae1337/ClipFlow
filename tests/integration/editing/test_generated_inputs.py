"""Generation rejects previews and refuses to overwrite source footage."""

import pytest
from tests.helpers.catalog_fixtures import library as library
from tests.e2e.test_catalog_edit import Provider, setup as setup


def test_generated_preview_and_source_output_are_rejected_before_inference(setup):
    from clipflow.application.generate import generate_edit
    _, original, _ = setup
    options = {k: v for k, v in original.items() if k != 'chapter_count'}
    provider = Provider()
    options['provider'] = provider
    source = options['video_path']
    source.with_suffix('.edit_plan.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='generated preview'):
        generate_edit(**options, max_model_dispatches=3)
    with pytest.raises(ValueError):
        generate_edit(**{**options, 'output_path': source}, max_model_dispatches=3)
    assert source.read_bytes() == b'source' and not provider.requests
