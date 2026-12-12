"""Assign pytest levels by module, keeping unclassified tests in integration."""

from pathlib import Path

import pytest

# Group by the main behavior exercised. A test or module marker overrides its group.
_UNIT = """
animation_curves animation_engine attempts auto_pacing beat_grid blur
chapter_assembly chroma dialogue_cleaning dialogue_moments dialogue_phrases
dialogue_retrieval_requests dialogue_retrieval_validation dialogue_source_sync
dialogue_sync_collisions editing_retiming event_alignment fallback_chapter false_descriptions
frame_similarity gpu_devices grade_color_mask grade_curves grade_luma grade_primary
grade_selective interpolation_policy interpreted_pacing layer_effects library_fusion_constraints
line_checks line_repair luma mask motion music_activity music_internals
music_transients outline_walk_check palette retiming rgb scalar_curve scene_edges
sequence_timing source_speech temporal_window time_map time_map_graph time_map_preview transform
transition
""".split()

_CONTRACT = """
animation_compatibility animation_export animation_fusion application_layout catalog_layout
catalog_schema catalog_structure cli_layout color_metadata description_request_budget
dialogue_layout effect_stack feature_architecture feature_music_scenes layer_compatibility
lightweight_contracts mcp_layout music_layout planning_layout refinement_layout
renderer_commands rendering_layout scenes_layout schemas time_map_plan
""".split()

_E2E = """
animation_master animation_prefix batch_jobs catalog_edit dialogue_indexed_generation
editing_dialogue_generation ffmpeg_renderer library_first_cut mcp_catalog mcp_server project
review_reel
""".split()

# Exercise critical cross-component failures on every core run.
_CORE_INTEGRATION = """
agent_cut catalog_transactions dialogue_autonomy json_io_retries mcp_description_concurrency
mcp_workspace sqlite_transactions voice_levels dialogue_sync
""".split()

_LEVELS = ("unit", "contract", "integration", "e2e")
_DEFAULTS = {
    **dict.fromkeys(_UNIT, "unit"),
    **dict.fromkeys(_CONTRACT, "contract"),
    **dict.fromkeys(_E2E, "e2e"),
    **dict.fromkeys(_CORE_INTEGRATION, "integration"),
}


def pytest_configure(config):
    """Register marker descriptions for pytest --markers and strict mode."""
    for marker in (
        "unit: focused logic and numerical checks",
        "contract: interfaces, schemas, exports and architecture",
        "integration: interactions between components, storage and adapters",
        "e2e: complete workflows, process handoffs and reference renders",
        "core: daily unit, contract and selected integration checks",
    ):
        config.addinivalue_line("markers", marker)
    if len(_DEFAULTS) != sum(map(len, (_UNIT, _CONTRACT, _E2E, _CORE_INTEGRATION))):
        raise pytest.UsageError("A test module belongs to multiple default levels")


def pytest_itemcollected(item):
    """Label each case before pytest applies its standard marker selection."""
    path = item.path.relative_to(Path(__file__).parent)
    module = path.with_suffix("").as_posix().removeprefix("test_")
    explicit = [name for name in _LEVELS if item.get_closest_marker(name) is not None]
    if len(explicit) > 1:
        raise pytest.UsageError(f"{item.nodeid} has conflicting test levels: {explicit}")
    level = explicit[0] if explicit else _DEFAULTS.get(module, "integration")
    if not explicit:
        item.add_marker(level)
    if level in ("unit", "contract") or (level == "integration" and module in _CORE_INTEGRATION):
        item.add_marker("core")
