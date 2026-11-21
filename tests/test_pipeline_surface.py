"""The public editing surface exposes complete edits rather than obsolete previews."""

import pytest


@pytest.mark.parametrize(
    "command",
    ["sequence-source", "outline-source", "retrieve-outline", "assemble-outline", "time-sequence"],
)
def test_removed_preview_commands_are_rejected(command):
    from clipflow.interfaces.parser import build_parser

    with pytest.raises(SystemExit) as error:
        build_parser().parse_args([command, "--help"])
    assert error.value.code == 2


def test_mcp_jobs_start_only_complete_edits():
    from clipflow.application.mcp.jobs import EditJobs

    assert {name for name in dir(EditJobs) if name.startswith("start_")} == {"start_edit", "start_block_map", "start_block_selection", "start_block_descriptions", "start_map_outline", "start_episode_map", "start_join", "start_song_edit"}
