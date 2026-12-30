"""Regression checks for lazy MCP handlers."""


from clipflow.agent.mcp.routes import ACTIONS, RoutedActions


def test_only_active_handlers_load_on_demand():
    actions = RoutedActions(None)
    assert "design_graphics" not in ACTIONS
    assert {"preset", "save_preset", "program"}.isdisjoint(ACTIONS["edit_visuals"])
    assert set(actions.pending) == {name for group in ACTIONS.values() for name in group.values()}
    assert "separate_audio" in actions.pending
    audio = actions.get("separate_audio")
    assert audio is actions.get("separate_audio")
    assert "separate_audio" not in actions.pending
