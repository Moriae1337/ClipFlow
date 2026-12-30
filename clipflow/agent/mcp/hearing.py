"""Give measurements instead of sound to clients whose model cannot hear."""

HEARING = (
    "You cannot hear audio. Plan and build sound, then measure every mix. Report measured, not heard in critique and delivery. "
    "Ask the user to listen when choosing close takes or balances."
)
ADVICE = {
    "prepare_audio.lines": "Check both word edges against frames. Segment times alone cannot establish lip sync.",
    "prepare_audio.separate": "Compare pauses, levels and tails. Keep the original on a tie. BandIt supplies speech "
                             "and effects, Demucs only vocals. Trim relative to stem_origin and check sync.",
}
WAITING = "A call over two minutes may move to the background. Do independent work or wait for its notice, never poll."


def client_name(session) -> str:
    """Read the client identity from this connection's MCP handshake."""
    info = getattr(getattr(session, "client_params", None), "clientInfo", None)
    return str(getattr(info, "name", "")).lower()


def hears(session) -> bool:
    """Tell whether the connected client passes sound to its model. Unknown clients keep the sound."""
    return not client_name(session).startswith("claude")
