"""Review decisions for source dialogue."""


def requires_isolation_review(
    has_dialogue: bool,
    has_background_noise: bool,
    isolation_compared: bool,
) -> bool:
    """Return whether noisy dialogue still needs an original and isolated comparison."""
    return has_dialogue and has_background_noise and not isolation_compared
