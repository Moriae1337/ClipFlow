"""Check review completeness for a specific video export."""


def delivery_blockers(
    video_sha256: str,
    review: dict,
) -> list[str]:
    """List missing approvals for an export identified by its caller-computed SHA-256."""
    problems = []

    if review.get("video_sha256") != video_sha256:
        problems.append("Missing or outdated video review")

    for check in ("technical", "audio", "visual", "speech"):
        if review.get(check) != "passed":
            problems.append(f"Required review: {check}")

    return problems
