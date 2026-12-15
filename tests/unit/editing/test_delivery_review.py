"""Check export identity and independent delivery requirements."""

from hashlib import sha256

import pytest

from clipflow.application.editing.delivery_review import delivery_blockers

VIDEO = sha256(b"first export").hexdigest()


@pytest.fixture
def review():
    return dict(video_sha256=VIDEO, technical="passed", audio="passed", visual="passed", speech="passed")


def test_review_only_applies_to_the_checked_export(review):
    assert delivery_blockers(VIDEO, review) == []
    replacement = sha256(b"second export").hexdigest()
    assert delivery_blockers(replacement, review) == ["Missing or outdated video review"]
    del review["video_sha256"]
    assert delivery_blockers(VIDEO, review) == ["Missing or outdated video review"]


def test_empty_review_reports_every_blocker():
    assert delivery_blockers(VIDEO, {}) == [
        "Missing or outdated video review",
        "Required review: technical",
        "Required review: audio",
        "Required review: visual",
        "Required review: speech",
    ]


@pytest.mark.parametrize("check", ["technical", "audio", "visual", "speech"])
@pytest.mark.parametrize("status", ["failed", "unknown", "pending", True, None])
def test_each_check_requires_explicit_approval(review, check, status):
    review[check] = status
    assert delivery_blockers(VIDEO, review) == [f"Required review: {check}"]
