"""Shared paths for test data and repository resources."""

from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
PROJECT_ROOT = TESTS.parent
FIXTURES = TESTS / "fixtures"
