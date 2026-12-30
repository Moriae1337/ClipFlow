"""Check memory limits for reusable geometry."""

from collections import OrderedDict

import numpy as np

from clipflow.picture.rendering.raster import fields


def test_field_cache_evicts_by_bytes_and_bypasses_oversize(monkeypatch):
    monkeypatch.setattr(fields, "_fields", OrderedDict())
    monkeypatch.setattr(fields, "_LIMIT", 16)

    @fields.cached_field
    def build(n):
        return np.empty(n, np.uint8), np.empty(n, np.uint8)

    a = build(4)
    b = build(3)
    assert build(4) is a
    build(2)
    assert build(4) is a
    assert build(3) is not b
    assert build(9) is not build(9)
