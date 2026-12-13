"""Retrieve only the pinned RIFE 4.6 weights from the upstream ZIP."""

import hashlib
import os
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from clipflow.rendering.interpolation import _weights

_URL = "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip"
# Raw DEFLATE payload of rife-v4.6/flownet.bin in this exact release.
_FIRST, _LAST, _ARCHIVE_SIZE = 421544908, 431436515, 431540241
_SIZE = 10614320
_SHA256 = "f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958"


class _PayloadError(ValueError):
    """The release did not return the expected model range."""


def _download() -> bytes:
    request = Request(_URL, headers={"Range": f"bytes={_FIRST}-{_LAST}", "Accept-Encoding": "identity"})
    expected = f"bytes {_FIRST}-{_LAST}/{_ARCHIVE_SIZE}"
    length = _LAST - _FIRST + 1
    with urlopen(request, timeout=30) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise _PayloadError("range_unavailable")
        data = response.read(length + 1)
    if len(data) != length:
        raise _PayloadError("invalid_payload")
    decoder = zlib.decompressobj(-15)
    weights = decoder.decompress(data, _SIZE + 1)
    if not decoder.eof or decoder.unused_data:
        raise _PayloadError("invalid_payload")
    return weights


def _valid(data: bytes) -> bool:
    return len(data) == _SIZE and hashlib.sha256(data).hexdigest() == _SHA256


def prepare_rife(*, fetch: bool) -> dict:
    """Verify the local file or publish verified weights without overwriting."""
    target = _weights("rife")
    report = {"profile": "rife", "revision": "20221029"}
    if target.is_symlink():
        return dict(report, status="invalid_path")
    if target.exists():
        if not target.is_file() or target.stat().st_size != _SIZE or not _valid(target.read_bytes()):
            return dict(report, status="invalid", invalid_files=[target.name])
        return dict(report, status="present", weight_bytes=_SIZE, cache_hit=True)
    if not fetch:
        return dict(report, status="missing", missing_files=[target.name])

    try:
        data = _download()
    except HTTPError as exc:
        exc.close()
        return dict(report, status="error", http_status=exc.code)
    except _PayloadError as exc:
        return dict(report, status="error", error=str(exc))
    except zlib.error:
        return dict(report, status="error", error="invalid_payload")
    if not _valid(data):
        return dict(report, status="error", error="checksum_mismatch")

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        staged.write_bytes(data)
        os.link(staged, target)
    return dict(report, status="present", weight_bytes=_SIZE, cache_hit=False)
