"""Exercise local preview publication, isolation and seeking."""

import json
import threading
from http.client import HTTPConnection

import pytest

from clipflow.interfaces.cli import main
from clipflow.interfaces.commands.live import Player, publish, revisions


def box(kind, payload):
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


# Only the container boundaries matter for these transport tests.
MP4 = box(b"ftyp", b"isom") + box(b"moov", b"header") + box(b"mdat", b"frame data")


@pytest.fixture
def request_player(tmp_path):
    with Player(tmp_path, 0) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()

        def fetch(path, method="GET", **headers):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request(method, path, headers=headers)
                response = connection.getresponse()
                return response.status, response.headers, response.read()
            finally:
                connection.close()

        try:
            yield fetch
        finally:
            server.shutdown()
            thread.join()


def test_live_revisions_are_snapshots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "draft.mp4"
    folder = tmp_path / "output/live"
    source.write_bytes(MP4)
    assert main(["live", "--publish", str(source)]) == 0
    first = revisions(folder)
    assert len(first) == 1
    source.write_bytes(MP4[:-1])
    assert main(["live", "--publish", str(source)]) == 1
    assert revisions(folder) == first
    assert not list(folder.glob("*.part"))
    source.write_bytes(MP4 + box(b"free", b"extra"))
    second = publish(source, folder)
    assert second.read_bytes() == source.read_bytes()
    assert next(iter(first.values())).read_bytes() == MP4
    assert len(revisions(folder)) == 2


def test_live_only_lists_finished_local_files(request_player, tmp_path):
    fetch = request_player
    assert b"Play from start" in fetch("/")[2]
    (tmp_path / "private.txt").write_bytes(MP4)
    (tmp_path / "draft.part").write_bytes(MP4)
    (tmp_path / ".temp.mp4").write_bytes(MP4)
    draft = tmp_path / "draft.mp4"
    draft.write_bytes(MP4[:-1])
    assert json.loads(fetch("/versions")[2]) == []
    draft.write_bytes(MP4)
    (item,) = json.loads(fetch("/versions")[2])
    assert item["name"] == "draft"
    assert fetch(item["url"])[2] == MP4
    assert fetch("/versions", Host="example.org")[0] == 403
    assert fetch("/private.txt")[0] == 404
    assert fetch("/media/../draft.mp4")[0] == 404
    draft.write_bytes(MP4 + box(b"free", b"x"))
    assert fetch(item["url"])[0] == 404
    assert json.loads(fetch("/versions")[2])[0]["url"] != item["url"]


@pytest.mark.parametrize(
    "query,left,right",
    [("0-3", 0, 4), ("8-", 8, len(MP4)), ("-5", len(MP4) - 5, len(MP4)), ("2-999", 2, len(MP4))],
)
def test_live_seeking(request_player, tmp_path, query, left, right):
    (tmp_path / "clip.mp4").write_bytes(MP4)
    url = json.loads(request_player("/versions")[2])[0]["url"]
    status, headers, body = request_player(url, Range="bytes=" + query)
    assert status == 206 and body == MP4[left:right]
    assert headers["Content-Range"] == f"bytes {left}-{right - 1}/{len(MP4)}"
    assert headers["Content-Length"] == str(right - left)
    assert request_player(url, "HEAD")[2] == b""
    assert request_player(url, Range="bytes=999-")[0] == 416
