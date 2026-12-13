import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import urllib.error
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from time import monotonic, sleep

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "artifact.py"
spec = importlib.util.spec_from_file_location("deployment_artifact", SCRIPT)
assert spec is not None and spec.loader is not None
artifact = importlib.util.module_from_spec(spec)
spec.loader.exec_module(artifact)

URL = "https://productionresultssa7.blob.core.windows.net/archive.zip?sig=fixture"
IMAGE = b"fixture image"


def test_locate_uses_the_trusted_repository_id(monkeypatch):
    endpoint = "https://api.github.com/repositories/1435849482/actions/artifacts/25"
    digest = "a" * 64
    metadata = {
        "id": 25,
        "expired": False,
        "workflow_run": {"id": 16},
        "digest": f"sha256:{digest}",
        "size_in_bytes": len(IMAGE),
    }

    class Opener:
        def open(self, request, *, timeout):
            if request.full_url == endpoint:
                return io.StringIO(json.dumps(metadata))
            assert request.full_url == f"{endpoint}/zip"
            raise urllib.error.HTTPError(request.full_url, 302, "Found", {"Location": URL}, None)

    monkeypatch.setenv("GH_TOKEN", "fixture")
    monkeypatch.setattr(artifact, "opener", Opener)
    assert artifact.locate("25", 16, len(IMAGE)) == {
        "url": URL,
        "archive_bytes": len(IMAGE),
        "archive_sha256": digest,
    }


@pytest.mark.parametrize(
    "url",
    [
        "http://productionresultssa7.blob.core.windows.net/archive.zip?sig=fixture",
        "https://productionresultssa7.blob.core.windows.net.example.test/archive.zip?sig=fixture",
        "https://127.0.0.1/archive.zip?sig=fixture",
        "https://productionresultssa7.blob.core.windows.net/archive.zip",
    ],
)
def test_download_only_accepts_github_artifact_origin(url):
    with pytest.raises(artifact.ArtifactError, match="invalid_download_origin"):
        artifact.check_url(url)


@pytest.mark.parametrize(
    ("member", "descriptor_changes", "expected"),
    [
        ("image.tar.gz", {}, None),
        ("../image.tar.gz", {}, "invalid_image_entry"),
        ("image.tar.gz", {"archive_sha256": "a" * 64}, "archive_digest_mismatch"),
        ("image.tar.gz", {"increment_archive_bytes": True}, "archive_size_mismatch"),
    ],
)
def test_verified_download_materializes_only_the_expected_archive(
    tmp_path, monkeypatch, member, descriptor_changes, expected
):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as bundle:
        bundle.writestr(member, IMAGE)
    body = buffer.getvalue()

    class Response(io.BytesIO):
        status = 200

    class Opener:
        def open(self, url, *, timeout):
            assert url == URL
            assert timeout > 0
            return Response(body)

    monkeypatch.setattr(artifact, "opener", Opener)
    desc = {
        "url": URL,
        "archive_bytes": len(body) + int(descriptor_changes.get("increment_archive_bytes", False)),
        "archive_sha256": hashlib.sha256(body).hexdigest(),
    }
    desc.update({key: value for key, value in descriptor_changes.items() if key in desc})
    path = tmp_path / "image.tar.gz"
    if expected:
        with pytest.raises(artifact.ArtifactError, match=expected):
            artifact.download(tmp_path, len(IMAGE), desc)
        assert not path.exists()
    else:
        artifact.download(tmp_path, len(IMAGE), desc)
        assert path.read_bytes() == IMAGE


@pytest.mark.parametrize("failure", [None, "wrong_range", "short_part", "wrong_digest"])
def test_large_archive_downloads_four_ranges_before_staging(tmp_path, monkeypatch, failure):
    image = random.Random(0).randbytes(4 * 1024 * 1024 + 5)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as bundle:
        bundle.writestr("image.tar.gz", image)
    body = buffer.getvalue()
    requests = Barrier(4)

    class Response(io.BytesIO):
        status = 206

        def __init__(self, start, end):
            self.content_range = f"bytes {start}-{end}/{len(body)}"
            if start == 0 and failure == "wrong_range":
                self.content_range = f"bytes 1-{end}/{len(body)}"
            length = end if start == 0 and failure == "short_part" else end + 1
            super().__init__(body[start:length])

        def getheader(self, name):
            assert name == "Content-Range"
            return self.content_range

    class Opener:
        def open(self, request, *, timeout):
            assert getattr(request, "full_url", None) == URL, "expected a range request"
            start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            requests.wait(timeout=5)
            return Response(start, end)

    monkeypatch.setattr(artifact, "opener", Opener)
    desc = {
        "url": URL,
        "archive_bytes": len(body),
        "archive_sha256": "a" * 64
        if failure == "wrong_digest"
        else hashlib.sha256(body).hexdigest(),
    }
    if failure is None:
        artifact.download(tmp_path, len(image), desc)
        assert (tmp_path / "image.tar.gz").read_bytes() == image
    else:
        expected = {
            "wrong_range": "archive_range_mismatch",
            "short_part": "archive_size_mismatch",
            "wrong_digest": "archive_digest_mismatch",
        }[failure]
        with pytest.raises(artifact.ArtifactError, match=expected):
            artifact.download(tmp_path, len(image), desc)
        assert not list(tmp_path.iterdir())


def test_sender_keeps_ssh_stdin_open_until_remote_exits(monkeypatch):
    packet = {"url": URL, "archive_bytes": len(IMAGE), "archive_sha256": "a" * 64}
    monkeypatch.setattr(artifact, "locate", lambda *args: packet)
    command = [
        sys.executable,
        "-c",
        """import json, select, sys
packet = json.loads(sys.stdin.readline())
assert packet['url'].endswith('?sig=fixture')
assert all('sig=fixture' not in arg for arg in sys.argv)
assert not select.select([sys.stdin], [], [], 0.1)[0], 'SSH stdin closed too early'
sys.exit(17)
""",
    ]
    assert artifact.transfer("25", 16, len(IMAGE), command) == 17


def test_sender_sends_heartbeats_while_remote_verifies(monkeypatch):
    monkeypatch.setattr(artifact, "locate", lambda *args: {"url": URL})
    monkeypatch.setattr(artifact, "HEARTBEAT_INTERVAL_SECONDS", 0.05, raising=False)
    command = [
        sys.executable,
        "-c",
        """import select, sys
source = sys.stdin.buffer
source.readline()
assert select.select([source], [], [], 1)[0], 'SSH heartbeat missing'
assert source.readline() == b'\\n', 'unexpected SSH heartbeat payload'
""",
    ]
    assert artifact.transfer("25", 16, len(IMAGE), command) == 0


@pytest.mark.parametrize(("total", "heartbeat"), [(0.1, 30), (30, 0.1)])
def test_transfer_deadline_includes_reading_incomplete_metadata(
    tmp_path, monkeypatch, total, heartbeat
):
    stage = tmp_path / "incoming.fixture"
    stage.mkdir()
    monkeypatch.setattr(artifact, "DOWNLOAD_TIMEOUT_SECONDS", total)
    monkeypatch.setattr(artifact, "HEARTBEAT_TIMEOUT_SECONDS", heartbeat)
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as source, os.fdopen(write_fd, "wb") as sender:
        sender.write(b"{")
        sender.flush()
        with ThreadPoolExecutor(max_workers=1) as runner:
            remote = runner.submit(artifact.receive, stage, len(IMAGE), source)
            try:
                with pytest.raises(artifact.ArtifactError, match="archive_download_timeout"):
                    remote.result(timeout=1)
            finally:
                sender.close()
    assert not stage.exists()


@pytest.mark.parametrize(
    ("reason", "deadline", "keep_open"),
    [
        pytest.param("archive_download_disconnected", 30, False, id="disconnect"),
        pytest.param("archive_download_disconnected", 30, True, id="silent-link"),
        pytest.param("archive_download_timeout", 2, True, id="overall-timeout"),
    ],
)
def test_transfer_failure_reaps_download_process_and_removes_stage(
    tmp_path, monkeypatch, reason, deadline, keep_open
):
    stage = tmp_path / "incoming.fixture"
    stage.mkdir()
    for name in ("artifact.py", "publish.sh", "probe.py"):
        (stage / name).touch()
    worker = tmp_path / "worker.py"
    worker.write_text(
        """import os, sys, time
from pathlib import Path
sys.stdin.readline()
stage = Path(sys.argv[2])
(stage / 'image.tar.gz').write_bytes(b'partial')
(stage.parent / 'worker.pid').write_text(str(os.getpid()))
time.sleep(30)
"""
    )
    monkeypatch.setattr(artifact, "__file__", str(worker))
    monkeypatch.setattr(artifact, "DOWNLOAD_TIMEOUT_SECONDS", deadline, raising=False)
    heartbeat_timeout = 2 if keep_open and reason == "archive_download_disconnected" else 30
    monkeypatch.setattr(artifact, "HEARTBEAT_TIMEOUT_SECONDS", heartbeat_timeout, raising=False)
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as source, os.fdopen(write_fd, "wb") as sender:
        sender.write(b"{}\n")
        sender.flush()
        with ThreadPoolExecutor(max_workers=1) as runner:
            remote = runner.submit(lambda: artifact.receive(stage, len(IMAGE), source))
            worker_pid = tmp_path / "worker.pid"
            check_until = monotonic() + 5
            while not worker_pid.exists() and not remote.done() and monotonic() < check_until:
                sleep(0.01)
            try:
                if not keep_open:
                    sender.close()
                with pytest.raises(artifact.ArtifactError, match=reason):
                    remote.result(timeout=5)
            finally:
                sender.close()
    with pytest.raises(ProcessLookupError):
        os.kill(int(worker_pid.read_text()), 0)
    assert not stage.exists()
