"""Pass a verified GitHub artifact to the deployment host without exposing the token."""

import hashlib
import json
import os
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any, BinaryIO

REPO_ID = 1435849482
FILENAME = "image.tar.gz"
BLOCK = 1024 * 1024
MAX_PACKET_BYTES = 16 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 35 * 60
HEARTBEAT_INTERVAL_SECONDS = 10
HEARTBEAT_TIMEOUT_SECONDS = 45


class ArtifactError(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: object, **_kwargs: object) -> None:
        return None


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ArtifactError(code)


def opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def check_url(value: object) -> str:
    if not isinstance(value, str):
        raise ArtifactError("invalid_download_origin")
    url = urllib.parse.urlsplit(value)
    require(
        url.scheme == "https"
        and bool(re.fullmatch(r"productionresultssa[0-9]+\.blob\.core\.windows\.net", url.netloc))
        and bool(url.path and url.query and not url.fragment),
        "invalid_download_origin",
    )
    return value


def check_archive(archive: dict[str, Any], image_bytes: int) -> None:
    size = archive["archive_bytes"]
    sha256 = archive["archive_sha256"]
    require(
        type(size) is int
        and 0 < image_bytes <= size <= image_bytes + BLOCK
        and isinstance(sha256, str)
        and bool(re.fullmatch(r"[0-9a-f]{64}", sha256)),
        "invalid_archive_metadata",
    )


def locate(artifact_id: str, run_id: int, image_bytes: int) -> dict[str, Any]:
    require(bool(re.fullmatch(r"[1-9][0-9]*", artifact_id)) and run_id > 0, "invalid_artifact_id")
    endpoint = f"https://api.github.com/repositories/{REPO_ID}/actions/artifacts/{artifact_id}"
    headers = {
        "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "tsz-agent-cd",
    }
    client = opener()
    with client.open(urllib.request.Request(endpoint, headers=headers), timeout=15) as response:
        metadata = json.load(response)
    require(
        metadata["id"] == int(artifact_id)
        and metadata["expired"] is False
        and metadata["workflow_run"]["id"] == run_id,
        "artifact_run_mismatch",
    )
    digest = metadata["digest"]
    require(isinstance(digest, str) and digest.startswith("sha256:"), "missing_archive_digest")
    result = {"archive_bytes": metadata["size_in_bytes"], "archive_sha256": digest[7:]}
    check_archive(result, image_bytes)
    try:
        with client.open(urllib.request.Request(f"{endpoint}/zip", headers=headers), timeout=15):
            raise ArtifactError("missing_download_redirect")
    except urllib.error.HTTPError as exc:
        with exc:
            require(exc.code == 302, "cannot_locate_archive")
            result["url"] = check_url(exc.headers.get("Location"))
    return result


def fetch_archive(output: BinaryIO, url: str, size: int) -> None:
    parts = 4 if size >= 4 * BLOCK else 1
    stopped = Event()

    def fetch(part: int) -> None:
        start = size * part // parts
        end = size * (part + 1) // parts
        request: str | urllib.request.Request = url
        if parts > 1:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
        with opener().open(request, timeout=30) as response:
            require(response.status == (206 if parts > 1 else 200), "archive_download_failed")
            if parts > 1:
                require(
                    response.getheader("Content-Range") == f"bytes {start}-{end - 1}/{size}",
                    "archive_range_mismatch",
                )
            offset = start
            while not stopped.is_set():
                block = response.read1(min(BLOCK, end - offset + 1))
                if not block:
                    require(offset == end, "archive_size_mismatch")
                    return
                require(offset + len(block) <= end, "archive_size_mismatch")
                require(
                    os.pwrite(output.fileno(), block, offset) == len(block), "archive_write_failed"
                )
                offset += len(block)

    if parts == 1:
        fetch(0)
        return
    with ThreadPoolExecutor(max_workers=parts) as pool:
        futures = [pool.submit(fetch, part) for part in range(parts)]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stopped.set()


def download(stage: Path, image_bytes: int, archive: dict[str, Any]) -> None:
    check_archive(archive, image_bytes)
    url = check_url(archive["url"])
    with tempfile.TemporaryFile(dir=stage) as output:
        fetch_archive(output, url, archive["archive_bytes"])
        digest = hashlib.sha256()
        while block := output.read(BLOCK):
            digest.update(block)
        require(digest.hexdigest() == archive["archive_sha256"], "archive_digest_mismatch")
        with zipfile.ZipFile(output) as bundle:
            entries = bundle.infolist()
            require(len(entries) == 1, "invalid_archive_members")
            image = entries[0]
            require(
                image.filename == FILENAME
                and image.file_size == image_bytes
                and not stat.S_ISLNK(image.external_attr >> 16),
                "invalid_image_entry",
            )
            with bundle.open(image) as source, (stage / FILENAME).open("xb") as materialized:
                shutil.copyfileobj(source, materialized)


def transfer(artifact_id: str, run_id: int, image_bytes: int, command: list[str]) -> int:
    packet = (json.dumps(locate(artifact_id, run_id, image_bytes)) + "\n").encode()
    require(len(packet) <= MAX_PACKET_BYTES, "invalid_archive_metadata")
    with subprocess.Popen(command, stdin=subprocess.PIPE) as remote:
        assert remote.stdin is not None
        remote.stdin.write(packet)
        remote.stdin.flush()
        # The host can detect a canceled runner even when SSH cannot deliver EOF.
        while True:
            try:
                return remote.wait(timeout=HEARTBEAT_INTERVAL_SECONDS)
            except subprocess.TimeoutExpired:
                try:
                    os.write(remote.stdin.fileno(), b"\n")
                except BrokenPipeError:
                    return remote.wait()


def read_packet(source: BinaryIO, deadline: float) -> bytes:
    packet = bytearray()
    while len(packet) < MAX_PACKET_BYTES:
        remaining = deadline - monotonic()
        require(remaining > 0, "archive_download_timeout")
        readable, _, _ = select.select([source], [], [], remaining)
        require(bool(readable), "archive_download_timeout")
        chunk = os.read(source.fileno(), MAX_PACKET_BYTES - len(packet))
        require(bool(chunk), "archive_download_disconnected")
        packet.extend(chunk)
        if b"\n" in chunk:
            metadata, newline, heartbeats = packet.partition(b"\n")
            require(not heartbeats.strip(b"\n"), "invalid_archive_metadata")
            return bytes(metadata + newline)
    raise ArtifactError("invalid_archive_metadata")


def receive_heartbeat(source: BinaryIO, timeout: float) -> bool:
    readable, _, _ = select.select([source], [], [], timeout)
    if not readable:
        return False
    data = os.read(source.fileno(), MAX_PACKET_BYTES)
    require(bool(data) and not data.strip(b"\n"), "archive_download_disconnected")
    return True


def receive(stage: Path, image_bytes: int, source: BinaryIO) -> None:
    started = monotonic()
    deadline = started + DOWNLOAD_TIMEOUT_SECONDS
    try:
        packet = read_packet(source, min(deadline, started + HEARTBEAT_TIMEOUT_SECONDS))
        command = [sys.executable, __file__, "extract", str(stage), str(image_bytes)]
        # A private temporary descriptor lets the supervisor monitor SSH immediately.
        with tempfile.TemporaryFile(dir=stage) as descriptor:
            descriptor.write(packet)
            descriptor.seek(0)
            with subprocess.Popen(command, stdin=descriptor) as worker:
                try:
                    sender_deadline = monotonic() + HEARTBEAT_TIMEOUT_SECONDS
                    while worker.poll() is None:
                        now = monotonic()
                        require(now < deadline, "archive_download_timeout")
                        require(now < sender_deadline, "archive_download_disconnected")
                        if receive_heartbeat(source, min(1, deadline - now, sender_deadline - now)):
                            sender_deadline = monotonic() + HEARTBEAT_TIMEOUT_SECONDS
                    require(monotonic() < deadline, "archive_download_timeout")
                    require(worker.returncode == 0, "archive_download_failed")
                    require(monotonic() < sender_deadline, "archive_download_disconnected")
                    receive_heartbeat(source, 0)
                finally:
                    if worker.poll() is None:
                        worker.kill()
    except BaseException:
        for name in (FILENAME, "publish.sh", "probe.py", "artifact.py"):
            (stage / name).unlink(missing_ok=True)
        try:
            stage.rmdir()
        except FileNotFoundError:
            pass
        raise


def disconnected(_signum: int, _frame: object) -> None:
    raise ArtifactError("archive_download_disconnected")


def main(args: list[str]) -> None:
    match args:
        case ["transfer", artifact, run, size, *command] if command:
            raise SystemExit(transfer(artifact, int(run), int(size), command))
        case ["download", stage, size]:
            signal.signal(signal.SIGHUP, disconnected)
            signal.signal(signal.SIGTERM, disconnected)
            receive(Path(stage), int(size), sys.stdin.buffer)
            print("Agent image archive downloaded and verified")
        case ["extract", stage, size]:
            download(Path(stage), int(size), json.loads(sys.stdin.readline()))
        case _:
            raise ArtifactError("invalid_artifact_arguments")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except ArtifactError as exc:
        print(f"Agent artifact: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Agent artifact failed: {type(exc).__name__}", file=sys.stderr)
        sys.exit(1)
