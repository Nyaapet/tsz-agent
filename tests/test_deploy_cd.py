"""Exercise the shell CD gates without pointing Docker or SSH at a real deployment."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
SHA = "a" * 40
OLD_ID = "sha256:" + "b" * 64
NEW_ID = "sha256:" + "c" * 64
RUN_ID = 16
RUN_NUMBER = 14
REGISTRY_DIGEST = "sha256:" + "d" * 64
REGISTRY_IMAGE = f"registry.internal.example/team/agent@{REGISTRY_DIGEST}"


def executable(directory: Path, filename: str, content: str) -> None:
    path = directory / filename
    path.write_text(f"#!{sys.executable}\n{content}")
    path.chmod(0o755)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, 0),
        ({"head_repository": {"id": 1435849482, "full_name": "LonelyFellas/tsz-agent"}}, 0),
        ({"main": "e" * 40}, 3),
        ({"latest": 17}, 3),
        ({"run_attempt": 2}, 3),
        ({"head_repository": {"id": 42, "full_name": "Nyaapet/tsz-agent"}}, 1),
        ({"head_repository": None}, 1),
        ({"head_branch": "feature"}, 1),
        ({"event": "pull_request"}, 1),
        ({"status": "in_progress", "conclusion": None}, 1),
        ({"conclusion": "failure"}, 1),
    ],
)
def test_ci_gate_only_accepts_current_successful_main_push(tmp_path, changes, expected):
    data = {
        "main": SHA,
        "latest": RUN_ID,
        "name": "CI",
        "head_sha": SHA,
        "head_repository": {"id": 1435849482, "full_name": "Nyaapet/tsz-agent"},
        "head_branch": "main",
        "event": "push",
        "run_number": RUN_NUMBER,
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
    } | changes
    executable(
        tmp_path,
        "gh",
        """
import json
import os
import sys
data = json.loads(os.environ["FAKE_CI"])
uri = sys.argv[2]
assert uri.startswith("repositories/1435849482/"), uri
if uri.endswith("/git/ref/heads/main"):
    print(data["main"])
elif "/actions/workflows/ci.yml/runs?" in uri:
    print(data["latest"])
else:
    print(json.dumps(data))
""",
    )
    outcome = subprocess.run(
        ["bash", DEPLOY / "check-ci.sh", SHA, str(RUN_ID), str(RUN_NUMBER), "1"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "FAKE_CI": json.dumps(data)},
        capture_output=True,
        check=False,
    )
    assert outcome.returncode == expected, outcome.stderr.decode()


DOCKER = """
import json
import os
import sys
from pathlib import Path

path = Path(os.environ["FAKE_STATE"])
state = json.loads(path.read_text())
args = sys.argv[1:]
expected = os.environ["NEW_ID"]
previous = os.environ["OLD_ID"]
mode = state["mode"]

def note(event, **updates):
    state["events"].append(event)
    state.update(updates)
    path.write_text(json.dumps(state))

if args[0] == "load":
    note("load")
elif args[:2] == ["image", "inspect"]:
    assert args[-1] == state["candidate_image"], args
    if mode == "missing_image":
        sys.exit(1)
    print(expected, "e" * 40 if mode == "wrong_image" else os.environ["RELEASE_SHA"])
elif args[:2] == ["image", "tag"]:
    note("retain-old")
elif args[0] == "inspect":
    if "{{.State.Status}}" in args[2]:
        print(state["image"], "running", 0)
    else:
        print(state["image"])
elif args[0] == "compose":
    files = []
    offset = 1
    while args[offset] in {"--project-name", "--env-file", "-f"}:
        if args[offset] == "-f":
            files.append(args[offset + 1])
        offset += 2
    assert files == state["compose_files"], files
    args = args[offset:]
    if args[0] == "config":
        pass
    elif args[0] == "run":
        assert os.environ["TSZ_AGENT_IMAGE"] == state["candidate_image"]
        assert args[args.index("--pull") + 1] == "never"
        if "schema" in args:
            note("schema")
            if mode == "wrong_database":
                sys.exit(1)
            print(state["current"], state["head"])
        elif "migrate" in args:
            note("migrate")
            if mode == "migration_failed":
                sys.exit(1)
            print(state["head"])
    elif args[0] == "ps":
        if state["running"]:
            print(args[-1] + "-container")
    elif args[0] == "stop":
        note("stop", running=False)
    elif args[0] == "up":
        image = os.environ["TSZ_AGENT_IMAGE"]
        rollback = image.startswith("tsz-agent:rollback-")
        assert rollback or image == state["candidate_image"], image
        assert args[args.index("--pull") + 1] == "never"
        note("rollback" if rollback else "start", running=True, image=previous if rollback else expected)
    elif args[0] == "exec":
        if mode == "unready" and state["image"] != previous:
            sys.exit(1)
else:
    raise AssertionError(args)
"""


@pytest.mark.parametrize(
    ("mode", "current", "expected_status", "expected_events"),
    [
        ("ok", "0009", "accepted", ["load", "schema", "stop", "migrate", "start"]),
        ("overlays", "0009", "accepted", ["load", "schema", "stop", "migrate", "start"]),
        ("foreign_overlay", "0009", None, []),
        ("invalid_compose_list", "0009", None, []),
        ("wrong_database", "0009", None, ["load", "schema"]),
        ("bad_checksum", "0009", None, []),
        ("wrong_image", "0009", None, ["load"]),
        ("obsolete", "0009", "accepted", []),
        ("migration_failed", "0009", "migration_failed", ["load", "schema", "stop", "migrate"]),
        (
            "unready",
            "0010",
            "rolled_back",
            ["load", "schema", "retain-old", "stop", "start", "rollback"],
        ),
        (
            "unready",
            "0009",
            "needs_recovery",
            ["load", "schema", "stop", "migrate", "start", "stop"],
        ),
        ("registry_ok", "0009", "accepted", ["schema", "stop", "migrate", "start"]),
        ("registry_wrong_image", "0010", None, []),
        ("registry_missing_image", "0010", None, []),
        ("registry_mutable", "0010", None, []),
        ("registry_obsolete", "0010", "accepted", []),
        (
            "registry_unready",
            "0010",
            "rolled_back",
            ["schema", "retain-old", "stop", "start", "rollback"],
        ),
    ],
)
def test_publish_preserves_migration_and_rollback_boundaries(
    tmp_path, mode, current, expected_status, expected_events
):
    registry = mode.startswith("registry_")
    mode = mode.removeprefix("registry_")
    root = tmp_path / "instance"
    (root / "deploy").mkdir(parents=True)
    base = root / "deploy" / "compose.yaml"
    base.touch()
    (root / ".env").touch()
    selected_files = [str(base)]
    compose_args = []
    if mode == "overlays":
        active_base = root / "current" / "deploy" / "compose.yaml"
        active_base.parent.mkdir(parents=True)
        overrides = [root / "compose.tshb-test.yaml", root / "compose.chatgpt.yaml"]
        files = [active_base, *overrides]
        for file in files:
            file.touch()
        selected_files = [str(file) for file in files]
        base.unlink()
        compose_args = [",".join(selected_files)]
    if mode == "foreign_overlay":
        foreign = tmp_path / "compose.foreign.yaml"
        foreign.touch()
        compose_args = [f"{base},{foreign}"]
    if mode == "invalid_compose_list":
        compose_args = [str(base) + ","]
    target_state = root / ".agent-cd" / "state"
    if mode == "obsolete":
        target_state.parent.mkdir()
        target_state.write_text("status=accepted\nrun_number=15\nattempt=1\n")

    stage = tmp_path / "stage"
    stage.mkdir()
    script = stage / "publish.sh"
    script.write_bytes((DEPLOY / "publish.sh").read_bytes())
    (stage / "probe.py").touch()
    image = f"tsz-agent:sha-{SHA}"
    if registry:
        image = (
            "registry.internal.example/team/agent:latest" if mode == "mutable" else REGISTRY_IMAGE
        )
        image_source = image
    else:
        archive = stage / "image.tar.gz"
        archive.write_bytes(b"fixture image")
        image_source = hashlib.sha256(archive.read_bytes()).hexdigest()
        if mode == "bad_checksum":
            image_source = "e" * 64

    state_path = tmp_path / "docker.json"
    state_path.write_text(
        json.dumps(
            {
                "mode": mode,
                "current": current,
                "head": "0010",
                "image": OLD_ID,
                "running": True,
                "events": [],
                "compose_files": selected_files,
                "candidate_image": image,
            }
        )
    )
    executable(tmp_path, "docker", DOCKER)
    executable(tmp_path, "flock", "pass\n")
    executable(tmp_path, "sleep", "pass\n")

    outcome = subprocess.run(
        [
            "bash",
            script,
            root,
            "agent-test",
            "tsz_agent_test",
            SHA,
            str(RUN_ID),
            str(RUN_NUMBER),
            "1",
            image_source,
            *compose_args,
        ],
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "NEW_ID": NEW_ID,
            "OLD_ID": OLD_ID,
            "RELEASE_SHA": SHA,
            "FAKE_STATE": str(state_path),
        },
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert (outcome.returncode == 0) == (mode in {"ok", "overlays"}), outcome.stderr.decode()
    if expected_status is None:
        assert not target_state.exists()
    else:
        receipt = target_state.read_text()
        assert f"status={expected_status}\n" in receipt
        if mode != "obsolete":
            assert f"image_ref={image}\n" in receipt
            assert f"archive_sha256={'' if registry else image_source}\n" in receipt
    assert json.loads(state_path.read_text())["events"] == expected_events


@pytest.mark.parametrize(
    ("transport", "scenario", "expected_code", "expected_events"),
    [
        ("registry", "ok", 0, ["stage", "copy:publish.sh,probe.py", "pull", "publish"]),
        ("registry", "pull_failed", 1, ["stage", "copy:publish.sh,probe.py", "pull", "cleanup"]),
        ("registry", "obsolete", 0, ["stage", "copy:publish.sh,probe.py", "pull", "cleanup"]),
        ("registry", "mutable", 1, []),
        ("", "ok", 0, ["stage", "copy:publish.sh,probe.py,artifact.py", "download", "publish"]),
    ],
)
def test_send_release_transports_before_final_ci_gate(
    tmp_path, transport, scenario, expected_code, expected_events
):
    root = tmp_path / "instance"
    events = tmp_path / "events"
    events.touch()
    ci = {
        "name": "CI",
        "head_sha": SHA,
        "head_repository": {"id": 1435849482},
        "head_branch": "main",
        "event": "push",
        "run_number": RUN_NUMBER,
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
    }
    executable(
        tmp_path,
        "gh",
        """
import os
import sys
from pathlib import Path
uri = sys.argv[2]
if uri.endswith('/git/ref/heads/main'):
    pulled = 'pull' in Path(os.environ['EVENTS']).read_text().splitlines()
    print('e' * 40 if pulled and os.environ['SCENARIO'] == 'obsolete' else os.environ['CI_SHA'])
elif '/actions/workflows/ci.yml/runs?' in uri:
    print(os.environ['CI_RUN_ID'])
else:
    print(os.environ['CI_DATA'])
""",
    )
    executable(
        tmp_path,
        "ssh",
        """
import os
import sys
args = sys.argv[4:]
if args[0].startswith('umask'):
    print(os.environ['DEPLOY_ROOT'] + '/.agent-cd/incoming.fixture')
    event = 'stage'
elif args[0] == 'docker':
    assert args == ['docker', 'image', 'pull', '--platform', 'linux/amd64', os.environ['IMAGE_REGISTRY_REF']], args
    event = 'pull'
elif args[0] == 'python3':
    assert sys.stdin.read().strip() == '{}'
    event = 'download'
elif args[0] == 'bash':
    sys.stdin.read()
    expected = os.environ['IMAGE_REGISTRY_REF' if os.environ['IMAGE_TRANSPORT'] else 'IMAGE_ARCHIVE_SHA256']
    assert args[-2:] == [expected, '-'], args
    event = 'publish'
else:
    assert args[0].startswith('for f in '), args
    event = 'cleanup'
with open(os.environ['EVENTS'], 'a') as log:
    print(event, file=log)
if event == 'pull' and os.environ['SCENARIO'] == 'pull_failed':
    sys.exit(1)
""",
    )
    executable(
        tmp_path,
        "scp",
        """
import os
import sys
from pathlib import Path
with open(os.environ['EVENTS'], 'a') as log:
    print('copy:' + ','.join(Path(path).name for path in sys.argv[4:-1]), file=log)
""",
    )
    executable(tmp_path, "python3", "print('{}')\n")
    outcome = subprocess.run(
        ["bash", DEPLOY / "send-release.sh"],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "DEPLOY_ROOT": str(root),
            "DEPLOY_HOST": "test.example",
            "DEPLOY_USER": "agent",
            "DEPLOY_PROJECT": "agent-test",
            "DEPLOY_DATABASE": "tsz_agent_test",
            "DEPLOY_KEY": "fixture private key",
            "DEPLOY_KNOWN_HOSTS": "fixture host key",
            "CI_SHA": SHA,
            "CI_RUN_ID": str(RUN_ID),
            "CI_RUN_NUMBER": str(RUN_NUMBER),
            "CI_ATTEMPT": "1",
            "CI_DATA": json.dumps(ci),
            "GITHUB_RUN_ID": "42",
            "IMAGE_TRANSPORT": transport,
            "IMAGE_REGISTRY_REF": REGISTRY_IMAGE
            if scenario != "mutable"
            else "registry.example/agent:latest",
            **(
                {
                    "IMAGE_ARTIFACT_ID": "17",
                    "IMAGE_ARCHIVE_BYTES": "100",
                    "IMAGE_ARCHIVE_SHA256": "f" * 64,
                }
                if not transport
                else {}
            ),
            "EVENTS": str(events),
            "SCENARIO": scenario,
        },
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert outcome.returncode == expected_code, outcome.stderr.decode()
    assert events.read_text().splitlines() == expected_events


@pytest.mark.parametrize(
    ("scenario", "pull_repository", "expected_ref"),
    [
        ("ok", "", f"registry.example/team/agent@{REGISTRY_DIGEST}"),
        ("ok", "registry.internal.example/team/agent", REGISTRY_IMAGE),
        ("no_digest", "", None),
        ("push_failed", "", None),
        ("ok", "registry.internal.example/team/agent:latest", None),
    ],
)
def test_push_reports_manifest_digest_of_the_already_verified_image(
    tmp_path, scenario, pull_repository, expected_ref
):
    output = tmp_path / "github-output"
    output.touch()
    executable(
        tmp_path,
        "docker",
        """
import os
import sys
args = sys.argv[1:]
local = 'tsz-agent:sha-' + os.environ['CI_SHA']
tag = f"sha-{os.environ['CI_SHA']}-run-42-attempt-2"
remote = f'registry.example/team/agent:{tag}'
if args[0] == 'login':
    assert args == ['login', '--username', 'publisher', '--password-stdin', 'registry.example'], args
    assert sys.stdin.read().strip() == 'fixture password'
    assert os.environ['DOCKER_CONFIG'] != os.environ['DEFAULT_CONFIG']
elif args[:2] == ['image', 'tag']:
    assert args[2:] == [local, remote], args
elif args[:2] == ['image', 'push']:
    assert args[2:] == [remote], args
    if os.environ['SCENARIO'] != 'no_digest':
        print(f"{tag}: digest: sha256:{'d' * 64} size: 1234")
    if os.environ['SCENARIO'] == 'push_failed':
        sys.exit(1)
else:
    raise AssertionError(args)
""",
    )
    default_config = str(tmp_path / "docker-config")
    outcome = subprocess.run(
        ["bash", DEPLOY / "push-image.sh"],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "CI_SHA": SHA,
            "REGISTRY_PUSH_REPOSITORY": "registry.example/team/agent",
            "REGISTRY_PULL_REPOSITORY": pull_repository,
            "REGISTRY_USERNAME": "publisher",
            "REGISTRY_PASSWORD": "fixture password",
            "DOCKER_CONFIG": default_config,
            "DEFAULT_CONFIG": default_config,
            "GITHUB_OUTPUT": str(output),
            "GITHUB_RUN_ID": "42",
            "GITHUB_RUN_ATTEMPT": "2",
            "SCENARIO": scenario,
        },
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert (outcome.returncode == 0) == (expected_ref is not None), outcome.stderr.decode()
    assert output.read_text() == (f"image_ref={expected_ref}\n" if expected_ref else "")
    assert b"fixture password" not in outcome.stdout + outcome.stderr
