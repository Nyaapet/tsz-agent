"""Run the push benchmark offline with a Docker CLI stand-in."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCHMARK = Path(__file__).resolve().parents[1] / "deploy/benchmarks/acr-push/benchmark.sh"
REPOSITORY = "crpi-example.cn-hangzhou.personal.cr.aliyuncs.com/benchmark/agent"
DOCKER = f"""#!{sys.executable}
import hashlib
import json
import os
import sys
from pathlib import Path

state_path = Path(os.environ['FAKE_STATE'])
state = json.loads(state_path.read_text())
args = sys.argv[1:]
phase = args[-1].rsplit('-', 1)[-1]
scenario = os.environ['SCENARIO']
repository = os.environ['ACR_BENCHMARK_REPOSITORY']

if args[:2] == ['buildx', 'build']:
    context = Path(args[-1])
    image = args[args.index('--tag') + 1]
    phase = image.rsplit('-', 1)[-1]
    assert image == f'{{repository}}:bench-42-2-{{phase}}', image
    assert args[args.index('--platform') + 1] == 'linux/amd64'
    assert '--load' in args
    assert context.joinpath('dependency.bin').stat().st_size == 90 * 1024**2
    assert context.joinpath('application.bin').stat().st_size == 1024**2
    layers = []
    for filename in ('dependency.bin', 'application.bin'):
        with context.joinpath(filename).open('rb') as source:
            layers.append('sha256:' + hashlib.file_digest(source, 'sha256').hexdigest())
    if scenario == 'different_dependency' and phase == 'warm':
        layers[0] = 'sha256:' + '1' * 64
    state['layers'][image] = layers
    event = f'build:{{phase}}'
elif args[:2] == ['image', 'inspect']:
    print(' '.join(state['layers'][args[-1]]))
    sys.exit(0)
elif args[0] == 'login':
    assert args == ['login', '--username', 'benchmark', '--password-stdin', repository.split('/')[0]]
    assert sys.stdin.read().strip() == os.environ['FIXTURE_INPUT']
    assert os.environ['DOCKER_CONFIG'] != os.environ['DEFAULT_CONFIG']
    state['auth_directory'] = os.environ['DOCKER_CONFIG']
    event = 'login'
elif args[:2] == ['image', 'push']:
    assert args[2:] == [f'{{repository}}:bench-42-2-{{phase}}'], args
    assert os.environ['DOCKER_CONFIG'] == state['auth_directory']
    if phase == 'warm':
        print('shared-layer: Layer already exists')
    if scenario != 'missing_digest':
        digest = 'c' * 64 if phase == 'cold' else 'd' * 64
        print(f'bench-42-2-{{phase}}: digest: sha256:{{digest}} size: 123')
    event = f'push:{{phase}}'
else:
    raise AssertionError(args)
state['events'].append(event)
state_path.write_text(json.dumps(state))
if scenario == 'cold_failed' and event == 'push:cold':
    sys.exit(1)
"""


@pytest.mark.parametrize(
    ("scenario", "events"),
    [
        ("ok", ["build:cold", "build:warm", "login", "push:cold", "push:warm"]),
        ("cold_failed", ["build:cold", "build:warm", "login", "push:cold"]),
        ("missing_digest", ["build:cold", "build:warm", "login", "push:cold"]),
        ("different_dependency", ["build:cold", "build:warm"]),
        ("non_acr_target", []),
    ],
)
def test_benchmark_uses_one_shared_layer_and_only_pushes_to_acr(tmp_path, scenario, events):
    docker = tmp_path / "docker"
    docker.write_text(DOCKER)
    docker.chmod(0o755)
    state_path = tmp_path / "docker.json"
    state_path.write_text(json.dumps({"events": [], "layers": {}}))
    summary = tmp_path / "summary"
    default_config = str(tmp_path / "default-config")
    fixture_input = "not a registry credential"
    outcome = subprocess.run(
        ["bash", BENCHMARK],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "TMPDIR": str(tmp_path),
            "ACR_BENCHMARK_REPOSITORY": "ghcr.io/example/agent"
            if scenario == "non_acr_target"
            else REPOSITORY,
            "ACR_BENCHMARK_USERNAME": "benchmark",
            "ACR_BENCHMARK_PASSWORD": fixture_input,
            "FIXTURE_INPUT": fixture_input,
            "GITHUB_RUN_ID": "42",
            "GITHUB_RUN_ATTEMPT": "2",
            "GITHUB_STEP_SUMMARY": str(summary),
            "DOCKER_CONFIG": default_config,
            "DEFAULT_CONFIG": default_config,
            "FAKE_STATE": str(state_path),
            "SCENARIO": scenario,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert (outcome.returncode == 0) == (scenario == "ok"), outcome.stderr
    assert fixture_input not in outcome.stdout + outcome.stderr
    state = json.loads(state_path.read_text())
    assert state["events"] == events
    if "auth_directory" in state:
        assert not Path(state["auth_directory"]).exists()
    if scenario == "ok":
        cold, warm = state["layers"].values()
        assert cold[0] == warm[0]
        assert cold[1] != warm[1]
        rows = {
            line.split("|")[1].strip(): line
            for line in summary.read_text().splitlines()
            if line.startswith("|")
        }
        assert "| success | 0 | `sha256:" + "c" * 64 + "` |" in rows["cold"]
        assert "| success | 1 | `sha256:" + "d" * 64 + "` |" in rows["warm"]
    elif scenario in {"cold_failed", "missing_digest"}:
        assert "| cold |" in summary.read_text()
        assert "| failed |" in summary.read_text()
        assert "| warm |" not in summary.read_text()
