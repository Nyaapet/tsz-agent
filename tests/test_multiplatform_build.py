from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "build-multiplatform.sh"


def run_script(
    tmp_path: Path, *args: str, **env_overrides: str
) -> subprocess.CompletedProcess[str]:
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$FAKE_DOCKER_ARGS"\n')
    docker.chmod(0o755)
    environment = os.environ.copy()
    environment.update(
        PATH=f"{tmp_path}:{environment['PATH']}",
        FAKE_DOCKER_ARGS=str(tmp_path / "args"),
        **env_overrides,
    )
    return subprocess.run(
        [str(SCRIPT), *args],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_load_requires_one_platform(tmp_path: Path) -> None:
    result = run_script(
        tmp_path,
        "load",
        "example/tsz-agent:test",
        MULTIPLATFORM_PLATFORMS="linux/amd64,linux/arm64",
    )

    assert result.returncode == 2
    assert "exactly one platform" in result.stderr
    assert not (tmp_path / "args").exists()


def test_rejects_unsupported_platform(tmp_path: Path) -> None:
    result = run_script(
        tmp_path,
        "oci",
        "example/tsz-agent:test",
        MULTIPLATFORM_PLATFORMS="linux/386",
        MULTIPLATFORM_OUTPUT=str(tmp_path / "image.tar"),
    )

    assert result.returncode == 2
    assert "unsupported platform" in result.stderr
    assert not (tmp_path / "args").exists()


def test_oci_build_passes_manifest_platforms_and_labels(tmp_path: Path) -> None:
    archive = tmp_path / "image.tar"
    result = run_script(
        tmp_path,
        "oci",
        "example/tsz-agent:test",
        ".",
        MULTIPLATFORM_OUTPUT=str(archive),
        IMAGE_REVISION="0123456789abcdef0123456789abcdef01234567",
        BUILDX_BUILDER="sbx-builder",
    )

    assert result.returncode == 0
    assert (tmp_path / "args").read_text().splitlines() == [
        "buildx",
        "build",
        "--platform",
        "linux/amd64,linux/arm64",
        "--provenance=false",
        "--tag",
        "example/tsz-agent:test",
        "--label",
        "org.opencontainers.image.revision=0123456789abcdef0123456789abcdef01234567",
        "--builder",
        "sbx-builder",
        "--output",
        f"type=oci,dest={archive}",
        ".",
    ]


def test_load_builds_single_arm64_image(tmp_path: Path) -> None:
    result = run_script(
        tmp_path,
        "load",
        "example/tsz-agent:test",
        ".",
        MULTIPLATFORM_PLATFORMS="linux/arm64",
    )

    assert result.returncode == 0
    assert (tmp_path / "args").read_text().splitlines()[-2:] == ["--load", "."]
