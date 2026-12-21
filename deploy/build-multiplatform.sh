#!/usr/bin/env bash
# Build a tsz-agent image for one platform or a multi-platform OCI manifest.
set -euo pipefail

fail() {
  printf 'Multi-platform build: %s\n' "$1" >&2
  exit 2
}

[[ $# -ge 2 && $# -le 3 ]] || fail "usage: $0 MODE IMAGE [CONTEXT]"
mode=$1
image=$2
context=${3:-.}
[[ "$image" =~ ^[A-Za-z0-9][A-Za-z0-9./:_-]*$ ]] || fail "invalid image reference"
[[ -d "$context" ]] || fail "build context does not exist"

platforms=${MULTIPLATFORM_PLATFORMS:-linux/amd64,linux/arm64}
IFS=, read -r -a platform_list <<< "$platforms"
[[ ${#platform_list[@]} -ge 1 && ${#platform_list[@]} -le 2 ]] || fail "use one or two supported platforms"
for platform in "${platform_list[@]}"; do
  [[ "$platform" == linux/amd64 || "$platform" == linux/arm64 ]] \
    || fail "unsupported platform: $platform"
done
if [[ ${#platform_list[@]} -eq 2 && "${platform_list[0]}" == "${platform_list[1]}" ]]; then
  fail "duplicate platform"
fi

case "$mode" in
  push|oci|load) ;;
  *) fail "mode must be push, oci, or load" ;;
esac

output=${MULTIPLATFORM_OUTPUT:-}
case "$mode" in
  push)
    [[ -z "$output" ]] || fail "MULTIPLATFORM_OUTPUT is only valid in oci mode"
    output_args=(--push)
    ;;
  oci)
    [[ -n "$output" ]] || fail "MULTIPLATFORM_OUTPUT is required in oci mode"
    [[ "$output" != */ ]] || fail "MULTIPLATFORM_OUTPUT must be an archive path"
    output_args=(--output "type=oci,dest=$output")
    ;;
  load)
    [[ -z "$output" ]] || fail "MULTIPLATFORM_OUTPUT is only valid in oci mode"
    [[ ${#platform_list[@]} -eq 1 ]] || fail "load mode accepts exactly one platform"
    output_args=(--load)
    ;;
esac

build_args=(
  buildx build
  --platform "$platforms"
  --provenance=false
  --tag "$image"
)
if [[ -n "${IMAGE_REVISION:-}" ]]; then
  [[ "${IMAGE_REVISION}" =~ ^[0-9a-f]{40}$ ]] || fail "IMAGE_REVISION must be a 40-character commit SHA"
  build_args+=(--label "org.opencontainers.image.revision=${IMAGE_REVISION}")
fi
if [[ -n "${BUILDX_BUILDER:-}" ]]; then
  build_args+=(--builder "$BUILDX_BUILDER")
fi
build_args+=("${output_args[@]}" "$context")
exec docker "${build_args[@]}"
