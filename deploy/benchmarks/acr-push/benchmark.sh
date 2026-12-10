#!/usr/bin/env bash
# Push two synthetic images to an ACR Personal benchmark repository. Do not deploy.
set -euo pipefail
umask 077

fail() {
  printf 'ACR benchmark: %s\n' "$1" >&2
  exit 1
}

repository=${ACR_BENCHMARK_REPOSITORY:-}
[[ "$repository" =~ ^(crpi-[a-z0-9]+[.][a-z0-9-]+[.]personal[.]cr|registry[.][a-z0-9-]+)[.]aliyuncs[.]com(/[a-z0-9][a-z0-9._-]*){2}$ ]] \
  || fail 'expected an ACR Personal public hostname, namespace and benchmark repository'
[[ "$GITHUB_RUN_ID" =~ ^[1-9][0-9]*$ && "$GITHUB_RUN_ATTEMPT" =~ ^[1-9][0-9]*$ ]] \
  || fail 'invalid benchmark run identity'
[[ -n "${ACR_BENCHMARK_USERNAME:-}" && -n "${ACR_BENCHMARK_PASSWORD:-}" ]] \
  || fail 'missing benchmark credentials'
username=$ACR_BENCHMARK_USERNAME
password=$ACR_BENCHMARK_PASSWORD
unset ACR_BENCHMARK_USERNAME ACR_BENCHMARK_PASSWORD

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
context="$scratch/context"
mkdir "$context"
cat > "$context/Dockerfile" <<'DOCKERFILE'
FROM scratch
COPY dependency.bin /dependency.bin
COPY application.bin /application.bin
DOCKERFILE

# Random bytes keep the transmitted sizes close to the intended payload sizes.
write_fixture() {
  python3 - "$1" "$2" <<'PYTHON'
import os
import sys
from pathlib import Path

Path(sys.argv[1]).write_bytes(os.urandom(int(sys.argv[2]) * 1024**2))
PYTHON
}

load_image() {
  docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
    --load --tag "$1" "$context"
}

prefix="$repository:bench-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
cold="$prefix-cold"
warm="$prefix-warm"
write_fixture "$context/dependency.bin" 90
write_fixture "$context/application.bin" 1
load_image "$cold"
write_fixture "$context/application.bin" 1
load_image "$warm"

layer_pair='^sha256:[0-9a-f]{64} sha256:[0-9a-f]{64}$'
cold_layers=$(docker image inspect --format '{{join .RootFS.Layers " "}}' "$cold")
warm_layers=$(docker image inspect --format '{{join .RootFS.Layers " "}}' "$warm")
[[ "$cold_layers" =~ $layer_pair && "$warm_layers" =~ $layer_pair \
  && "${cold_layers%% *}" == "${warm_layers%% *}" \
  && "${cold_layers##* }" != "${warm_layers##* }" ]] \
  || fail 'expected two images with one shared dependency layer and different application layers'

registry=${repository%%/*}
export DOCKER_CONFIG="$scratch/docker"
mkdir "$DOCKER_CONFIG"
# Keep Registry credentials in a job-local file, not a discovered helper.
printf '{"auths":{"%s":{}}}\n' "$registry" > "$DOCKER_CONFIG/config.json"

printf '## ACR push benchmark\n\n| Phase | Seconds | Result | Existing layers reported | Manifest digest |\n| --- | ---: | --- | ---: | --- |\n' >> "$GITHUB_STEP_SUMMARY"
start=$SECONDS
if printf '%s\n' "$password" | docker login --username "$username" --password-stdin "$registry"; then
  printf '| login | %s | success | — | — |\n' "$((SECONDS - start))" >> "$GITHUB_STEP_SUMMARY"
else
  printf '| login | %s | failed | — | — |\n' "$((SECONDS - start))" >> "$GITHUB_STEP_SUMMARY"
  fail 'registry login failed'
fi
unset password

measure_push() {
  local phase=$1 ref=$2 start=$SECONDS elapsed digest existing log="$scratch/$1.log"
  if ! docker image push "$ref" | tee "$log"; then
    printf '| %s | %s | failed | — | — |\n' "$phase" "$((SECONDS - start))" >> "$GITHUB_STEP_SUMMARY"
    fail "$phase push failed"
  fi
  elapsed=$((SECONDS - start))
  digest=$(awk -v "tag=${ref##*:}:" '$1 == tag && $2 == "digest:" { print $3 }' "$log")
  if [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    printf '| %s | %s | failed | — | — |\n' "$phase" "$elapsed" >> "$GITHUB_STEP_SUMMARY"
    fail "$phase push did not report a valid manifest digest"
  fi
  existing=$(awk '/: Layer already exists/ { seen[$1]=1 } END { for (id in seen) count++; print count+0 }' "$log")
  printf '| %s | %s | success | %s | `%s` |\n' "$phase" "$elapsed" "$existing" "$digest" >> "$GITHUB_STEP_SUMMARY"
}

measure_push cold "$cold"
measure_push warm "$warm"
