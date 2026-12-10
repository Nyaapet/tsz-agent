#!/usr/bin/env bash
# Publish the image already verified by the release smoke test.
set -euo pipefail
umask 077

fail() {
  printf 'Agent registry: %s\n' "$1" >&2
  exit 1
}

push_repository=${REGISTRY_PUSH_REPOSITORY:-}
pull_repository=${REGISTRY_PULL_REPOSITORY:-$push_repository}
registry=${push_repository%%/*}
[[ "$CI_SHA" =~ ^[0-9a-f]{40}$ ]] || fail "invalid CI commit"
[[ "$GITHUB_RUN_ID" =~ ^[1-9][0-9]*$ && "$GITHUB_RUN_ATTEMPT" =~ ^[1-9][0-9]*$ ]] \
  || fail "invalid deployment run identity"
for repository in "$push_repository" "$pull_repository"; do
  host=${repository%%/*}
  [[ "$repository" =~ ^[a-z0-9][a-z0-9.-]*(:[0-9]+)?(/[a-z0-9][a-z0-9._-]*)+$ \
    && ( "$host" == *.* || "$host" == *:* || "$host" == localhost ) ]] \
    || fail "expected a registry hostname and repository path without a tag or digest"
done
[[ -n "${REGISTRY_USERNAME:-}" && -n "${REGISTRY_PASSWORD:-}" ]] || fail "missing push credentials"

config=$(mktemp -d)
trap 'rm -f "$config/config.json"; rmdir "$config"' EXIT
export DOCKER_CONFIG="$config"
# Use a job-local auth file even when Docker can discover a credential helper.
printf '{"auths":{"%s":{}}}\n' "$registry" > "$config/config.json"
printf '%s\n' "$REGISTRY_PASSWORD" \
  | docker login --username "$REGISTRY_USERNAME" --password-stdin "$registry"
unset REGISTRY_PASSWORD

tag="sha-$CI_SHA-run-$GITHUB_RUN_ID-attempt-$GITHUB_RUN_ATTEMPT"
published="$push_repository:$tag"
docker image tag "tsz-agent:sha-$CI_SHA" "$published"
receipt=$(docker image push "$published")
digest=$(awk -v "tag=$tag:" '$1 == tag && $2 == "digest:" { print $3 }' <<< "$receipt")
[[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || fail "push did not report a valid manifest digest"
printf 'Agent registry: pushed %s@%s\n' "$push_repository" "$digest"
printf 'image_ref=%s@%s\n' "$pull_repository" "$digest" >> "$GITHUB_OUTPUT"
