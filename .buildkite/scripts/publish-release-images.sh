#!/bin/bash
# Publish x86_64 nightly and release images to DockerHub.
#
# Usage:
#   publish-release-images.sh            # release mode (default)
#   publish-release-images.sh release
#   publish-release-images.sh nightly
#
# Expects x86_64 images already pushed by the matching build steps:
#   nightly:  vllm/vllm-router:nightly-x86_64
#   release:  vllm/vllm-router:v${RELEASE_VERSION}-x86_64
#
# Nightly tags:  nightly, nightly-YYYYMMDD-<sha7>
# Release tags:  v${VERSION}, latest-x86_64, latest

set -euo pipefail

MODE="${1:-release}"
DOCKERHUB_REPO="vllm/vllm-router"
COMMIT="${BUILDKITE_COMMIT:-}"

case "${MODE}" in
  release)
    RELEASE_VERSION=$(buildkite-agent meta-data get release-version --default "" | sed 's/^v//')
    if [ -z "${RELEASE_VERSION}" ]; then
      echo "ERROR: release-version metadata not set."
      echo "Fill the 'Provide Release version here' input step (X.Y.Z)."
      exit 1
    fi
    if ! [[ "${RELEASE_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-].*)?$ ]]; then
      echo "ERROR: invalid release version '${RELEASE_VERSION}'. Expected X.Y.Z"
      exit 1
    fi
    SRC_X86="${DOCKERHUB_REPO}:v${RELEASE_VERSION}-x86_64"
    TAGS=("v${RELEASE_VERSION}" "latest-x86_64" "latest")
    ;;
  nightly)
    if [ -z "${COMMIT}" ]; then
      echo "ERROR: BUILDKITE_COMMIT is not set"
      exit 1
    fi
    SRC_X86="${DOCKERHUB_REPO}:nightly-x86_64"
    TAGS=("nightly" "nightly-$(date +%Y%m%d)-${COMMIT:0:7}")
    ;;
  *)
    echo "Usage: $0 {release|nightly}"
    exit 2
    ;;
esac

docker pull "${SRC_X86}"
for tag in "${TAGS[@]}"; do
  docker tag "${SRC_X86}" "${DOCKERHUB_REPO}:${tag}"
  docker push "${DOCKERHUB_REPO}:${tag}"
done
