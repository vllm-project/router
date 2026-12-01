#!/usr/bin/env bash
set -euo pipefail

REPO="${RELEASE_ECR_REPO:?RELEASE_ECR_REPO is required}"
IMAGE="${REPO}:${BUILDKITE_BUILD_ID:?BUILDKITE_BUILD_ID is required}-$(uname -m)"

aws ecr-public get-login-password --region us-east-1 \
  | docker login --username AWS --password-stdin "${REPO%/*}"

DOCKER_BUILDKIT=1 docker build --tag "${IMAGE}" --progress plain -f docker/Dockerfile.router .
docker push "${IMAGE}"
