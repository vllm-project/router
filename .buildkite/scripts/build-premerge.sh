#!/usr/bin/env bash
# Both premerge jobs can use the same dependency image.
set -euo pipefail

case "${1:-}" in
  rust|wheel) job=$1 ;;
  *) echo "usage: $0 rust|wheel" >&2; exit 2 ;;
esac

registry=public.ecr.aws/q9t5s3a7/vllm-ci-test-repo
dockerfile=docker/Dockerfile.ci-rust
key=$(
  {
    printf '%s\n' "${RUST_IMAGE:?}"
    sha256sum Cargo.toml Cargo.lock .cargo/config.toml "$dockerfile" \
      .buildkite/ci_apt_packages.conf .buildkite/scripts/install_packages.sh
  } | sha256sum | cut -c1-24
)
cache="$registry:router-rust-deps-$key"
echo "Premerge dependency image: $cache"

warn_cache() {
  local message="Router Rust cache $1 for $cache"
  echo "Warning: $message" >&2
  buildkite-agent annotate "$message" --style warning --context router-rust-cache ||
    echo "Could not annotate the Buildkite build" >&2
}

restore_cache() {
  if docker pull "$cache"; then
    image=$cache
  else
    echo "Could not restore $cache, using $RUST_IMAGE" >&2
  fi
}

prepare_rust_cache() {
  # docker manifest inspect can report "no such manifest" on HTTP 401.
  # Only accept Buildx's not-found response for this exact image.
  local error status=0
  error=$(timeout 30s docker buildx imagetools inspect --raw "$cache" 2>&1 >/dev/null) || status=$?
  if (( status == 0 )); then
    restore_cache
  elif [[ $status == 1 && $error == "ERROR: $cache: not found" ]]; then
    if docker build --build-arg "RUST_IMAGE=$RUST_IMAGE" -f "$dockerfile" -t "$cache" .; then
      image=$cache
      publish_cache || warn_cache "publication failed"
    else
      warn_cache "build failed"
    fi
  elif (( status == 124 )); then
    echo "Warning: skipping cache creation because the lookup timed out after 30s" >&2
  else
    echo "Warning: skipping cache creation after a failed lookup (exit $status) $error" >&2
  fi
}

publish_cache() (
  # Keep ECR credentials out of the checkout and the build containers.
  DOCKER_CONFIG=$(mktemp -d) || return 1
  export DOCKER_CONFIG
  trap 'rm -rf "$DOCKER_CONFIG"' EXIT
  aws ecr-public get-login-password --region us-east-1 \
    | docker login --username AWS --password-stdin public.ecr.aws || return 1
  docker push "$cache"
)

image=$RUST_IMAGE
if [[ ${BUILDKITE_PULL_REQUEST:-} =~ ^[0-9]+$ ]]; then
  # PRs only read the public cache. A new dependency graph can build cold.
  restore_cache
elif [[ ${BUILDKITE_PULL_REQUEST:-} == false &&
        ${BUILDKITE_BRANCH:-} == "${BUILDKITE_PIPELINE_DEFAULT_BRANCH:?}" ]]; then
  if [[ $job == rust ]]; then
    prepare_rust_cache
  else
    # The parallel wheel job can miss while Rust is still seeding.
    restore_cache
  fi
fi

echo "Building $job with $image"
docker run --rm --init -v "$PWD:/workdir" -w /workdir \
  -e CARGO_INCREMENTAL=0 -e RUST_BACKTRACE=1 \
  -e CARGO_PROFILE_RELEASE_LTO=false -e CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  "$image" bash -ec '
    if [[ $1 == rust ]]; then
      if [[ -z ${CARGO_TARGET_DIR:-} ]]; then
        bash .buildkite/scripts/install_packages.sh rust
      fi
      cargo build --release
      if [[ -n ${CARGO_TARGET_DIR:-} ]]; then
        mkdir -p target/release
        cp "$CARGO_TARGET_DIR/release/vllm-router" target/release/
      fi
    else
      if [[ -n ${CARGO_TARGET_DIR:-} ]]; then
        source /tmp/venv/bin/activate
      else
        source .buildkite/scripts/install_packages.sh python-wheel
      fi
      # The wheel builds from a temporary sdist outside the checkout.
      # Give Cargo the same PCRE2 settings there as in the dependency image.
      cp .cargo/config.toml "$CARGO_HOME/config.toml"
      python -m build
    fi
  ' bash "$job"
