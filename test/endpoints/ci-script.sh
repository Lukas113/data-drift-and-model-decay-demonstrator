#!/usr/bin/env bash
# check input
set -euo pipefail  # exit on error, undefined var, or pipe failure

# Required environment variables
: "${DOCKERFILE:?Missing required variable: DOCKERFILE}"
: "${IMAGE_REF:?Missing required variable: IMAGE_REF (format: <image-name>:<tag>)}"
: "${MODEL_URL:?Missing required variable: MODEL_URL}"

# Optional environment variables
INFERENCE_IMAGE_SIZE="${INFERENCE_IMAGE_SIZE:-'(640,480)'}"  # W,H

# build-img
IMAGE="${CI_REGISTRY_IMAGE}/${IMAGE_REF}"
export DOCKER_TLS_VERIFY=0 DOCKER_HOST="tcp://docker:2375"
echo "Building ${IMAGE} from ${DOCKERFILE} ..."
docker build -f "$DOCKERFILE" -t "$IMAGE" .

# test-img
echo "Running endpoint tests..."
if ! python test/endpoints/endpoints.py; then
  echo "❌ Endpoint tests failed. Not pushing image."
  exit 1
fi

# push img
echo "Pushing ${IMAGE}"
docker push "$IMAGE"
