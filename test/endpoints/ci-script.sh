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
echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USERNAME" --password-stdin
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
echo "$CI_JOB_TOKEN" | docker login -u "$CI_REGISTRY_USER" --password-stdin "$CI_REGISTRY"
docker push "$IMAGE"
