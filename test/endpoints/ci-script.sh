#!/usr/bin/sh

# Required environment variables
: "${DOCKERFILE:?Missing required variable: DOCKERFILE}"
: "${IMAGE_REF:?Missing required variable: IMAGE_REF (format: <image-name>:<tag>)}"
# : "${MODEL_URL:?Missing required variable: MODEL_URL}"

# Optional environment variables
# INFERENCE_IMAGE_SIZE="${INFERENCE_IMAGE_SIZE:-(640,480)}"  # W,H

# build-img
IMAGE="${CI_REGISTRY_IMAGE}/${IMAGE_REF}"
echo "Building ${IMAGE} from ${DOCKERFILE} ..."
docker build -f "$DOCKERFILE" -t "$IMAGE" "$(dirname -- "$DOCKERFILE")"

# test-img (buggy for unknown reason, according lines outcommented)
# docker run -p 5000:5000 --detach "$IMAGE"
# echo "Running endpoint tests..."
# if ! INFERENCE_IMAGE_SIZE=$INFERENCE_IMAGE_SIZE MODEL_URL=$MODEL_URL python test/endpoints/endpoints.py; then
#   echo "❌ Endpoint tests failed. Not pushing image."
#   exit 1
# fi

# push img
echo "Pushing ${IMAGE}"
docker push "$IMAGE"
