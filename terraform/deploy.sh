
#!/bin/bash
set -euo pipefail

AWS_REGION="us-east-1"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:?Set AWS_ACCOUNT_ID}"
MODEL_BUCKET="${MODEL_BUCKET:?Set MODEL_BUCKET}"
ECR_REPOSITORY="radio-mlops-api"
IMAGE_TAG="${1:-latest}"

ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE="${ECR_REGISTRY}/${ECR_REPOSITORY}:${IMAGE_TAG}"

APP_DIR="/opt/radio-mlops"
CONTAINER_NAME="radio-mlops-api"
LOG_GROUP="/radio-mlops/fastapi"

echo "1. Preparing persistent storage..."
mkdir -p "${APP_DIR}/data"

echo "2. Checking Champion registry access..."

aws s3api head-object \
    --bucket ${MODEL_BUCKET} \
    --key model-registry/lte/champion.json \
    --region "${AWS_REGION}" >/dev/null

aws s3api head-object \
    --bucket ${MODEL_BUCKET} \
    --key model-registry/nr/champion.json \
    --region "${AWS_REGION}" >/dev/null

echo "3. Authenticating to ECR..."

aws ecr get-login-password --region "${AWS_REGION}" |
    docker login \
        --username AWS \
        --password-stdin "${ECR_REGISTRY}"

echo "4. Pulling image..."
docker pull "${IMAGE}"

echo "5. Preparing CloudWatch Logs..."

aws logs create-log-group \
    --log-group-name "${LOG_GROUP}" \
    --region "${AWS_REGION}" 2>/dev/null || true

aws logs put-retention-policy \
    --log-group-name "${LOG_GROUP}" \
    --retention-in-days 1 \
    --region "${AWS_REGION}"

echo "6. Checking previous container..."

PREVIOUS_IMAGE=""

if docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    PREVIOUS_IMAGE=$(docker inspect \
        --format='{{.Image}}' "${CONTAINER_NAME}")
fi

echo "Previous image: ${PREVIOUS_IMAGE:-none}"

docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

echo "7. Starting FastAPI with Champions..."

docker run -d \
    --name "${CONTAINER_NAME}" \
    --restart unless-stopped \
    -p 127.0.0.1:8000:8000 \
    -v "${APP_DIR}/data:/app/data" \
    -e AWS_REGION="${AWS_REGION}" \
    -e MODEL_BUCKET="${MODEL_BUCKET}" \
    --log-driver awslogs \
    --log-opt awslogs-region="${AWS_REGION}" \
    --log-opt awslogs-group="${LOG_GROUP}" \
    --log-opt awslogs-stream="fastapi-ec2" \
    "${IMAGE}"

echo "8. Checking API health..."

for attempt in $(seq 1 20); do
    if curl --fail --silent \
        http://127.0.0.1:8000/health; then

        echo
        echo "FastAPI deployment successful!"
        exit 0
    fi

    sleep 3
done

echo "ERROR: FastAPI health check failed."

docker logs --tail 100 "${CONTAINER_NAME}" || true
docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

if [ -n "${PREVIOUS_IMAGE}" ]; then
    echo "Rolling back to previous image..."

    docker run -d \
        --name "${CONTAINER_NAME}" \
        --restart unless-stopped \
        -p 127.0.0.1:8000:8000 \
        -v "${APP_DIR}/data:/app/data" \
        -e AWS_REGION="${AWS_REGION}" \
        -e MODEL_BUCKET="${MODEL_BUCKET}" \
        --log-driver awslogs \
        --log-opt awslogs-region="${AWS_REGION}" \
        --log-opt awslogs-group="${LOG_GROUP}" \
        --log-opt awslogs-stream="fastapi-ec2" \
        "${PREVIOUS_IMAGE}"

    echo "Previous image restarted."
fi

exit 1
