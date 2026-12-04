
#!/bin/bash
set -euo pipefail

# ==========================================
# AWS MLOps - SQLite Backup
# ==========================================

APP_DIR="/opt/radio-mlops"
DATA_DIR="${APP_DIR}/data"

BUCKET="${MODEL_BUCKET:?Set MODEL_BUCKET}"
REGION="us-east-1"

TIMESTAMP=$(date -u +%Y%m%d-%H%M%S)
BACKUP_PREFIX="backups/sqlite/${TIMESTAMP}"

echo "========================================"
echo "AWS MLOps - SQLite Backup"
echo "========================================"

# 1. Check data directory

echo "Checking SQLite data directory..."

if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: Data directory does not exist."
    exit 1
fi

# 2. Stop API to ensure consistent SQLite backup

echo "Stopping API container..."

if docker inspect radio-mlops-api >/dev/null 2>&1; then
    docker stop radio-mlops-api
else
    echo "ERROR: API container not found."
    exit 1
fi

# 3. Find SQLite databases

echo "Searching for SQLite databases..."

shopt -s nullglob

DB_FILES=("$DATA_DIR"/*.db)

if [ "${#DB_FILES[@]}" -eq 0 ]; then
    echo "ERROR: No SQLite databases found."
    exit 1
fi

echo "Found ${#DB_FILES[@]} SQLite database(s)."

# 4. Upload databases to S3

echo "Uploading SQLite databases..."

for DB_FILE in "${DB_FILES[@]}"; do

    FILE_NAME=$(basename "$DB_FILE")
    FILE_SIZE=$(stat -c%s "$DB_FILE")

    if [ "$FILE_SIZE" -le 0 ]; then
        echo "ERROR: Empty database: $FILE_NAME"
        exit 1
    fi

    echo "Backing up: $FILE_NAME"

    aws s3 cp \
        "$DB_FILE" \
        "s3://${BUCKET}/${BACKUP_PREFIX}/${FILE_NAME}" \
        --region "$REGION"

    # Verify uploaded file size

    S3_SIZE=$(aws s3api head-object \
        --bucket "$BUCKET" \
        --key "${BACKUP_PREFIX}/${FILE_NAME}" \
        --region "$REGION" \
        --query ContentLength \
        --output text)

    if [ "$S3_SIZE" != "$FILE_SIZE" ]; then
        echo "ERROR: S3 file size mismatch: $FILE_NAME"
        exit 1
    fi

    echo "Verified: $FILE_NAME ($FILE_SIZE bytes)"

done

# 5. Report backup details to cleanup.ps1

echo "========================================"
echo "SQLite backup completed successfully."
echo "BACKUP_PREFIX=${BACKUP_PREFIX}"
echo "BACKUP_COUNT=${#DB_FILES[@]}"
echo "========================================"
