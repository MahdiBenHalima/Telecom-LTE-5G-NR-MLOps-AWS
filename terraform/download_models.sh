
#!/bin/bash
set -euo pipefail

BUCKET="${MODEL_BUCKET:?Set MODEL_BUCKET}"
DEST="/opt/radio-mlops/models/final_candidates"

mkdir -p "$DEST"

aws s3 sync \
  "s3://${BUCKET}/models/final_candidates/" \
  "$DEST/" \
  --region us-east-1

echo "Models downloaded successfully"

ls -lh "$DEST"
