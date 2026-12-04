#!/usr/bin/env bash
# Build and push the image, then create (once) the bucket and the job definition,
# or point the existing definition to the new image.
#   bash scaleway/setup.sh
# Account-specific identifiers come from scaleway/local.env (not in git):
#   PROJECT_ID, REGISTRY (e.g. rg.fr-par.scw.cloud/<namespace>), BUCKET, ROOT (prefix in the bucket),
#   SECRET_ACCESS_KEY_ID_REF, SECRET_SECRET_KEY_REF (Secret Manager ids of the Object Storage keys)
set -euo pipefail
cd "$(dirname "$0")/.."
source scaleway/local.env
NAME=expo-jepa-cv
TAG="$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . ':!scaleway/local.env' || echo -dirty)-$(date +%Y%m%d%H%M)"
IMAGE="$REGISTRY/$NAME:$TAG"

ns="${REGISTRY##*/}"
if ! scw registry namespace list name="$ns" -o json | python3 -I -c \
  'import json,sys;sys.exit(0 if any(x["name"]=="'"$ns"'" for x in json.load(sys.stdin)) else 1)'; then
  scw registry namespace create name="$ns" project-id="$PROJECT_ID" is-public=false
fi
docker build -f scaleway/Dockerfile ${BASE:+--build-arg BASE="$BASE"} -t "$NAME:$TAG" -t "$IMAGE" .
scw registry login
docker push "$IMAGE"

if ! scw object bucket get "$BUCKET" >/dev/null 2>&1; then
  scw object bucket create name="$BUCKET"
fi

def=$(scw jobs definition list project-id="$PROJECT_ID" -o json | python3 -I -c \
  'import json,sys;d=[x for x in json.load(sys.stdin) if x["name"]=="'"$NAME"'"];print(d[0]["id"] if d else "")')
if [ -z "$def" ]; then
  def=$(scw jobs definition create name="$NAME" cpu-limit=4000 memory-limit=12288 local-storage-capacity=8192 \
        image-uri="$IMAGE" project-id="$PROJECT_ID" job-timeout=4h \
        description="expo-impregnation-jepa: one block-CV fold (scaleway/entrypoint.sh)" -o json |
        python3 -I -c 'import json,sys;print(json.load(sys.stdin)["id"])')
  scw jobs secret create job-definition-id="$def" \
    secrets.0.secret-manager-id="$SECRET_ACCESS_KEY_ID_REF" secrets.0.secret-manager-version=latest \
    secrets.0.env-var-name=AWS_ACCESS_KEY_ID \
    secrets.1.secret-manager-id="$SECRET_SECRET_KEY_REF" secrets.1.secret-manager-version=latest \
    secrets.1.env-var-name=AWS_SECRET_ACCESS_KEY
else
  scw jobs definition update "$def" image-uri="$IMAGE"
fi
echo "job definition $NAME = $def, image $IMAGE"
