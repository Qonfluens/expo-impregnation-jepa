#!/usr/bin/env bash
# Copy the results of a submission to learn/outputs_cv_<prefix>/ (folds) and data/<prefix>/ (metadata),
# then aggregate with: Rscript learn/fit_stan_cv.R meta=data/<prefix>/metadata.csv cv=learn/outputs_cv_<prefix>
#   bash scaleway/fetch.sh <prefix>
set -euo pipefail
cd "$(dirname "$0")/.."
source scaleway/local.env
prefix="${1:?prefix}"
export RCLONE_CONFIG_SCW_TYPE=s3 RCLONE_CONFIG_SCW_PROVIDER=Scaleway RCLONE_CONFIG_SCW_REGION=fr-par \
       RCLONE_CONFIG_SCW_ENDPOINT=s3.fr-par.scw.cloud
RCLONE_CONFIG_SCW_ACCESS_KEY_ID="$(scw config get access-key)"
RCLONE_CONFIG_SCW_SECRET_ACCESS_KEY="$(scw config get secret-key)"
export RCLONE_CONFIG_SCW_ACCESS_KEY_ID RCLONE_CONFIG_SCW_SECRET_ACCESS_KEY
rclone copy "scw:$BUCKET/${ROOT:+$ROOT/}$prefix/cv" "learn/outputs_cv_$prefix"
rclone copy "scw:$BUCKET/${ROOT:+$ROOT/}$prefix/data" "data/$prefix"
rclone copy "scw:$BUCKET/${ROOT:+$ROOT/}$prefix/logs" "learn/outputs_cv_$prefix/logs"
