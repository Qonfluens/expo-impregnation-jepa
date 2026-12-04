#!/usr/bin/env bash
# Start one Serverless Job run per fold; results go to s3://$BUCKET/$ROOT/<prefix>/.
#   bash scaleway/submit.sh <prefix> [fold ...]          # default folds 0..7
#   GEN_SET="patch.substance_channel=true" CV_ARGS="--seeds 0 1" bash scaleway/submit.sh subch-2026-12-04
#   RUNNER=twoenc GEN_SET="measurement.panel=true patch.crop_channels=true" bash scaleway/submit.sh te-base
set -euo pipefail
cd "$(dirname "$0")/.."
source scaleway/local.env
prefix="${1:?prefix}"
if [ $# -gt 1 ]; then folds=("${@:2}"); else folds=(0 1 2 3 4 5 6 7); fi
def=$(scw jobs definition list project-id="$PROJECT_ID" -o json | python3 -I -c \
  'import json,sys;print([x for x in json.load(sys.stdin) if x["name"]=="expo-jepa-cv"][0]["id"])')
log="scaleway/submitted_${prefix}.tsv"
for k in "${folds[@]}"; do
  id=$(scw jobs definition start "$def" \
    environment-variables.FOLD="$k" environment-variables.NCORES=4 \
    environment-variables.GEN_SET="${GEN_SET:-patch.substance_channel=true}" \
    environment-variables.CV_ARGS="${CV_ARGS:-}" environment-variables.RUNNER="${RUNNER:-cv}" \
    environment-variables.BUCKET="$BUCKET" environment-variables.PREFIX="${ROOT:+$ROOT/}$prefix" \
    -o json | python3 -I -c 'import json,sys;d=json.load(sys.stdin);print(d["job_runs"][0]["id"])')
  printf '%s\t%s\n' "$k" "$id" | tee -a "$log"
done
echo "run ids in $log; follow with: scw jobs run list -o human"
