#!/bin/sh
# One fold of the block cross-validation, then copy the results to Object Storage.
# Environment:
#   FOLD      test block (0..7)
#   GEN_SET   generate.py --set overrides (default: patch.substance_channel=true)
#   RUNNER    cv (default: run_cv.py + fit_stan_cv.R), twoenc (learn/two_encoders.py, no Stan) or
#             hier (learn/fit_stan_hier.R on a fold already in the bucket under PREFIX; no generation;
#             CV_ARGS = its options, e.g. "variant=crops"; uploads fold_k/stan_hier_*.csv only)
#   CV_ARGS   extra arguments of the runner (e.g. "--seeds 0 1 2")
#   NCORES    torch threads and Stan chains in parallel (default: all cores)
#   BUCKET, PREFIX  destination s3://BUCKET/PREFIX/ (if BUCKET is empty, nothing is copied)
#   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY  Object Storage keys (job secrets)
set -u
FOLD="${FOLD:?FOLD}"
NC="${NCORES:-$(nproc)}"
OUT=/tmp/out
mkdir -p "$OUT/cv" "$OUT/data" "$OUT/logs"
LOG="$OUT/logs/fold_${FOLD}.log"
cd /opt/expo
if [ "${RUNNER:-cv}" = "hier" ]; then
  export RCLONE_CONFIG_SCW_TYPE=s3 RCLONE_CONFIG_SCW_PROVIDER=Scaleway RCLONE_CONFIG_SCW_ENV_AUTH=true \
         RCLONE_CONFIG_SCW_REGION=fr-par RCLONE_CONFIG_SCW_ENDPOINT=s3.fr-par.scw.cloud
  P="scw:$BUCKET/${PREFIX:?PREFIX}"
  TAG=$(printf %s "${CV_ARGS:-}" | tr -c "A-Za-z0-9.,=" "_" | tr -d "=")
  LOG="$OUT/logs/hier_fold_${FOLD}${TAG:+_$TAG}.log"
  {
    rclone copy "$P/cv/fold_$FOLD" "$OUT/cv/fold_$FOLD" &&
    rclone copy "$P/data/metadata.csv" /tmp/data &&
    # shellcheck disable=SC2086
    Rscript learn/fit_stan_hier.R cv="$OUT/cv" meta=/tmp/data/metadata.csv folds="$FOLD" cores="$NC" ${CV_ARGS:-}
  } > "$LOG" 2>&1
  status=$?
  echo "== exit $status ($(date -u +%FT%TZ))" >> "$LOG"
  cat "$LOG"
  rclone copy "$OUT/cv/fold_$FOLD" "$P/cv/fold_$FOLD/" --include "stan_hier_*.csv" || status=1
  rclone copy "$OUT/logs" "$P/logs/" || status=1
  exit "$status"
fi
{
  echo "== generate ($(date -u +%FT%TZ))"
  # shellcheck disable=SC2086
  /opt/venv/bin/python generate.py --no-r --set ${GEN_SET:-patch.substance_channel=true} --out /tmp/data &&
  if [ "${RUNNER:-cv}" = "twoenc" ]; then
    echo "== two_encoders fold $FOLD ($(date -u +%FT%TZ))" &&
    # shellcheck disable=SC2086
    /opt/venv/bin/python learn/two_encoders.py --data /tmp/data --out "$OUT/cv" --folds "$FOLD" --threads "$NC" ${CV_ARGS:-} &&
    cp "$OUT/cv/args.json" "$OUT/cv/fold_$FOLD/"
  else
    echo "== run_cv fold $FOLD ($(date -u +%FT%TZ))" &&
    # shellcheck disable=SC2086
    /opt/venv/bin/python learn/run_cv.py --data /tmp/data --out "$OUT/cv" --folds "$FOLD" --threads "$NC" ${CV_ARGS:-} &&
    echo "== fit_stan_cv fold $FOLD ($(date -u +%FT%TZ))" &&
    Rscript learn/fit_stan_cv.R meta=/tmp/data/metadata.csv cv="$OUT/cv" folds="$FOLD" chains=4
  fi
} > "$LOG" 2>&1
status=$?
echo "== exit $status ($(date -u +%FT%TZ))" >> "$LOG"
cat "$LOG"
cp /tmp/data/*.csv /tmp/data/*.json "$OUT/data/" 2>/dev/null
cp "$OUT/cv/cv_args.json" "$OUT/cv/fold_$FOLD/" 2>/dev/null
if [ -n "${BUCKET:-}" ]; then
  export RCLONE_CONFIG_SCW_TYPE=s3 RCLONE_CONFIG_SCW_PROVIDER=Scaleway RCLONE_CONFIG_SCW_ENV_AUTH=true \
         RCLONE_CONFIG_SCW_REGION=fr-par RCLONE_CONFIG_SCW_ENDPOINT=s3.fr-par.scw.cloud
  P="scw:$BUCKET/${PREFIX:-test}"
  rclone copy "$OUT/cv/fold_$FOLD" "$P/cv/fold_$FOLD/" || status=1
  rclone copy "$OUT/data" "$P/data/" || status=1
  rclone copy "$OUT/logs" "$P/logs/" || status=1
fi
exit "$status"
