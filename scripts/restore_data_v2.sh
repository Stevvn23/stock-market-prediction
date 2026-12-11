#!/usr/bin/env bash
# restore_data_v2.sh
# Run at the start of the v2 workflow job. Restores the append-only v2 files from the `data` branch so that
# predict_v2.py and score_v2.py extend the real history instead of starting an empty one.
#
# Raw prices are NOT restored: fetch_data_v2.py downloads them again every run.
# If the data branch or the files do not exist yet (very first run) there is nothing to restore, which is fine.
# The v1 files on the same branch are never touched.

set -euo pipefail

DATA_BRANCH="${DATA_BRANCH:-data}"
REMOTE="${REMOTE:-origin}"
FILES=(
  "data/predictions/forecasts_v2.csv"
  "data/predictions/pipeline_logs_v2.csv"
  "data/predictions/live_scores_v2.csv"
)

mkdir -p data/predictions

if ! git ls-remote --exit-code --heads "$REMOTE" "$DATA_BRANCH" >/dev/null 2>&1; then
  echo "restore_data_v2: branch '$DATA_BRANCH' does not exist yet; starting with empty files."
  exit 0
fi

git fetch --no-tags --depth=1 "$REMOTE" "$DATA_BRANCH"

for f in "${FILES[@]}"; do
  if git cat-file -e "FETCH_HEAD:$f" 2>/dev/null; then
    git show "FETCH_HEAD:$f" > "$f"
    echo "restore_data_v2: restored $f ($(wc -l < "$f") lines)"
  else
    echo "restore_data_v2: $f not on '$DATA_BRANCH' yet."
  fi
done
