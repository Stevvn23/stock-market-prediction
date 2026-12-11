#!/usr/bin/env bash
# publish_data_v2.sh
# Copies the generated v2 CSV outputs onto the `data` branch and pushes it. Same idea as publish_data.sh (v1), with
# its own file list. The v1 files on the branch are never changed or removed by this script.
#
# Published: forecasts, run log, scores and the two summaries. NOT published: raw vendor prices.
# Safe to run when nothing changed (it then does nothing). Pushes are retried after a rebase in case the v1 job
# pushed in the meantime (the two jobs write different files, so the rebase is clean).

set -euo pipefail

DATA_BRANCH="${DATA_BRANCH:-data}"
REMOTE="${REMOTE:-origin}"
FILES=(
  "data/predictions/forecasts_v2.csv"
  "data/predictions/pipeline_logs_v2.csv"
  "data/predictions/live_scores_v2.csv"
  "data/predictions/live_summary_v2.csv"
  "data/predictions/live_range_summary_v2.csv"
)

ROOT="$(pwd)"
WT="$(mktemp -d)"
trap 'git worktree remove --force "$WT" >/dev/null 2>&1 || true; rm -rf "$WT"' EXIT

git config user.name  >/dev/null 2>&1 || git config user.name  "github-actions[bot]"
git config user.email >/dev/null 2>&1 || git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

if git ls-remote --exit-code --heads "$REMOTE" "$DATA_BRANCH" >/dev/null 2>&1; then
  git fetch --no-tags "$REMOTE" "+$DATA_BRANCH:refs/remotes/$REMOTE/$DATA_BRANCH"
  git worktree add --force -B "$DATA_BRANCH" "$WT" "$REMOTE/$DATA_BRANCH" >/dev/null
else
  echo "publish_data_v2: creating new orphan branch '$DATA_BRANCH'."
  git worktree add --force --detach "$WT" HEAD >/dev/null
  (cd "$WT" && git checkout --orphan "$DATA_BRANCH" >/dev/null 2>&1 && git rm -rf . >/dev/null 2>&1 || true)
fi

# Safety net for the append-only files: nothing already published may disappear.
#  - forecasts_v2.csv is compared by KEY (ticker, forecast_date, horizon_days, model = columns 1,2,3,5).
#  - live_scores_v2.csv is compared by KEY (ticker, forecast_date, horizon_days, model = columns 1,2,3,4).
#  - pipeline_logs_v2.csv is only ever appended to, so every published line must still be there.
# If the content of an existing row changed, that is reported as a warning (a lost row is always an error).
guard_keys() {  # file, key columns
  local f="$1" cols="$2"
  if [ -f "$WT/$f" ] && [ -f "$ROOT/$f" ]; then
    local lost changed
    lost="$( { comm -23 <(cut -d, -f"$cols" "$WT/$f" | sort -u) <(cut -d, -f"$cols" "$ROOT/$f" | sort -u) || true; } | wc -l | tr -d ' ')"
    if [ "$lost" != "0" ]; then
      echo "publish_data_v2: REFUSING to publish. $f would drop $lost previously published key(s)." >&2
      exit 1
    fi
    changed="$( { grep -vxFf "$ROOT/$f" "$WT/$f" || true; } | wc -l | tr -d ' ')"
    if [ "$changed" != "0" ]; then
      echo "publish_data_v2: WARNING: $changed previously published line(s) of $f differ in content from the new file."
    fi
  fi
}

guard_keys "data/predictions/forecasts_v2.csv" "1,2,3,5"
guard_keys "data/predictions/live_scores_v2.csv" "1,2,3,4"

lf="data/predictions/pipeline_logs_v2.csv"
if [ -f "$WT/$lf" ] && [ -f "$ROOT/$lf" ]; then
  lost="$( { grep -vxFf "$ROOT/$lf" "$WT/$lf" || true; } | wc -l | tr -d ' ')"
  if [ "$lost" != "0" ]; then
    echo "publish_data_v2: REFUSING to publish. $lf would drop $lost previously published line(s)." >&2
    exit 1
  fi
fi

copied=0
for f in "${FILES[@]}"; do
  if [ -f "$ROOT/$f" ]; then
    mkdir -p "$WT/$(dirname "$f")"
    cp "$ROOT/$f" "$WT/$f"
    copied=$((copied + 1))
  else
    echo "publish_data_v2: $f not found, skipped."
  fi
done

if [ "$copied" -eq 0 ]; then
  echo "publish_data_v2: nothing to publish."
  exit 0
fi

cd "$WT"
# The raw price file must never live on the data branch.
git rm -q -f --ignore-unmatch data/raw/stock_prices_v2.csv
git add -A

if git diff --cached --quiet; then
  echo "publish_data_v2: no changes to publish."
  exit 0
fi

git commit -q -m "data v2: update $(date -u +%Y-%m-%dT%H:%MZ)"

for attempt in 1 2 3; do
  if git push "$REMOTE" "HEAD:refs/heads/$DATA_BRANCH"; then
    echo "publish_data_v2: pushed to '$DATA_BRANCH'."
    exit 0
  fi
  echo "publish_data_v2: push failed (attempt $attempt), rebasing and retrying."
  git fetch --no-tags "$REMOTE" "$DATA_BRANCH"
  git rebase "$REMOTE/$DATA_BRANCH" || { git rebase --abort || true; exit 1; }
  sleep $((attempt * 5))
done

echo "publish_data_v2: giving up after 3 attempts." >&2
exit 1
