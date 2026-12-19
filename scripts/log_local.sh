#!/usr/bin/env bash
# Run the data loggers from a dedicated clone and push the results.
# Used by the systemd user units in scripts/systemd/ (see README there).
#
#   log_local.sh log      WSDOT pass reports, NWS forecasts, WSDOT stations (every 15 min)
#   log_local.sh scrape   PassConditions status-change history (daily)
#
# WSDOT_ACCESS_CODE comes from the environment (the units' EnvironmentFile).
set -uo pipefail

MODE="${1:-log}"
REPO="${PASSCAST_LOGGER_REPO:-$HOME/pass-caster-logger}"
LOCK="${XDG_RUNTIME_DIR:-/tmp}/pass-caster-logger.lock"

exec 9>"$LOCK"
flock -w 600 9 || { echo "another run holds the lock; skipping"; exit 0; }
cd "$REPO" || exit 1

sync_repo() {
  git fetch -q origin main && git rebase -q origin/main || { git rebase --abort 2>/dev/null; return 1; }
}

sync_repo || echo "warning: could not sync with origin before logging"
uv sync -q --frozen --no-dev || exit 1

case "$MODE" in
  log)
    uv run -q --frozen python -m passcast.log_passes || exit 1   # the pass log must succeed
    uv run -q --frozen python -m passcast.nws || echo "warning: NWS logging failed"
    uv run -q --frozen python -m passcast.wsdot_weather || echo "warning: WSDOT weather logging failed"
    paths=(data/raw/pass_log.csv data/raw/nws data/raw/wsdot_weather)
    msg="Log pass reports $(date -u +%FT%TZ)"
    ;;
  scrape)
    uv run -q --frozen python -m passcast.passconditions || exit 1
    paths=(data/raw/passconditions_transitions.csv)
    msg="PassConditions transitions $(date -u +%F)"
    ;;
  *) echo "usage: $0 [log|scrape]"; exit 2 ;;
esac

for p in "${paths[@]}"; do [ -e "$p" ] && git add -f "$p"; done
if git diff --cached --quiet; then echo "no changes"; exit 0; fi
git -c user.name="pass-logger" -c user.email="actions@users.noreply.github.com" commit -q -m "$msg"

for i in 1 2 3 4; do
  git push -q origin HEAD:main && { echo "pushed: $msg"; exit 0; }
  sleep $((i * 10))
  sync_repo || true
done
echo "push failed; the commit stays local and goes out with the next run"
exit 0
