#!/usr/bin/env bash
# Daily paper-trade automation script for WPB
# Runs: discover → paper-trade → trust-dashboard → evaluate-calibration
# Designed for cron/launchd: captures today's forecast, pairs with yesterday's observations.
#
# Usage:
#   chmod +x scripts/daily_paper_trade.sh
#   ./scripts/daily_paper_trade.sh
#
# Crontab (run daily at 14:00 UTC — after GraphCast 12Z cycle is available):
#   0 14 * * * /path/to/weather_polymarket_bot/scripts/daily_paper_trade.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

LOG_DIR="$PROJECT_DIR/artifacts/paper_trade_history"
mkdir -p "$LOG_DIR"

TODAY=$(date -u +%Y-%m-%d)
TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)
LOG_FILE="$LOG_DIR/${TODAY}_run.json"

echo "[$TIMESTAMP] Starting daily paper-trade pipeline..."

# Activate virtual environment if it exists
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

WPB="weather-polymarket-bot"

# Track step failures so final status reflects reality.
FAILED_STEPS=()

run_step() {
    local name="$1"
    shift
    if ! "$@"; then
        echo "WARN: step '$name' failed"
        FAILED_STEPS+=("$name")
    fi
}

# Step 1: Discover markets
echo "[$TIMESTAMP] Step 1/4: Discovering markets..."
run_step "discover-markets" $WPB discover-markets

# Step 2: Run paper trading (captures today's forecast + generates signals)
echo "[$TIMESTAMP] Step 2/4: Running paper trading..."
run_step "paper-trading" $WPB run-primary-paper-trading \
    --output-dir "artifacts/primary_paper_trading" \
    --primary-focus-regime "RJTT|24_48h" \
    --secondary-focus-regime "EDDM|12_24h" \
    --monitor-regimes "LTAC|12_24h" \
    --iterations 1

# Step 3: Update trust dashboard
echo "[$TIMESTAMP] Step 3/4: Updating trust dashboard..."
run_step "trust-dashboard" $WPB trust-dashboard

# Step 4: Evaluate calibration
echo "[$TIMESTAMP] Step 4/4: Evaluating calibration..."
run_step "evaluate-calibration" $WPB evaluate-calibration \
    --report-path "artifacts/current_walk_forward_report.json"

# Save run metadata for history tracking
FINISH_TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)

if [ ${#FAILED_STEPS[@]} -eq 0 ]; then
    STATUS="completed"
    FAILED_JSON="[]"
else
    STATUS="partial_failure"
    FAILED_JSON=$(printf '"%s",' "${FAILED_STEPS[@]}")
    FAILED_JSON="[${FAILED_JSON%,}]"
fi

cat > "$LOG_FILE" <<ENDJSON
{
  "date": "$TODAY",
  "started_at": "$TIMESTAMP",
  "finished_at": "$FINISH_TIMESTAMP",
  "status": "$STATUS",
  "failed_steps": $FAILED_JSON,
  "primary_regime": "RJTT|24_48h",
  "secondary_regime": "EDDM|12_24h",
  "monitor_regimes": ["LTAC|12_24h"]
}
ENDJSON

echo "[$FINISH_TIMESTAMP] Daily paper-trade pipeline complete. History saved to $LOG_FILE"

# Exit non-zero on partial failure so cron/launchd MAILTO and monitoring hooks trigger.
if [ "$STATUS" = "partial_failure" ]; then
    exit 2
fi
