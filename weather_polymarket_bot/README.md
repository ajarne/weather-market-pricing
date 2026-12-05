# Weather Polymarket Bot

Production-oriented Python scaffold for discovering, parsing, pricing, and paper-trading Polymarket weather markets that resolve on the highest observed temperature at an exact settlement station.

## Current status

Plain-English status as of April 5, 2026:

- Market discovery, rules parsing, station mapping, deterministic fair-probability pricing, and trusted-regime monitoring all work.
- Manual verification now confirms that the sampled live weather markets were the correct markets and that the YES/NO token mapping was correct for the sampled bucket contracts.
- The earlier blanket "no executable liquidity" conclusion was too pessimistic. Part of that audit was polluted by stale inactive markets that were still in local scope; that scope bug has now been fixed.
- Fresh manual verification also confirms that current open weather markets can have real executable public CLOB books on both YES and NO tokens, and that executable edge is computed against CLOB prices rather than Gamma headline quotes.
- The current zero-trade result is not evidence that open markets never have directional edge. In the latest audited run, several open untrusted markets had executable positive net EV on YES or NO, but the trust gate blocked them.
- A conservative tiered simulation policy now exists. It keeps the fully trusted gate intact and adds a probationary layer for executable positive-EV signals outside the trusted set, but only when calibration quality, uncertainty, and minimum history checks pass.
- `RJTT|24_48h` has now graduated into the trusted simulated lane. In the latest focused run it produced `3` trusted simulated trades with high-confidence trust metadata.
- Additional RJTT daily runs continue to support that promotion. The current RJTT-vs-EDDM comparison still shows Tokyo as `trusted`, with `94` walk-forward rows, `24` unique walk-forward dates, RMSE about `0.78`, and `3` currently allowed trusted simulated trades.
- `LTAC|12_24h` has been demoted back to monitor-only. Coverage improved, but the regime remains quality-limited with `high_rmse`, so its positive-EV rows are still not treated as tradable even in simulation.
- `EDDM|12_24h` has now passed the focused deep pass and has been promoted into the trusted simulated lane. After expanding Munich history and refreshing the live artifact chain, it now shows `40` walk-forward rows, `21` unique walk-forward dates, trusted status, recurring executable positive-net-EV outcomes, and `3` allowed trusted simulated trades in the latest run.
- The new `run-rjtt-daily` workflow now captures RJTT timing history across `prior_day`, `early_morning`, and `later_morning` snapshots from stored live-signal history.
- In the current RJTT timing report, `prior_day` had no executable positive-EV opportunities, `early_morning` averaged about `3.9` feasible buckets and `2.0` executable positive-EV outcomes, and `later_morning` averaged about `3.0` feasible buckets with `2.4` executable positive-EV outcomes and `2.0` simulated trades.
- The new `run-primary-lanes-daily` workflow now runs the RJTT trusted lane, the EDDM trusted-lane evaluation, and a direct RJTT-vs-EDDM comparison in one command. The latest comparison now recommends: keep RJTT as the main trusted lane, promote EDDM into the trusted simulated lane, and only then consider broader expansion.
- RJTT opportunity persistence now looks practical rather than one-tick noise. The same Tokyo outcomes recur for `100+` to `280+` minutes across stored snapshots, especially `17°C buy_no` and `18°C buy_yes`.
- The new `run-primary-paper-trading` workflow now turns RJTT plus EDDM into a repeated small-scale paper-trading ledger. The current replay has `12` simulated entries total: `9` from `RJTT|24_48h` and `3` from `EDDM|12_24h`.
- RJTT is currently the stronger paper lane. It has more recurring opportunities, more simulated entries, and higher average entry net EV than EDDM.
- Resolved paper-trade performance is still incomplete because the local realized-observation history currently stops at March 31, 2026, while the new paper ledger already contains later target dates. So entries and monitoring are operational, but realized lane-level PnL is not yet a fair read.
- A first narrow market-making dry run now exists for the same two strongest lanes only: `RJTT|24_48h` and `EDDM|12_24h`.
- It stays disabled by default and must be explicitly enabled with `weather-polymarket-bot run-market-maker --enable`.
- The maker loop is simulation-only. It quotes around model fair value, never crosses the book, uses the hybrid edge hurdle as the base buffer, adds a lane-specific maker safety margin, and cancels quickly when fair value, buffers, observations, trust state, or the book move.
- Flexible quoting is now the default dry-run maker policy. The bot can quote `two_sided`, `bid_only`, `ask_only`, or `neither` depending on lane, quote room, inventory, uncertainty, and probability boundary conditions.
- The new pre-live maker validation pass now shows `RJTT|24_48h` passing the tiny-live maker checklist in dry run, while `EDDM|12_24h` still fails on quote stability and remains a secondary maker lane.

Recommended use right now:

- Treat this project as a research and paper-trading diagnostics system first.
- Use `RJTT|24_48h` as the main trusted simulated candidate.
- Keep `EDDM|12_24h` in the trusted simulated lane beside RJTT.
- Keep `LTAC|12_24h` monitor-only.
- Do not treat it as a live trading bot yet.
- Use `weather-polymarket-bot run-primary-paper-trading` as the main small-scale paper-trading workflow for RJTT plus EDDM.
- Use `weather-polymarket-bot run-primary-lanes-daily` as the main daily workflow when you want the current narrow two-city operating view.
- Use `weather-polymarket-bot run-rjtt-daily` when you want the RJTT-only focused audit.
- Use `weather-polymarket-bot run-market-maker --enable` when you want the fast dry-run maker loop for RJTT plus EDDM.
- Use `weather-polymarket-bot validate-market-maker --enable --iterations 1 --sleep-seconds 0 --history-signal-limit 1000` as the pre-live maker readiness check.
- Use `weather-polymarket-bot research-monitor` when you want the lighter liquidity/fair-value monitoring view.

## Fast market-making dry run

The first maker path is intentionally narrow and conservative:

- Allowed lanes only: `RJTT|24_48h` and `EDDM|12_24h`
- Monitor-only: `LTAC|12_24h`
- Mode: dry run only
- Live order submission: not armed yet

### Quoting logic

For each eligible outcome, the bot picks the most usable token side and then decides whether the safest expression of fair value is:

- `two_sided`
- `bid_only`
- `ask_only`
- `neither`

Pure two-sided quoting is not forced. In weather markets that is often the wrong thing to do:

- RJTT defaults to two-sided when the context is clean, but it falls back to one-sided when one side has no safe room, the probability is near an extreme, or trust / uncertainty deteriorates.
- EDDM defaults to one-sided quoting. It only quotes both sides when the context is unusually clean.
- One-sided quoting is treated as a protection against adverse selection, not as a failure mode.

The raw fair-centered quotes are still:

- maker bid = `fair_probability - final_quote_buffer`
- maker ask = `fair_probability + final_quote_buffer`

The final quote buffer is:

- `base_hybrid_buffer = max(absolute_hurdle, fair_probability * relative_hurdle)`
- `final_quote_buffer = base_hybrid_buffer + maker_safety_margin`

Lane-specific maker safety margins:

- `RJTT|24_48h`: `0.005`
- `EDDM|12_24h`: `0.012`

That means Munich is quoted wider than Tokyo because the shorter-horizon lane is more exposed to adverse selection.

The loop never crosses the current book:

- maker bid is clipped to stay below the current best ask
- maker ask is clipped to stay above the current best bid
- if only one side still has safe room, the bot can quote that side only
- if neither side has safe room, the context is skipped

### Maker EV vs taker EV

The market-making path now uses maker-specific economics rather than taker-style entry EV:

- maker fee assumption = `0`
- taker fee assumption is not used in maker quote EV
- maker rebates are optional upside only

For each quote pair, the bot reports both:

- maker EV excluding rebates
- maker EV including an estimated rebate contribution

Rebates are reporting-only by default. A quote must make sense before rebates; rebates are not the core reason to quote.

The rebate assumption is configurable through:

- `market_making.estimated_maker_rebate_bps`

### Sizing and safeguards

Quote size:

- grows with quote buffer
- shrinks with uncertainty
- shrinks with worse confidence
- shrinks with same-outcome inventory, lane inventory, and total inventory

Hard guards:

- max inventory per outcome
- max inventory per lane
- max total exposure
- max live quotes
- kill switch

### Fast update path

The hot loop is kept separate from slower research workflows:

- only RJTT and EDDM are priced
- the probability artifact, CLOB client, and forecast runner are reused across iterations
- market discovery and rule parsing run once per command, not once per iteration
- forecasts are only force-refreshed on a configurable cadence
- intraday observations and books are refreshed every iteration

Quotes are cancelled or updated when:

- fair value moves materially
- quote buffer changes materially
- observations change
- trust state changes
- the visible book changes
- the kill switch is enabled

### Quote-context diagnostics

The dry run now writes a dedicated `quote_contexts.csv` artifact. It shows, for every RJTT and EDDM maker context:

- fair probability
- best bid / ask
- market spread
- base hybrid buffer
- maker safety margin
- final quote buffer
- target bid / ask around fair
- clipped live bid / ask
- maker EV excluding rebates
- maker EV including estimated rebates
- whether both sides are feasible, only one side is feasible, or neither side is feasible
- whether the flexible selector chose `two_sided`, `bid_only`, `ask_only`, or `neither`
- why one side was dropped, including:
  - `extreme_probability_boundary`
  - `same_day_adverse_selection_risk`
  - `no_safe_room_on_bid_side`
  - `no_safe_room_on_ask_side`
  - `inventory_skew`
  - `trust_or_uncertainty_not_good_enough`
- the exact blocker if the pair is not eligible

This makes it possible to distinguish:

- trust blockers
- missing or stale book blockers
- one-sided-only contexts near the 0.001 / 0.999 boundaries
- true quote-room problems
- size floor problems
- whether flexible quoting is unlocking materially more usable contexts than strict two-sided quoting

The command also writes a side-by-side strict-vs-flexible comparison:

- flexible report: `artifacts/market_maker/market_maker_report.json`
- strict two-sided reference: `artifacts/market_maker/strict_two_sided/market_maker_report.json`
- comparison summary: `artifacts/market_maker/quote_mode_comparison.json`

### Pre-live maker validation

Use the dedicated validation pass before considering any live maker pilot:

```powershell
weather-polymarket-bot validate-market-maker --enable --iterations 1 --sleep-seconds 0 --history-signal-limit 1000
```

This keeps the scope narrow to:

- `RJTT|24_48h`
- `EDDM|12_24h`

The validation artifacts answer four questions:

- do quoteable contexts recur across snapshots
- do quotes stay live long enough to be meaningful
- is the lane mostly one-sided or two-sided in practice
- is quote churn controlled enough for a tiny live pilot later

The checklist for “ready for tiny live maker pilot” is intentionally conservative:

- lane is still trusted
- quote opportunities recur often enough
- quote lifetimes are long enough and requote churn is not excessive
- inventory / live-quote hard caps stay intact
- flexible one-sided or two-sided quoting still produces usable contexts

Current status:

- `RJTT|24_48h` passes the pre-live maker checklist in dry run
- `EDDM|12_24h` still fails on quote stability, so it remains secondary for maker deployment

### Dry-run command

```powershell
weather-polymarket-bot run-market-maker --enable --iterations 10 --sleep-seconds 5 --history-signal-limit 500
```

## Why settlement-station parsing matters

Polymarket weather markets do not settle on a generic city forecast. They resolve on the exact observation source named in the rules, often a specific airport station and a specific Wunderground history page. That means the bot must price:

1. The exact station, not a city average.
2. The exact local calendar day at that station.
3. The exact settlement buckets shown in the market.

If you skip this and use a generic citywide forecast, you will systematically price the wrong random variable.

## Why GraphCast alone is not enough

GraphCast and GenCast are powerful forecast backbones, but they are not a direct fair-probability engine for Polymarket buckets:

1. GraphCast-style forecasts are gridded global forecasts, not station-native settlement observations.
2. The model output is typically deterministic or only indirectly probabilistic.
3. The market resolves on a discrete bucketed station-day maximum, not on the raw model field.

This project therefore separates the workflow into:

1. Market discovery and rule parsing.
2. Station resolution.
3. GraphCast-style forecast ingestion.
4. Station-day feature engineering.
5. Calibration and residual uncertainty modeling.
6. Bucket probability conversion.
7. Order-book-aware pricing.
8. Conservative fractional Kelly sizing.
9. Paper trading and backtesting.

## How fair probabilities are constructed

Fair probabilities are built in two stages.

### Stage A: continuous station-day temperature distribution

The bot extracts features from a GraphCast-style forecast around the settlement station and local day:

- Interpolated temperature path near the station.
- Daily max, min, mean, spread, and local peak hour proxy.
- Lead time and run-to-run changes.
- Recent station observations if available.
- Seasonal timing features.

Those features feed a calibrated regression model plus a residual uncertainty model. The output is a continuous distribution for the station’s realized daily maximum temperature.

The repository now contains two deterministic calibration variants:

1. `baseline_gbr`
   The original gradient-boosting regressor plus hierarchical residual uncertainty.
2. `bias_corrected_gbr`
   An experimental variant that adds bias-aware path features and a small residual-correction layer on top of the baseline mean model.
3. `warm_uplift_gbr`
   A warm-day-focused experimental variant that predicts the uplift from gridded forecast max to realized station max, with explicit station/climate metadata and warm-regime features.

The current default remains `baseline_gbr`. The warm uplift variant materially improved the weak warm US `24_48h` regimes in walk-forward point error, but it still degraded Munich (`EDDM`) enough to fail the guardrails, so it remains experimental.

### Stage B: bucket probabilities

The continuous distribution is then integrated over the exact market buckets. Open-ended intervals and exact integer buckets are handled explicitly. Exact labels such as `29°C` can be interpreted through whole-degree rounding semantics when the rules state them.

### Current live pricing modes

The pricing layer now supports two explicit modes:

1. `calibrated_deterministic`
   Uses the saved calibration artifact to predict:
   - expected station daily max temperature
   - conditional residual uncertainty by station, month, and lead-time bucket
   - bucket probabilities from the resulting continuous distribution
   - trust metadata for the active station/regime

2. `fallback_distribution`
   Used only when no fitted artifact is available. In this mode:
   - mean = `forecast_max_temp_c`
   - std = fixed generic fallback
   - bucket probabilities are still normalized correctly, but they are not learned from history

When an experimental artifact is fit with `bias_corrected_gbr`, the pricing mode becomes `calibrated_deterministic_bias_corrected`.
When an experimental artifact is fit with `warm_uplift_gbr`, the pricing mode becomes `calibrated_deterministic_warm_uplift`.

`price-live` automatically loads the calibration artifact when it exists and logs which mode it is using.
When calibrated mode is active, the signal metadata also carries:

- `probability_mode`
- `coverage_count`
- `calibration_quality_flag`
- `model_confidence_flag`
- `below_minimum_history_threshold`
- `uncertainty_fallback_level`
- `station_trust_status`
- `station_trust_failure_reason`
- `regime_trust_status`
- `regime_trust_failure_reason`
- `station_row_count`
- `station_unique_dates`
- `regime_row_count`
- `regime_unique_dates`
- `trust_failure_reason`

## Why fractional Kelly is used

Model probabilities are estimated, not known. Full Kelly is too aggressive when probabilities are noisy, residuals are misspecified, or liquidity is thin. This project therefore defaults to conservative fractional Kelly with additional caps:

- Default `0.10` Kelly fraction.
- Configurable max of `0.25`.
- Per-position cap.
- Per city/day cap.
- Total exposure cap.
- Minimum edge and minimum depth requirements.

The pricing layer can also shrink model probabilities toward market consensus before sizing.

## Project structure

The codebase is organized around separable concerns:

- `integrations/polymarket`: Gamma discovery, CLOB market data, WebSockets, and rules parsing.
- `integrations/graphcast`: GraphCast/GenCast adapters, station mapping, and feature extraction.
- `integrations/weather_obs`: settlement-compatible observation ingestion.
- `models/calibration`: residual uncertainty and bucket probability models.
- `models/sizing`: Kelly sizing.
- `models/risk`: trading filters and limits.
- `services`: orchestration for discovery, forecasting, pricing, execution, and backtesting.
- `pipelines`: CLI/API entry points.
- `api`: FastAPI control plane.
- `backtesting`: replay simulator and metrics.

## Forecast adapter philosophy

The project is runnable even without heavyweight local GraphCast inference:

- `graphcast_gfs`: real deterministic GraphCast-style forecasts via Open-Meteo's GFS GraphCast feed.
- `mock_graphcast`: synthetic 6-hourly GraphCast-style path for development and tests.
- `local_file`: read precomputed forecast files from CSV/JSON.
- `graphcast_repo`: detect the local DeepMind repo and use precomputed local files when available, with optional mock fallback.
- `graphcast_http_source`: optional custom HTTP override for your own operational forecast service.

This keeps the rest of the system working while you decide how to operationalize the actual forecast backbone.

## Historical data flow

Calibration depends on persisted history, not on whatever the latest live run happened to compute.

The bot now stores three separate layers:

1. Raw forecast runs in `forecast_runs`.
2. Engineered station-day feature snapshots in `feature_snapshots`.
3. Joined calibration rows in `training_examples`.

The intended workflow is:

1. Persist one or more forecast init times for a station/day.
2. Persist the finalized realized daily maximum for that same station-local day.
3. Join those into reusable calibration rows.

This separation matters because one station/day can have multiple usable forecast init times, while the realized target should be stored only once.

## Realized observation sources

Finalized realized station-day maxima are now persisted with source metadata so you can audit where each target came from:

- `source_name`
- `source_url`
- `retrieval_time`
- `parsing_status`
- `confidence`

The preferred path is source-native scraping compatible with settlement pages:

- Wunderground history pages backed by the Weather.com history API
- `weather.gov` WRH time-series pages

If scraping is incomplete or brittle for a station family, bulk CSV import is a first-class fallback rather than an afterthought.

## Why station-day alignment matters

Markets resolve on the settlement station's local calendar day, not on UTC and not on the operator's timezone. The historical pipeline therefore keeps `target_date` and realized observations aligned to the station timezone.

Examples:

- A Tokyo observation at `2026-03-29 15:30 UTC` belongs to local `2026-03-30`.
- A Chicago market for March 29 remains in scope after Tokyo has already rolled to March 30.
- Historical realized observations imported from timestamped CSVs are grouped by station-local day before computing the daily maximum.

If you skip this step, the model will train on the wrong target.

## How the historical dataset feeds calibration

The training table stores, per station/day/init time:

- station identifier
- city
- local target date
- forecast init time
- lead time and lead-time bucket
- forecast source and version
- engineered forecast features
- realized station daily max temperature in Celsius
- bucket metadata when market rules are available

This table is the direct input to the later calibration step:

1. Fit mean station-day max prediction.
2. Fit residual uncertainty.
3. Convert the resulting continuous distribution into exact Polymarket bucket probabilities.

The saved calibration output now includes:

- `artifacts/bucket_probability_model.pkl`
- `artifacts/calibration_diagnostics.json`
- `artifacts/calibration_walk_forward_report.json`
- `artifacts/calibration_walk_forward_predictions.csv`
- `artifacts/calibration_walk_forward_summaries/*.csv`

The model artifact contains the fitted mean model, the residual uncertainty model, and the feature metadata needed to reproduce live pricing.

## In-sample vs out-of-sample

The calibration diagnostics now separate:

1. In-sample fit quality.
   This is useful for debugging whether the feature pipeline is wired correctly.
2. Walk-forward out-of-sample quality.
   This is the main trust check for live probabilities.

Walk-forward evaluation uses time-based splits on `target_date`, never random splits. Each fold trains only on earlier dates and tests only on later dates, which avoids leaking future station-day information into the past.

## When fair probabilities should be trusted

The saved calibration artifact now includes both walk-forward summaries and thin-data guardrails.

There are now two trust layers:

1. Station-level trust.
   This answers whether the model has enough history to say anything sensible about the station overall.
2. Station+lead-time regime trust.
   This is the stricter live-pricing guardrail. A station can look acceptable overall while a specific lead-time bucket is still thin or unstable.

The residual uncertainty model backs off hierarchically when history is sparse:

1. `station + month + lead_time_bucket`
2. `station + lead_time_bucket`
3. `station`
4. `lead_time_bucket`
5. `month`
6. global fallback

Default minimum-history thresholds are:

- `min_station_history: 12`
- `min_station_lead_history: 8`
- `min_station_month_lead_history: 4`
- `trusted_station_min_unique_dates: 8`
- `trusted_regime_min_unique_dates: 6`

If a live market is below those thresholds, the bot does not pretend the station/regime is well calibrated. Instead it surfaces explicit trust flags in the signal metadata and uses a coarser uncertainty estimate.

Interpretation:

- `calibration_quality_flag=trusted`
  The station/regime has enough history and does not look weak in walk-forward diagnostics.
- `calibration_quality_flag=coarse_uncertainty_fallback`
  The model is still usable, but uncertainty had to back off to a broader regime.
- `calibration_quality_flag=thin_station_lead_history` or `unseen_station`
  Treat the probability as low-trust until more history is collected.
- `model_confidence_flag=low`
  Do not interpret the raw fair probability as production-grade, even if pricing still runs.

Common regime trust failure reasons are:

- `low_coverage`
  Not enough joined rows for that station+lead bucket.
- `insufficient_dates`
  Enough rows may exist, but they are concentrated in too few target dates for conservative walk-forward trust.
- `high_below_threshold_rate`
  The regime repeatedly falls back below minimum-history thresholds during walk-forward evaluation.
- `high_rmse`
  Out-of-sample point prediction error is still too large.
- `high_residual_variance`
  The regime remains too noisy even if the mean error is not terrible.
- `poor_bucket_metrics`
  Bucket-level Brier/log-loss behavior is still weak.

Weak-regime interpretation now uses one more layer on top of the raw failure reason:

- `trusted`
  The station+lead regime passes both coverage and walk-forward quality checks.
- `near_trusted`
  Not stored as a separate flag, but effectively means the regime is weak for a coverage reason and has small remaining row/date gaps.
- `low_coverage_limited`
  More data is the main missing ingredient. The regime is not yet trusted, but current diagnostics do not point to an obvious modeling failure.
- `quality_limited`
  The regime already has enough data to judge quality, and the current feature/model setup is still underperforming.
- `mixed`
  The regime still needs more data, but the rows that already exist also show quality problems. Collecting more data alone may not be enough.

## Weak-regime model work

The hardest remaining deterministic regimes are currently the warm US `24_48h` buckets:

- `KORD|24_48h`
- `KATL|24_48h`
- `KAUS|24_48h`
- `KDAL|24_48h`

The bias-aware experimental variant in this repo adds:

- station and station+lead historical bias features
- forecast-path shape features
- recent-observation gap features
- lead-time interaction features
- a small residual-correction layer on top of the baseline mean model

As of the latest comparison, that variant remains experimental rather than default. It improved bucket sharpness overall, but it only moved the weak US regimes by a few hundredths of a degree and it caused Munich (`EDDM`) to lose trusted regime status. That is not a safe trade.

## Setup

### 1. Create the environment

```bash
cd weather_polymarket_bot
uv pip install -e ".[dev]"
copy .env.example .env
```

### 2. Configure settings

Edit:

- `.env`
- `configs/settings.example.yaml`

Important defaults:

- Trading is paper-only by default.
- `WPB_DRY_RUN=true` is enabled by default.
- Live CLOB order submission is intentionally isolated and not enabled by default.
- `WPB_FORECAST_SOURCE=graphcast_gfs` uses a real deterministic Open-Meteo GraphCast feed by default.
- `WPB_OPEN_METEO_SINGLE_RUNS_BASE_URL=https://single-runs-api.open-meteo.com/v1/forecast` is used for archived run backfills.
- Discovery is scoped to `today` by default via `configs/settings.example.yaml`.
- Set `discovery.target_date: all` if you explicitly want future dates such as tomorrow.

### 3. Start the local API

```bash
weather-polymarket-bot serve --host 127.0.0.1 --port 8000
```

## End-to-end CLI flow

### Discover and parse markets

```bash
weather-polymarket-bot discover-markets
weather-polymarket-bot parse-rules
```

By default, these commands focus on the current calendar date configured by `WPB_DEFAULT_TIMEZONE` and `discovery.target_date`.

### Fetch forecasts and engineer features

```bash
weather-polymarket-bot fetch-forecasts
```

### Persist historical forecasts and realized observations

Backfill archived forecast init times for stored parsed markets:

```bash
weather-polymarket-bot backfill-forecast-history --lookback-days 2 --init-hours 0,6,12,18
```

For larger historical sweeps, use explicit dates. The backfill is resumable because it skips feature snapshots that already exist for the active forecast source, and it writes checkpoint/report artifacts while it runs:

```bash
weather-polymarket-bot backfill-forecast-history --start-date 2026-03-15 --end-date 2026-03-29 --lookback-days 2 --init-hours 0,6,12,18
```

Useful options:

- `--station-codes RJTT,CYYZ,EDDM` to target a subset of stations
- `--force` to refetch even when an active-source snapshot already exists
- `--checkpoint-path artifacts/my_backfill_checkpoint.json`
- `--report-path artifacts/my_backfill_report.json`

For targeted regime expansion, use the focused workflow so the station list stays explicit and the training table is rebuilt immediately after the sweep:

```bash
weather-polymarket-bot targeted-backfill --station-codes EPWA,KORD,KATL,KAUS,KDAL --start-date 2026-03-01 --end-date 2026-03-13 --lookback-days 2 --init-hours 0,6,12,18 --training-output-path artifacts/targeted_training.csv
```

For large historical sweeps, keep the batches small enough that each sub-batch can commit independently:

```bash
weather-polymarket-bot targeted-backfill --station-codes EPWA,KORD,KATL,KAUS,KDAL --start-date 2026-03-01 --end-date 2026-03-13 --batch-days 1 --station-batch-size 1 --checkpoint-dir artifacts/targeted_checkpoints --report-dir artifacts/targeted_reports --aggregate-report-path artifacts/targeted_backfill_aggregate.json
```

Large Open-Meteo archived sweeps can hit `429 Too Many Requests`. The backfill now:

- paces requests by default
- retries with bounded backoff
- slows down automatically after `429` responses
- logs rate-limit events clearly
- continues on partial failures instead of aborting the whole job

The targeted backfill command is batch-safe and deduplicating:

- existing active-source snapshots are skipped automatically
- date windows and station groups can be split independently
- an interrupted run can be resumed by rerunning the same command
- each sub-batch gets its own checkpoint/report artifact, plus an aggregate summary report

Ingest finalized realized observations from settlement-compatible sources for completed market days:

```bash
weather-polymarket-bot ingest-realized-obs
```

Import realized observations manually from CSV when scraping or API coverage is incomplete:

```bash
weather-polymarket-bot ingest-realized-obs --csv-path data/realized_obs.csv --station-code KJFK
```

If the CSV contains raw timestamps instead of daily maxima, provide the timestamp column and station timezone:

```bash
weather-polymarket-bot ingest-realized-obs --csv-path data/raw_obs.csv --timestamp-column observed_at --value-column temperature_c --timezone-name America/New_York
```

Bulk CSV/manual imports can also carry source metadata:

```bash
weather-polymarket-bot import-realized-obs --csv-path data/realized_obs.csv --station-code-column station_code --date-column observed_date --value-column max_temperature --unit-column unit --source-name-column source_name --source-url-column source_url --confidence-column confidence --parsing-status-column parsing_status
```

Expected CSV schema:

- required: `station_code`, `observed_date` or a timestamp column, `max_temperature`
- optional: `unit`, `source_name`, `source_url`, `confidence`, `parsing_status`

### Build the calibration dataset

```bash
weather-polymarket-bot build-training-data --output-path artifacts/training_data.csv
```

The command prints:

- coverage by station
- missing realized rows by station
- row counts by lead-time bucket
- sample joined rows

By default the CSV output includes only rows with finalized realized observations. Use `--include-missing-realized` if you want the wider debug table.

### Audit coverage before fitting calibration

Run a coverage audit before every serious calibration fit:

```bash
weather-polymarket-bot coverage-audit --report-path artifacts/coverage_audit_report.json --summary-dir artifacts/coverage_audit_summaries
```

To compare before vs after a large backfill:

```bash
weather-polymarket-bot coverage-audit --report-path artifacts/coverage_after.json --summary-dir artifacts/coverage_after_summaries --baseline-report-path artifacts/coverage_before.json
```

The report highlights:

- active-source joined training rows
- unique target dates
- stations meeting minimum history thresholds
- station+lead regimes meeting minimum history thresholds
- remaining weak stations/regimes
- rows excluded because they belong to other forecast sources

### Fit calibration

```bash
weather-polymarket-bot fit-calibration --artifact-path artifacts/bucket_probability_model.pkl --diagnostics-path artifacts/calibration_diagnostics.json
```

To fit the experimental bias-corrected variant without replacing the default live artifact:

```bash
weather-polymarket-bot fit-calibration --model-variant bias_corrected_gbr --artifact-path artifacts/bucket_probability_model_bias_corrected.pkl --diagnostics-path artifacts/calibration_diagnostics_bias_corrected.json
```

To fit the warm uplift experimental variant without replacing the default live artifact:

```bash
weather-polymarket-bot fit-calibration --model-variant warm_uplift_gbr --artifact-path artifacts/bucket_probability_model_warm_uplift.pkl --diagnostics-path artifacts/calibration_diagnostics_warm_uplift.json
```

Re-run diagnostics against the current stored dataset and the saved artifact:

```bash
weather-polymarket-bot evaluate-calibration --mode walk_forward
weather-polymarket-bot calibration-report
```

To compare trust before vs after a targeted expansion:

```bash
weather-polymarket-bot evaluate-calibration --mode walk_forward --report-path artifacts/walk_forward_after.json --baseline-report-path artifacts/walk_forward_before.json
```

To audit regime-level coverage and trust directly:

```bash
weather-polymarket-bot regime-coverage-audit --evaluation-report-path artifacts/walk_forward_after.json --report-path artifacts/regime_coverage_after.json --summary-dir artifacts/regime_coverage_after_summaries --station-codes EPWA,KORD,KATL,KAUS,KDAL,CYYZ,EDDM,LTAC,SAEZ,KLGA,RJTT
```

To compare regime trust before vs after:

```bash
weather-polymarket-bot regime-coverage-audit --evaluation-report-path artifacts/walk_forward_after.json --report-path artifacts/regime_coverage_after.json --summary-dir artifacts/regime_coverage_after_summaries --baseline-report-path artifacts/regime_coverage_before.json --station-codes EPWA,KORD,KATL,KAUS,KDAL,CYYZ,EDDM,LTAC,SAEZ,KLGA,RJTT
```

To diagnose whether weak regimes mainly need more data or better features/models:

```bash
weather-polymarket-bot weak-regime-diagnosis --evaluation-report-path artifacts/walk_forward_after.json --predictions-path artifacts/current_walk_forward_predictions.csv --report-path artifacts/weak_regime_diagnosis_after.json --summary-dir artifacts/weak_regime_diagnosis_after_summaries --station-codes EPWA,KORD,KATL,KAUS,KDAL,CYYZ,EDDM,LTAC,SAEZ,KLGA,RJTT
```

The weak-regime diagnosis report highlights:

- regimes most likely to become trusted with more data only
- regimes already showing quality problems despite having enough coverage
- mixed regimes that need both more data and better features/models
- simple feature-diagnostic signals around lead time, month/season, station bias, intraday max timing, and forecast-source behavior

To compare deterministic model variants directly:

```bash
weather-polymarket-bot compare-calibration-models --report-path artifacts/calibration_model_comparison.json --summary-dir artifacts/calibration_model_comparison
```

The comparison report includes:

- baseline vs bias-corrected vs warm-uplift walk-forward metrics
- before/after metrics for `KORD|24_48h`, `KATL|24_48h`, `KAUS|24_48h`, and `KDAL|24_48h`
- guardrail metrics for `CYYZ` and `EDDM`
- signed-error diagnostics by forecast-max temperature band
- warm-day uplift diagnostics for the weak regimes
- a recommendation on whether the improved variant should replace the default or remain experimental

### Warm-day underprediction and uplift modeling

The main weak-regime failure mode is warm-day underprediction at certain US airport stations. In those regimes, the station's realized daily max can sit materially above the gridded forecast max. The `warm_uplift_gbr` variant attacks that directly by:

- predicting uplift over the gridded forecast max instead of only predicting the final station max
- using station/climate/geography features such as latitude, longitude, elevation, country, region group, and climate band
- using warm-regime features such as forecast-max anomaly, station-month uplift climatology, warm-day score, warm path-shape interactions, and recent-observation gaps

Current result:

- the uplift model materially improves `KORD|24_48h`, `KATL|24_48h`, `KAUS|24_48h`, and `KDAL|24_48h`
- it does not create new trusted regimes yet
- it degrades `EDDM` enough to fail the guardrail, so it stays experimental and the default remains `baseline_gbr`

### Guarded hybrid selector

The guarded hybrid selector keeps `baseline_gbr` as the safe default and only allows
`warm_uplift_gbr` inside explicitly approved `station|lead_time_bucket` regimes where
walk-forward validation shows a clear gain and the rollout guardrails stay intact.

The current gating is conservative:

- guard stations such as `CYYZ` and `EDDM` always stay on `baseline_gbr`
- already-trusted baseline regimes stay on `baseline_gbr`
- `warm_uplift_gbr` is only allowed for whitelisted weak warm regimes after measured
  walk-forward improvement clears minimum RMSE, MAE, and bias thresholds
- if anything is uncertain, live pricing falls back to `baseline_gbr`

Fit and evaluate the selector with:

```bash
weather-polymarket-bot fit-hybrid-selector --artifact-path artifacts/guarded_hybrid_selector.pkl --report-path artifacts/guarded_hybrid_selector_report.json --summary-dir artifacts/guarded_hybrid_selector
weather-polymarket-bot evaluate-hybrid-selector --report-path artifacts/guarded_hybrid_selector_report.json --summary-dir artifacts/guarded_hybrid_selector
```

The hybrid report makes selection explicit:

- which regimes are hybrid-eligible
- which regimes keep baseline protection
- whether promotion to the live default is recommended
- why each regime is or is not allowed to switch models

### Conservative simulation policy

Paper trading and historical backtests now apply a separate simulation gate on top of
pricing. This gate is stricter than "buy signal exists".

Default simulation behavior:

- only station+lead regimes already marked `trusted` are eligible for simulated trading
- fallback-distribution signals are blocked
- weak or unknown trust regimes are blocked
- a separate `probationary` tier can be enabled in simulation with much smaller size than trusted trades
- a separate `covered_low_confidence_probationary` lane can be enabled only for explicit allowlisted regimes with nonzero active-source history
- the four warm hybrid regimes stay visible but are conservative by default:
  - `KORD|24_48h`
  - `KATL|24_48h`
  - `KAUS|24_48h`
  - `KDAL|24_48h`
- those four default to `monitor_only`
- you can switch them to `small_size` simulated mode with a reduced position multiplier

Simulation outputs include, for every priced outcome:

- fair probability
- market price used
- edge
- selected model variant
- station and regime trust status
- explicit `trade_allowed_reason` or `blocked_reason`
- simulated position size

This means a regime can be:

- `trusted_trade`: trusted and allowed to simulate
- `covered_low_confidence_small_size_trade`: an explicit covered-but-still-low-confidence regime that passes the tiny-size simulation lane
- `trusted_blocked`: trusted, but rejected by execution filters such as thin depth or low edge
- `probationary_monitor_only`: positive-EV and executable, but still below the probationary gate or configured as monitor-only
- `probationary_small_size_trade`: a non-trusted signal that passed the probationary gate and was simulated at very small size
- `hybrid_monitor_only`: hybrid warm regime, visible but not tradable under default policy
- `unseen_monitor_only`: unseen-station / zero-history regime that is kept visible but not tradable in simulation
- `untrusted_blocked`: outside the trusted set or missing trust support

To run a conservative paper-trade pass:

```bash
weather-polymarket-bot paper-trade --iterations 1 --sleep-seconds 0 --report-path artifacts/paper_trade_report.json --decisions-path artifacts/paper_trade_decisions.csv
```

To allow small-size simulated trading in the hybrid warm regimes:

```bash
weather-polymarket-bot paper-trade --hybrid-regime-mode small_size --hybrid-small-size-scale 0.10
```

To run the historical replay with the same policy:

```bash
weather-polymarket-bot backtest --report-path artifacts/backtest_report.json --decisions-path artifacts/backtest_decisions.csv
```

To compare trusted-only versus tiered probationary simulation on the current live set and the stored backtest set:

```bash
weather-polymarket-bot evaluate-tiered-policy --report-path artifacts/tiered_policy_report.json --comparison-csv-path artifacts/tiered_policy_comparison.csv --positive-ev-csv-path artifacts/tiered_policy_positive_ev_blocked.csv --timing-csv-path artifacts/tiered_policy_timing.csv --timing-history-path artifacts/tiered_policy_timing_history.csv --tiered-decisions-csv-path artifacts/tiered_policy_decisions.csv
```

That report tells you:

- how many positive-net-EV executable opportunities were blocked only by trust gating
- whether the probationary tier would have simulated any trades
- which stations/regimes look most promising under the probationary layer
- how feasible-bucket counts and candidate counts vary by local evaluation time

To run the narrow covered-low-confidence pass for the two current covered-but-low-confidence regimes:

```bash
weather-polymarket-bot evaluate-covered-low-confidence-lane --report-path artifacts/covered_low_confidence_report.json --comparison-csv-path artifacts/covered_low_confidence_comparison.csv --focused-candidates-csv-path artifacts/covered_low_confidence_candidates.csv --timing-csv-path artifacts/covered_low_confidence_timing.csv --timing-history-path artifacts/covered_low_confidence_timing_history.csv
```

That focused report tells you:

- whether `LTAC|12_24h` and `RJTT|24_48h` qualify for the narrow lane
- how many live positive-EV executable outcomes each regime has
- whether those outcomes are blocked by confidence, timing, spread, or lack of real edge
- whether the narrow lane adds any simulated live trades beyond trusted-only

To run the current RJTT-focused trusted-lane review after promotion, with LTAC kept monitor-only:

```bash
weather-polymarket-bot evaluate-regime-focus --focus-regime RJTT|24_48h --monitor-regimes LTAC|12_24h
```

That report tells you:

- whether `RJTT|24_48h` is still producing trusted simulated trades
- how many feasible buckets remain at the current local evaluation time
- whether the positive-EV RJTT outcomes persist across stored snapshots
- whether `LTAC|12_24h` remains blocked for quality reasons and stays monitor-only

To run the new RJTT-first daily operating workflow:

```bash
weather-polymarket-bot run-rjtt-daily
```

That command now writes a single RJTT-focused artifact bundle under `artifacts/rjtt_daily/`:

- `daily_summary.json`
- `focus_report.json`
- `rjtt_timing_report.json`
- `rjtt_stability_report.json`
- `rjtt_daily_snapshots.csv`
- `rjtt_stability_history.csv`
- `next_candidate_ranking.json`
- `promotion_checklist.json`

Use it when you want one command that:

- refreshes today’s markets
- reruns paper simulation
- updates the RJTT timing and stability reports
- keeps LTAC visible as monitor-only
- ranks the next covered city/regime candidates
- writes the city-by-city promotion checklist used for later expansion

To run the current narrow two-city operating workflow:

```bash
weather-polymarket-bot run-primary-lanes-daily
```

That command writes:

- the RJTT trusted-lane bundle under `artifacts/rjtt_daily/`
- the EDDM trusted-lane bundle under `artifacts/eddm_daily/`
- the comparison report under `artifacts/primary_lanes_daily/comparison_report.json`
- the forced binary decision report under `artifacts/primary_lanes_daily/eddm_promote_or_drop.md`

Use it when you want one command that:

- keeps RJTT as the primary trusted simulated lane
- reruns the same focused timing and stability workflow for `EDDM|12_24h`
- compares RJTT and EDDM on coverage, quality, executable opportunities, and recurring simulated signals
- tells you directly whether EDDM should be promoted or dropped, with the current workflow now promoting it

The current `run-rjtt-daily` output shows:

- `RJTT|24_48h` remains in the trusted simulated lane
- `LTAC|12_24h` remains monitor-only
- current live simulation has `3` allowed trusted RJTT trades
- the current top next-city ranking is:
  - `LTAC|12_24h`
  - `EDDM|12_24h`
  - `EPWA|12_24h`

Interpret the ranking carefully:

- `LTAC|12_24h` ranks first on coverage and executable opportunity, but it is still quality-limited and should stay monitor-only.
- `EDDM|12_24h` has now cleared the focused promotion checklist and joined RJTT as a trusted simulated lane.
- `EPWA|12_24h` is interesting, but still low-coverage limited.

The current `run-primary-lanes-daily` comparison shows:

- `RJTT|24_48h` remains the main trusted simulated lane
- `EDDM|12_24h` is now a second trusted simulated lane
- EDDM now passes all five promotion checklist items
- the comparison recommendation is to begin a small-scale paper-trading workflow centered on RJTT plus EDDM before adding a third city

The city-by-city promotion checklist is now:

1. Coverage: nonzero active-source history with enough regime rows and unique target dates.
2. Out-of-sample quality: trusted regime status or walk-forward quality inside the guardrails.
3. Executable opportunity: at least one real executable positive-net-EV outcome on the actual order book.
4. Timing profile: enough feasible buckets remain across prior-day, early-morning, later-morning, and midday snapshots.
5. Repeated simulation evidence: the same outcome-direction recurs across multiple snapshots, rather than appearing as a one-off.

The simulation policy is configured in `configs/settings.example.yaml` under `simulation:`.

### Directional market evaluation

A negative edge on the YES ask does not automatically mean there is no opportunity.
For bucket markets, the opposite view may still be tradable through the NO token.

The pricing and simulation layers now evaluate both executable directions separately:

- `buy_yes`
- `buy_no`

Each priced outcome now carries side-specific market data and edges:

- `fair_probability`
- `fair_no_probability`
- `yes_market_bid_probability`
- `yes_market_ask_probability`
- `no_market_bid_probability`
- `no_market_ask_probability`
- `buy_yes_edge`
- `buy_no_edge`
- `selected_direction`
- `attractive_direction`

Interpretation:

- `buy_yes_edge > 0`
  The YES token looks attractive at the executable YES ask.
- `buy_no_edge > 0`
  The NO token looks attractive at the executable NO ask.
- both edges `<= 0` or unavailable
  No directional opportunity exists under the current model and executable prices.

The simulator only counts a trade as available when the attractive side is actually
executable with a real ask and usable depth. A directional edge without an executable
ask is recorded as monitoring information, not as a simulated trade.

### Trusted-regime filter sensitivity

The repository now includes a trusted-regime-only threshold sweep so you can separate:

- no executable edge
- edge that exists but is blocked by conservative thresholds
- signals that cannot be traded because the executable order book is missing

Run the sweep with:

```bash
weather-polymarket-bot sweep-simulation-filters --report-path artifacts/simulation_filter_sweep_report.json --summary-csv-path artifacts/simulation_filter_sweep_summary.csv --decisions-csv-path artifacts/simulation_filter_sweep_trusted_decisions.csv
```

The sweep keeps the important safety rules intact:

- only trusted regimes are included in the main tuning pass
- fallback-probability mode stays blocked
- hybrid warm regimes stay out of the main recommendation
- Kelly sizing stays fractional and capped

It then varies only the conservative execution thresholds, such as:

- minimum edge threshold
- maximum spread
- minimum displayed order-book depth
- Kelly fraction and max position cap

Interpret the output this way:

- `missing_orderbook`
  Structural blocker. The market does not currently expose an executable ask for that outcome.
- `edge_below_threshold`
  Tunable blocker. The model had a quoted executable price, but the fair-vs-market edge was still too small under the tested policy.
- `spread_too_wide` or `thin_ask_depth`
  Tunable execution blockers. These can sometimes be loosened safely.
- `eliminated_by_observation`
  Structural blocker. The bucket is already impossible because the observed intraday max has moved above it.
- `station_not_trusted` or `regime_not_trusted`
  Trust blockers. These are intentional and should not be loosened for the trusted-only recommendation.

The most important practical distinction is:

- if looser profiles start generating trades, the filters were probably too strict
- if looser profiles still generate zero trades and the blocker mix does not move, the problem is probably missing executable books or genuinely tiny edge

In the current stored backtest data, even the loosest trusted-only profile still produces zero simulated trades. That means the zero-trade outcome is not mainly a threshold-tuning issue. The trusted decisions are dominated by missing executable order books, and the few rows with executable asks mostly still show negligible or negative edge.

### Hybrid edge filter

The old `min_edge_threshold` rule was a flat absolute hurdle in price/probability points. That
is too crude for weather buckets because:

- a `1 cent` edge on a `2 cent` ask can be economically large
- a pure percent-edge rule is dangerous on noisy low-priced tails
- the same nominal edge is less meaningful when the model uncertainty is coarse or high

The current default edge policy is now `hybrid`. It combines:

- absolute edge
- relative edge versus executable ask
- net EV after configured fees and slippage
- the per-market uncertainty estimate from the predicted temperature distribution

Plain-language behavior:

- trusted + lower uncertainty:
  smaller absolute edges can pass if the relative edge is still strong and net EV is positive
- cheap tails:
  relative edge matters more, but an absolute floor is still required
- higher uncertainty:
  both the absolute and relative hurdles rise
- coarse/fallback uncertainty:
  the hurdle is tightened further instead of treating the raw fair probability as precise

Important caveat:

- the current uncertainty estimate is good enough to use conservatively as a trading hurdle input
- it is not yet a precise posterior confidence interval for each bucket probability
- when the uncertainty model falls back to broader station/month/lead groupings, the hybrid filter intentionally becomes stricter rather than assuming the probability estimate is sharp

The policy comparison command evaluates four versions on trusted regimes only:

- `flat_absolute`
- `relative_only`
- `uncertainty_only`
- `hybrid`

Run it with:

```bash
weather-polymarket-bot compare-edge-filters --report-path artifacts/edge_policy_comparison_report.json --summary-csv-path artifacts/edge_policy_comparison_summary.csv --decisions-csv-path artifacts/edge_policy_comparison_decisions.csv
```

Current result:

- `hybrid` is the right default policy in principle because it measures low-priced tails more sensibly
- but in the current trusted-regime sample it did not create new executable simulated trades
- the trusted sample still looks bottlenecked by lack of executable opportunity, not by the old flat 3-cent rule alone

### Headline price vs executable price

Polymarket market payloads often contain headline quote fields such as `bestAsk`, `bestBid`,
`lastTradePrice`, and `spread`. Those are useful for discovery and UI inspection, but they are
not the same thing as an executable public CLOB order book.

The bot now audits both layers separately:

- headline/displayed quote fields from the Gamma market payload
- executable public CLOB `/book` results for the YES token tied to each bucket

That matters because a bucket can show a headline `bestAsk` in Gamma while the public CLOB still
returns `404 No orderbook exists` for the token. In that case the contract is not practically
tradable through the current execution path, even if a displayed quote exists.

Run the executable-market audit with:

```bash
weather-polymarket-bot audit-market-data --report-path artifacts/market_data_audit_report.json --summary-dir artifacts/market_data_audit --outcomes-csv-path artifacts/market_data_audit_trusted_outcomes.csv
```

Run the manual verification pass with:

```bash
weather-polymarket-bot verify-market-execution --report-path artifacts/market_execution_verification_report.json --outcomes-csv-path artifacts/market_execution_verification_outcomes.csv --markdown-path artifacts/market_execution_verification_sample.md
```

That verification report is the safest place to sanity-check:

- exact event and market ids
- exact bucket market ids
- exact YES and NO token ids
- fresh Gamma active/closed/accepting-orders status
- fresh CLOB `/book` fetch status for both token sides
- whether a market is blocked by stale selection, inactive contracts, no book, missing asks, or simply no edge

The audit separates:

- `no_orderbook`
  The public CLOB returned no book for the token.
- `missing_best_ask`
  The book exists, but there is no executable ask on the side we need for a buy.
- `contract_inactive`
  The bucket contract is no longer accepting orders, so it should not be counted as live liquidity.
- `edge_below_threshold`
  The executable ask exists, but the fair-vs-market edge is still too small.

Current conclusion after the manual verification pass:

- the earlier blanket `missing_orderbook` conclusion was partially caused by stale market inspection
- fresh sampled weather markets can have real executable books, and the token mapping in the sample was correct
- stale or already-closed contracts do explain a meaningful part of the older blocker counts
- the current no-trade outcome is now better explained by a mix of:
  - `contract_inactive` on older or stale markets
  - `eliminated_by_observation` once the station has already exceeded lower buckets
  - `missing_best_ask` on the remaining feasible bucket in the current trusted market
  - `edge_below_threshold` or simply no model edge on sampled open markets

So the current bottleneck is no longer "we cannot find the right order book." The more accurate statement is:

- market and order-book selection now look correct in the manually verified sample
- executable books do exist for at least some current weather markets
- the project is still not ready for trading because the verified opportunities remain weak or unexecutable at decision time

### Daily monitoring mode

For daily research mode, use:

```bash
weather-polymarket-bot research-monitor --report-path artifacts/research_monitor/latest_report.json --latest-outcomes-path artifacts/research_monitor/latest_outcomes.csv --history-path artifacts/research_monitor/liquidity_history.csv --history-summary-path artifacts/research_monitor/history_summary.json
```

This mode:

- refreshes current markets
- prices the in-scope markets
- records fair probabilities, headline prices, and executable prices separately
- records whether the interesting side is `buy_yes`, `buy_no`, or `none`
- distinguishes:
  - no attractive YES buy but attractive NO buy
  - no real edge in any direction
  - directional edge that is not executable
- logs trusted-regime and hybrid-regime discrepancies
- tracks liquidity availability over time
- does not attempt trading

This is the recommended daily workflow right now.

### Price live markets

```bash
weather-polymarket-bot price-live
```

Model loading order is:

1. `artifacts/guarded_hybrid_selector.pkl` if the matching report exists and explicitly recommends promotion
2. `artifacts/bucket_probability_model.pkl`
3. fallback generic distribution

Live pricing logs and signal metadata make this inspectable. Each signal includes:

- `probability_mode`
- `selected_model_variant`
- `selection_reason`
- `hybrid_eligible`
- `fallback_to_baseline`
- trust and coverage metadata for the selected station/regime

If the artifact exists but station/regime history is thin, live pricing still marks that explicitly through the trust metadata fields instead of silently treating the probability as high confidence.

### Recommended end-to-end sequence

```bash
weather-polymarket-bot discover-markets
weather-polymarket-bot parse-rules
weather-polymarket-bot ingest-realized-obs --start-date 2026-03-15 --end-date 2026-03-29
weather-polymarket-bot backfill-forecast-history --start-date 2026-03-15 --end-date 2026-03-29 --lookback-days 2 --init-hours 0,6,12,18
weather-polymarket-bot build-training-data --output-path artifacts/training_data.csv
weather-polymarket-bot coverage-audit --report-path artifacts/coverage_after.json --summary-dir artifacts/coverage_after_summaries
weather-polymarket-bot fit-calibration --artifact-path artifacts/bucket_probability_model.pkl --diagnostics-path artifacts/calibration_diagnostics.json
weather-polymarket-bot evaluate-calibration --mode walk_forward
weather-polymarket-bot compare-calibration-models --report-path artifacts/calibration_model_comparison.json --summary-dir artifacts/calibration_model_comparison
weather-polymarket-bot fit-hybrid-selector --artifact-path artifacts/guarded_hybrid_selector.pkl --report-path artifacts/guarded_hybrid_selector_report.json --summary-dir artifacts/guarded_hybrid_selector
weather-polymarket-bot price-live
```

### Recommended daily workflow right now

If you want one command to run every day on the current strongest trading-oriented path, use:

```bash
weather-polymarket-bot run-rjtt-daily
```

Then inspect:

- `artifacts/rjtt_daily/daily_summary.json`
- `artifacts/rjtt_daily/focus_report.json`
- `artifacts/rjtt_daily/rjtt_timing_report.json`
- `artifacts/rjtt_daily/rjtt_stability_report.json`
- `artifacts/rjtt_daily/next_candidate_ranking.json`

If you want the lighter market-wide monitoring workflow instead, use:

```bash
weather-polymarket-bot research-monitor
```

Then inspect:

- `artifacts/research_monitor/latest_report.json`
- `artifacts/research_monitor/latest_outcomes.csv`
- `artifacts/research_monitor/history_summary.json`

That gives you the current trusted-regime fair probabilities, headline prices, executable prices,
and liquidity availability without assuming the market is actually tradable.

### Settle markets from stored observations

```bash
weather-polymarket-bot settle
```

### Run backtests from stored snapshot signals

```bash
weather-polymarket-bot backtest
```

## FastAPI routes

- `GET /markets`
- `GET /markets/{id}`
- `GET /forecasts/{market_id}`
- `GET /prices/{market_id}`
- `GET /signals`
- `POST /paper-trade/run`
- `GET /health`

## Demo notebook

`notebooks/01_market_discovery.ipynb` demonstrates:

1. Parsing one weather market.
2. Resolving the settlement station.
3. Building a mock GraphCast-derived feature vector.
4. Fitting a tiny calibration model.
5. Converting to fair bucket probabilities.
6. Comparing against exemplar market prices.
7. Computing fractional Kelly sizes.

## Docker

```bash
docker compose up --build
```

The compose file starts:

- The FastAPI app.
- Postgres for development.

SQLite remains the default fallback for local single-user development.

## Notes on live trading

Public CLOB book access is implemented. Live order placement is intentionally isolated behind an explicit client method because proper Polymarket order submission requires signed EIP-712 payloads. Keep the system in dry-run or paper mode until you integrate and validate the official signing flow.
