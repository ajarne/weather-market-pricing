import { api } from '../lib/api';
import { useFetch } from '../lib/hooks';
import Card from '../components/Card';
import Loader from '../components/Loader';
import ErrorBox from '../components/ErrorBox';

interface Lane {
  regime_key: string;
  decision_count: number;
  positive_ev_executable_count: number;
  allowed_snapshot_count: number;
  entry_count: number;
  open_position_count: number;
  closed_position_count: number;
  recurring_position_count: number;
  average_entry_net_ev: number | null;
  average_entry_size_usd: number | null;
  realized_total_pnl: number;
  realized_average_pnl: number | null;
  realized_win_rate: number | null;
  blocked_reason_counts: Record<string, number>;
  timing_profile: unknown[];
  recurring_outcomes: unknown[];
}

interface LaneStatusSummary {
  focus_regime: string;
  live_allowed_trade_count: number;
  focus_allowed_trade_count: number;
  focus_recommendation: string;
  timing_material_gain: boolean;
  next_candidate: string | null;
}

interface PerformanceData {
  status: string;
  workflow: {
    target_regimes: string[];
    monitor_regimes: string[];
    signal_history_count: number;
    decision_count: number;
    entry_count: number;
    open_position_count: number;
    closed_position_count: number;
    lane_summary: { lanes: Lane[] };
    lane_comparison: {
      stronger_lane: string;
      lanes: Lane[];
      summary: { lane_count: number; top_lane_entry_count: number };
    };
    blocked_reason_summary: {
      status: string;
      overall: Record<string, number>;
      by_lane: Record<string, Record<string, number>>;
    };
    lane_status_refresh: {
      primary_summary: LaneStatusSummary;
      candidate_summary: LaneStatusSummary;
      candidate_status: string;
    };
  } | null;
  trust: {
    universe: {
      total_regimes: number;
      trusted_count: number;
      near_trusted_count: number;
      data_starved_count: number;
      trust_rate: number;
    };
  } | null;
  run_history: Array<{
    date: string;
    started_at: string;
    finished_at: string;
    status: string;
    failed_steps?: string[];
  }>;
}

export default function PerformancePage() {
  const perf = useFetch(() => api.performance<PerformanceData>());

  if (perf.loading) return <Loader />;
  if (perf.error) return <ErrorBox message={perf.error} />;
  if (!perf.data) return <ErrorBox message="No performance data available" />;

  const data = perf.data;
  const workflow = data.workflow;
  const trust = data.trust;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold text-text-primary">Performance</h1>
        <button
          onClick={perf.refetch}
          className="text-xs px-3 py-1.5 rounded-md bg-surface-hover text-text-secondary hover:text-text-primary transition-colors"
        >
          Refresh
        </button>
      </div>

      {/* Top-level stats */}
      {workflow ? (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <StatCard label="Signals" value={workflow.signal_history_count} />
          <StatCard label="Decisions" value={workflow.decision_count} />
          <StatCard label="Entries" value={workflow.entry_count} color="text-accent-hover" />
          <StatCard label="Open Positions" value={workflow.open_position_count} />
          <StatCard label="Closed Positions" value={workflow.closed_position_count} />
        </div>
      ) : (
        <Card>
          <p className="text-sm text-text-muted">
            No paper trading data yet. Run{' '}
            <code className="text-accent text-xs">wpb run-primary-paper-trading</code> to generate.
          </p>
        </Card>
      )}

      {/* Lane Performance */}
      {workflow && workflow.lane_summary.lanes.length > 0 && (
        <>
          <h2 className="text-lg font-medium text-text-primary">Lane Performance</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {workflow.lane_summary.lanes.map((lane) => (
              <LaneCard
                key={lane.regime_key}
                lane={lane}
                isStronger={lane.regime_key === workflow.lane_comparison.stronger_lane}
              />
            ))}
          </div>
        </>
      )}

      {/* Regime Recommendations */}
      {workflow?.lane_status_refresh && (
        <>
          <h2 className="text-lg font-medium text-text-primary">Regime Recommendations</h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <RecommendationCard
              title="Primary Lane"
              summary={workflow.lane_status_refresh.primary_summary}
            />
            <RecommendationCard
              title="Candidate Lane"
              summary={workflow.lane_status_refresh.candidate_summary}
              candidateStatus={workflow.lane_status_refresh.candidate_status}
            />
          </div>
        </>
      )}

      {/* Blocked Reasons */}
      {workflow?.blocked_reason_summary.status !== 'no_data' && workflow?.blocked_reason_summary && (
        <>
          <h2 className="text-lg font-medium text-text-primary">Blocked Reasons</h2>
          <Card>
            {Object.keys(workflow.blocked_reason_summary.overall).length > 0 ? (
              <div className="space-y-2">
                {Object.entries(workflow.blocked_reason_summary.overall).map(([reason, count]) => (
                  <div key={reason} className="flex justify-between text-sm">
                    <span className="text-text-secondary">{reason.replace(/_/g, ' ')}</span>
                    <span className="text-text-primary font-medium">{count}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-sm text-text-muted">No blocked decisions recorded.</p>
            )}
          </Card>
        </>
      )}

      {/* Trust Context */}
      {trust && (
        <>
          <h2 className="text-lg font-medium text-text-primary">Trust Context</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <StatCard label="Total Regimes" value={trust.universe.total_regimes} />
            <StatCard
              label="Trusted"
              value={trust.universe.trusted_count}
              color="text-green"
            />
            <StatCard
              label="Near Trusted"
              value={trust.universe.near_trusted_count ?? 0}
              color="text-yellow"
            />
            <StatCard
              label="Data Starved"
              value={trust.universe.data_starved_count ?? 0}
              color="text-orange"
            />
          </div>
        </>
      )}

      {/* Run History */}
      {data.run_history.length > 0 && (
        <>
          <h2 className="text-lg font-medium text-text-primary">Run History</h2>
          <Card>
            <div className="space-y-1">
              {data.run_history.slice(-20).reverse().map((run, i) => {
                const dotColor =
                  run.status === 'completed'
                    ? 'bg-green'
                    : run.status === 'partial_failure'
                    ? 'bg-yellow'
                    : 'bg-red';
                const textColor =
                  run.status === 'completed'
                    ? 'text-green'
                    : run.status === 'partial_failure'
                    ? 'text-yellow'
                    : 'text-red';
                return (
                  <div key={i} className="flex items-center gap-3 text-sm py-1">
                    <span className={`w-2 h-2 rounded-full ${dotColor}`} />
                    <span className="text-text-muted w-24">{run.date}</span>
                    <span className="text-text-secondary">
                      {run.started_at.slice(11, 19)} — {run.finished_at.slice(11, 19)} UTC
                    </span>
                    {run.failed_steps && run.failed_steps.length > 0 && (
                      <span className="text-xs text-text-muted">
                        failed: {run.failed_steps.join(', ')}
                      </span>
                    )}
                    <span className={`ml-auto text-xs ${textColor}`}>{run.status}</span>
                  </div>
                );
              })}
            </div>
          </Card>
        </>
      )}

      {/* Empty state when no history */}
      {data.run_history.length === 0 && (
        <Card>
          <p className="text-sm text-text-muted">
            No run history yet. Enable daily automation to start accumulating data.
          </p>
          <pre className="mt-3 text-xs text-text-secondary bg-surface-hover rounded p-3 overflow-x-auto">
{`# Install the daily launchd job:
cp scripts/com.wpb.daily-paper-trade.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.wpb.daily-paper-trade.plist

# Or run manually:
./scripts/daily_paper_trade.sh`}
          </pre>
        </Card>
      )}
    </div>
  );
}

function StatCard({
  label,
  value,
  color,
}: {
  label: string;
  value: number | string;
  color?: string;
}) {
  return (
    <Card>
      <p className="text-xs text-text-muted mb-1">{label}</p>
      <p className={`text-lg font-semibold ${color || 'text-text-primary'}`}>
        {typeof value === 'number' ? value.toLocaleString() : value}
      </p>
    </Card>
  );
}

function LaneCard({ lane, isStronger }: { lane: Lane; isStronger: boolean }) {
  const [station, bucket] = lane.regime_key.split('|');
  return (
    <Card>
      <div className="flex items-center gap-2 mb-3">
        <h3 className="text-sm font-semibold text-text-primary">
          {station}{' '}
          <span className="text-text-muted font-normal">{bucket}</span>
        </h3>
        {isStronger && (
          <span className="text-xs px-2 py-0.5 rounded-full bg-green/10 text-green">
            stronger
          </span>
        )}
      </div>

      <div className="grid grid-cols-3 gap-y-2 gap-x-4 text-sm">
        <Metric label="Decisions" value={lane.decision_count} />
        <Metric label="+EV Executable" value={lane.positive_ev_executable_count} />
        <Metric label="Entries" value={lane.entry_count} />
        <Metric label="Open" value={lane.open_position_count} />
        <Metric label="Closed" value={lane.closed_position_count} />
        <Metric label="Recurring" value={lane.recurring_position_count} />
        <Metric
          label="Total PnL"
          value={lane.realized_total_pnl !== null ? `$${lane.realized_total_pnl.toFixed(2)}` : '—'}
          color={
            lane.realized_total_pnl > 0
              ? 'text-green'
              : lane.realized_total_pnl < 0
                ? 'text-red'
                : undefined
          }
        />
        <Metric
          label="Win Rate"
          value={lane.realized_win_rate !== null ? `${(lane.realized_win_rate * 100).toFixed(1)}%` : '—'}
        />
        <Metric
          label="Avg EV"
          value={lane.average_entry_net_ev !== null ? lane.average_entry_net_ev.toFixed(4) : '—'}
        />
      </div>

      {Object.keys(lane.blocked_reason_counts).length > 0 && (
        <div className="mt-3 pt-3 border-t border-border">
          <p className="text-xs text-text-muted mb-1">Blocked reasons:</p>
          <div className="flex flex-wrap gap-2">
            {Object.entries(lane.blocked_reason_counts).map(([reason, count]) => (
              <span
                key={reason}
                className="text-xs px-2 py-0.5 rounded bg-surface-hover text-text-secondary"
              >
                {reason.replace(/_/g, ' ')}: {count}
              </span>
            ))}
          </div>
        </div>
      )}
    </Card>
  );
}

function Metric({
  label,
  value,
  color,
}: {
  label: string;
  value: number | string;
  color?: string;
}) {
  return (
    <div>
      <p className="text-xs text-text-muted">{label}</p>
      <p className={`font-medium ${color || 'text-text-primary'}`}>{value}</p>
    </div>
  );
}

function RecommendationCard({
  title,
  summary,
  candidateStatus,
}: {
  title: string;
  summary: LaneStatusSummary;
  candidateStatus?: string;
}) {
  const recColors: Record<string, string> = {
    keep_under_review: 'text-yellow',
    stay_monitor_only: 'text-orange',
    promote: 'text-green',
    drop: 'text-red',
  };

  return (
    <Card>
      <h3 className="text-sm font-semibold text-text-primary mb-3">{title}</h3>
      <div className="space-y-2 text-sm">
        <div className="flex justify-between">
          <span className="text-text-muted">Focus regime</span>
          <span className="text-text-primary font-mono text-xs">{summary.focus_regime}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-text-muted">Recommendation</span>
          <span
            className={`font-medium ${
              recColors[summary.focus_recommendation] || 'text-text-primary'
            }`}
          >
            {summary.focus_recommendation.replace(/_/g, ' ')}
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-text-muted">Allowed trades</span>
          <span className="text-text-primary">{summary.live_allowed_trade_count}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-text-muted">Timing gain</span>
          <span className={summary.timing_material_gain ? 'text-green' : 'text-text-secondary'}>
            {summary.timing_material_gain ? 'Yes' : 'No'}
          </span>
        </div>
        {candidateStatus && (
          <div className="flex justify-between">
            <span className="text-text-muted">Candidate status</span>
            <span className={recColors[candidateStatus] || 'text-text-primary'}>
              {candidateStatus.replace(/_/g, ' ')}
            </span>
          </div>
        )}
      </div>
    </Card>
  );
}
