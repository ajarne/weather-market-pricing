import { api } from '../lib/api';
import { useFetch } from '../lib/hooks';
import Card from '../components/Card';
import Loader from '../components/Loader';
import ErrorBox from '../components/ErrorBox';

export default function OverviewPage() {
  const health = useFetch(() => api.health());
  const trust = useFetch(() => api.trustDashboard());

  if (health.loading && trust.loading) return <Loader />;

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold text-text-primary">Overview</h1>

      {health.error && <ErrorBox message={health.error} />}

      {health.data && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <StatCard
            label="Database"
            value={health.data.database_ok ? 'OK' : 'Error'}
            color={health.data.database_ok ? 'text-green' : 'text-red'}
          />
          <StatCard label="Mode" value={health.data.execution_mode} />
          <StatCard label="Markets Tracked" value={String(health.data.markets_tracked)} />
          <StatCard
            label="Forecast Source"
            value={health.data.forecast_source}
          />
        </div>
      )}

      {trust.error && (
        <Card>
          <p className="text-sm text-text-muted">
            Trust dashboard not available — run <code className="text-accent text-xs">wpb trust-dashboard</code> to generate.
          </p>
        </Card>
      )}

      {trust.data && (
        <>
          <h2 className="text-lg font-medium text-text-primary mt-8">Regime Trust</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <StatCard
              label="Total Regimes"
              value={String(trust.data.universe.total_regimes)}
            />
            <StatCard
              label="Trusted"
              value={String(trust.data.universe.trusted_count)}
              color="text-green"
            />
            <StatCard
              label="Trust Rate"
              value={`${(trust.data.universe.trust_rate * 100).toFixed(1)}%`}
              color="text-accent-hover"
            />
            <StatCard
              label="Stations"
              value={trust.data.universe.trusted_stations.join(', ') || '—'}
            />
          </div>

          {trust.data.progress && (
            <Card>
              <h3 className="text-sm font-medium text-text-secondary mb-2">Progress vs Baseline</h3>
              <div className="flex gap-6 text-sm">
                <div>
                  <span className="text-text-muted">Delta trusted: </span>
                  <span className={trust.data.progress.delta_trusted > 0 ? 'text-green' : 'text-text-primary'}>
                    {trust.data.progress.delta_trusted > 0 ? '+' : ''}
                    {trust.data.progress.delta_trusted}
                  </span>
                </div>
                {trust.data.progress.newly_trusted_stations.length > 0 && (
                  <div>
                    <span className="text-text-muted">New: </span>
                    <span className="text-green">{trust.data.progress.newly_trusted_stations.join(', ')}</span>
                  </div>
                )}
                {trust.data.progress.lost_trusted_stations.length > 0 && (
                  <div>
                    <span className="text-text-muted">Lost: </span>
                    <span className="text-red">{trust.data.progress.lost_trusted_stations.join(', ')}</span>
                  </div>
                )}
              </div>
            </Card>
          )}

          <TierBreakdown tiers={trust.data.tiers} />
        </>
      )}
    </div>
  );
}

function StatCard({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <Card>
      <p className="text-xs text-text-muted mb-1">{label}</p>
      <p className={`text-lg font-semibold ${color || 'text-text-primary'}`}>{value}</p>
    </Card>
  );
}

function TierBreakdown({ tiers }: { tiers: Record<string, unknown[]> }) {
  const order = ['trusted', 'near_trusted', 'data_starved', 'quality_blocked', 'mixed_blocked'];
  const colors: Record<string, string> = {
    trusted: 'bg-green',
    near_trusted: 'bg-yellow',
    data_starved: 'bg-orange',
    quality_blocked: 'bg-red',
    mixed_blocked: 'bg-red-dim',
  };
  const total = Object.values(tiers).reduce((s, arr) => s + arr.length, 0);
  if (total === 0) return null;

  return (
    <Card>
      <h3 className="text-sm font-medium text-text-secondary mb-3">Tier Breakdown</h3>
      <div className="flex rounded-full overflow-hidden h-3 bg-surface-hover">
        {order.map((tier) => {
          const count = (tiers[tier] || []).length;
          if (count === 0) return null;
          const pct = (count / total) * 100;
          return (
            <div
              key={tier}
              className={`${colors[tier]} transition-all`}
              style={{ width: `${pct}%` }}
              title={`${tier}: ${count}`}
            />
          );
        })}
      </div>
      <div className="flex gap-4 mt-2 text-xs text-text-muted">
        {order.map((tier) => {
          const count = (tiers[tier] || []).length;
          if (count === 0) return null;
          return (
            <span key={tier} className="flex items-center gap-1">
              <span className={`w-2 h-2 rounded-full ${colors[tier]}`} />
              {tier.replace('_', ' ')} ({count})
            </span>
          );
        })}
      </div>
    </Card>
  );
}
