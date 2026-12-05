import { useState } from 'react';
import { api } from '../lib/api';
import { useFetch } from '../lib/hooks';
import Card from '../components/Card';
import TierBadge from '../components/TierBadge';
import Loader from '../components/Loader';
export default function TrustDashboardPage() {
  const { data, loading, error } = useFetch(() => api.trustDashboard());
  const [filterTier, setFilterTier] = useState<string>('all');

  if (loading) return <Loader />;
  if (error) return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold text-text-primary">Trust Dashboard</h1>
      <Card>
        <p className="text-sm text-text-secondary mb-3">No trust dashboard report found yet.</p>
        <p className="text-xs text-text-muted mb-2">Run the following pipeline to generate it:</p>
        <pre className="text-xs bg-surface rounded-md p-3 font-mono text-accent-hover">
{`wpb evaluate-calibration   # generates walk-forward evaluation
wpb trust-dashboard         # builds the trust dashboard report`}
        </pre>
      </Card>
    </div>
  );
  if (!data) return null;

  const tiers = data.tiers || {};
  const allRegimes: Regime[] = Object.entries(tiers).flatMap(([tier, items]) =>
    (items as Record<string, unknown>[]).map((item) => ({ ...item, tier } as Regime))
  );

  const filtered = filterTier === 'all'
    ? allRegimes
    : allRegimes.filter((r) => r.tier === filterTier);

  const tierOptions = ['all', 'trusted', 'near_trusted', 'data_starved', 'quality_blocked', 'mixed_blocked'];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold text-text-primary">Trust Dashboard</h1>
        <div className="flex items-center gap-2">
          <span className="text-xs text-text-muted">Filter:</span>
          <select
            value={filterTier}
            onChange={(e) => setFilterTier(e.target.value)}
            className="text-xs bg-surface-elevated border border-border rounded px-2 py-1 text-text-primary focus:outline-none focus:border-accent"
          >
            {tierOptions.map((t) => (
              <option key={t} value={t}>{t === 'all' ? 'All tiers' : t.replace('_', ' ')}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid grid-cols-3 md:grid-cols-5 gap-3">
        <MiniStat label="Total" value={data.universe.total_regimes} />
        <MiniStat label="Trusted" value={data.universe.trusted_count} color="text-green" />
        <MiniStat label="Trust Rate" value={`${(data.universe.trust_rate * 100).toFixed(1)}%`} />
        <MiniStat label="Weak" value={data.universe.weak_count ?? (data.universe.total_regimes - data.universe.trusted_count)} color="text-yellow" />
        <MiniStat label="Filtered" value={filtered.length} />
      </div>

      <Card>
        <h3 className="text-sm font-medium text-text-secondary mb-3">Tier Legend</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
          <TierDesc
            tier="trusted"
            color="text-green"
            description="Passes all quality gates: enough data rows, enough unique dates, RMSE within threshold, and calibration metrics acceptable. Ready for live trading."
          />
          <TierDesc
            tier="near_trusted"
            color="text-yellow"
            description="Has sufficient data and quality looks good, but is 1-2 unique dates short of the minimum. A few more daily runs will promote it."
          />
          <TierDesc
            tier="data_starved"
            color="text-orange"
            description="Not enough forecast+observation pairs to evaluate. Primary blocker is lack of historical data. Needs more daily paper-trade runs to accumulate rows."
          />
          <TierDesc
            tier="quality_blocked"
            color="text-red"
            description="Has enough data, but fails one or more quality thresholds (RMSE > 3.0C, high residual std, poor calibration, or high below-threshold rate)."
          />
          <TierDesc
            tier="mixed_blocked"
            color="text-red"
            description="Both data and quality issues. Needs more rows AND the existing data shows quality problems. Hardest tier to promote."
          />
        </div>
      </Card>

      <Card className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs text-text-muted border-b border-border">
              <th className="pb-2 pr-4">Regime</th>
              <th className="pb-2 pr-4">Station</th>
              <th className="pb-2 pr-4">City</th>
              <th className="pb-2 pr-4">Lead Time</th>
              <th className="pb-2 pr-4">Tier</th>
              <th className="pb-2 pr-4">RMSE</th>
              <th className="pb-2 pr-4">Rows</th>
              <th className="pb-2 pr-4">Dates</th>
              <th className="pb-2">Blocker</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((r) => (
              <tr key={r.regime_key} className="border-b border-border/50 hover:bg-surface-hover transition-colors">
                <td className="py-2 pr-4 font-mono text-xs">{r.regime_key}</td>
                <td className="py-2 pr-4">{r.station_code}</td>
                <td className="py-2 pr-4 text-text-secondary">{r.station_city || '—'}</td>
                <td className="py-2 pr-4 text-text-secondary">{r.lead_time_bucket}</td>
                <td className="py-2 pr-4"><TierBadge tier={r.tier} /></td>
                <td className="py-2 pr-4 font-mono">{r.rmse != null ? Number(r.rmse).toFixed(2) : '—'}</td>
                <td className="py-2 pr-4 font-mono">{r.joined_rows ?? '—'}</td>
                <td className="py-2 pr-4 font-mono">{r.joined_unique_target_dates ?? '—'}</td>
                <td className="py-2 text-xs text-text-muted">{r.blocker_summary || r.trust_failure_reason || '—'}</td>
              </tr>
            ))}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={9} className="py-8 text-center text-text-muted">No regimes in this tier</td>
              </tr>
            )}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

interface Regime {
  regime_key: string;
  station_code: string;
  station_city?: string;
  lead_time_bucket: string;
  tier: string;
  rmse?: number | null;
  joined_rows?: number;
  joined_unique_target_dates?: number;
  blocker_summary?: string;
  trust_failure_reason?: string;
  [key: string]: unknown;
}

function MiniStat({ label, value, color }: { label: string; value: number | string; color?: string }) {
  return (
    <Card>
      <p className="text-xs text-text-muted">{label}</p>
      <p className={`text-base font-semibold ${color || 'text-text-primary'}`}>{value}</p>
    </Card>
  );
}

function TierDesc({ tier, color, description }: { tier: string; color: string; description: string }) {
  return (
    <div className="flex gap-2">
      <span className={`font-semibold ${color} whitespace-nowrap`}>{tier.replace(/_/g, ' ')}</span>
      <span className="text-text-muted">{description}</span>
    </div>
  );
}
