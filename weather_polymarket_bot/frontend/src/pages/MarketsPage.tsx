import { useState } from 'react';
import { api, type MarketSummary } from '../lib/api';
import { useFetch } from '../lib/hooks';
import Card from '../components/Card';
import Loader from '../components/Loader';
import ErrorBox from '../components/ErrorBox';

export default function MarketsPage() {
  const markets = useFetch(() => api.markets());
  const signals = useFetch(() => api.signals());
  const [filter, setFilter] = useState<'all' | 'active' | 'closed'>('all');

  if (markets.loading) return <Loader />;
  if (markets.error) return <ErrorBox message={markets.error} />;

  const data = markets.data || [];
  const filtered = data.filter((m) => {
    if (filter === 'active') return m.active && !m.closed;
    if (filter === 'closed') return m.closed;
    return true;
  });

  const activeCount = data.filter((m) => m.active && !m.closed).length;
  const closedCount = data.filter((m) => m.closed).length;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold text-text-primary">Markets</h1>
        <div className="flex gap-1 text-xs">
          {(['all', 'active', 'closed'] as const).map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1 rounded-md transition-colors ${
                filter === f
                  ? 'bg-accent/10 text-accent-hover'
                  : 'text-text-muted hover:text-text-primary hover:bg-surface-hover'
              }`}
            >
              {f === 'all' ? `All (${data.length})` : f === 'active' ? `Active (${activeCount})` : `Closed (${closedCount})`}
            </button>
          ))}
        </div>
      </div>

      {signals.data && signals.data.length > 0 && (
        <Card>
          <h2 className="text-sm font-medium text-text-secondary mb-3">Latest Signals</h2>
          <div className="space-y-2">
            {signals.data.slice(0, 5).map((s, i) => (
              <div key={i} className="flex justify-between items-center text-sm border-b border-border/50 pb-2 last:border-0">
                <span className="font-mono text-xs text-text-secondary">{s.market_group_id?.slice(0, 12)}...</span>
                <div className="flex gap-4">
                  {s.fair_price != null && (
                    <span className="text-text-muted">
                      Fair: <span className="text-text-primary font-mono">{Number(s.fair_price).toFixed(3)}</span>
                    </span>
                  )}
                  {s.edge != null && (
                    <span className={Number(s.edge) > 0 ? 'text-green' : 'text-red'}>
                      Edge: {Number(s.edge) > 0 ? '+' : ''}{(Number(s.edge) * 100).toFixed(1)}%
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </Card>
      )}

      <Card className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs text-text-muted border-b border-border">
              <th className="pb-2 pr-4">Question</th>
              <th className="pb-2 pr-4">City</th>
              <th className="pb-2 pr-4">Target Date</th>
              <th className="pb-2 pr-4">Status</th>
              <th className="pb-2">State</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((m) => (
              <MarketRow key={m.market_group_id} market={m} />
            ))}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={5} className="py-8 text-center text-text-muted">No markets found</td>
              </tr>
            )}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

function MarketRow({ market }: { market: MarketSummary }) {
  return (
    <tr className="border-b border-border/50 hover:bg-surface-hover transition-colors">
      <td className="py-2 pr-4 max-w-xs truncate" title={market.question}>
        <div className="flex flex-col gap-0.5">
          {market.question}
          {market.slug && (
            <a
              href={`https://polymarket.com/event/${market.slug}`}
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs text-accent hover:text-accent-hover hover:underline"
            >
              View on Polymarket
            </a>
          )}
        </div>
      </td>
      <td className="py-2 pr-4 text-text-secondary">{market.city || '—'}</td>
      <td className="py-2 pr-4 font-mono text-xs">{market.target_date || '—'}</td>
      <td className="py-2 pr-4">
        <span className={`text-xs px-2 py-0.5 rounded ${
          market.status === 'resolved' ? 'bg-text-muted/10 text-text-muted' : 'bg-accent/10 text-accent-hover'
        }`}>
          {market.status}
        </span>
      </td>
      <td className="py-2">
        {market.closed ? (
          <span className="text-xs text-text-muted">Closed</span>
        ) : market.active ? (
          <span className="text-xs text-green">Active</span>
        ) : (
          <span className="text-xs text-yellow">Inactive</span>
        )}
      </td>
    </tr>
  );
}
