const BASE = '/api';

async function fetchJson<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}

export interface HealthStatus {
  database_ok: boolean;
  forecast_source: string;
  execution_mode: string;
  markets_tracked: number;
  latest_signal_at: string | null;
  details: Record<string, unknown>;
}

export interface MarketSummary {
  market_group_id: string;
  slug: string | null;
  question: string;
  city: string | null;
  target_date: string | null;
  status: string;
  active: boolean;
  closed: boolean;
}

export interface Signal {
  id?: number;
  market_group_id: string;
  signal_type?: string;
  fair_price?: number;
  market_price?: number;
  edge?: number;
  confidence?: number;
  created_at?: string;
  [key: string]: unknown;
}

export interface TrustDashboard {
  universe: {
    total_regimes: number;
    trusted_count: number;
    trust_rate: number;
    trusted_stations: string[];
    weak_count?: number;
  };
  tiers: Record<string, unknown[]>;
  backfill_plan: unknown[];
  progress?: {
    delta_trusted: number;
    newly_trusted_stations: string[];
    lost_trusted_stations: string[];
  };
  [key: string]: unknown;
}

export interface BackfillPlan {
  status: string;
  targets: BackfillTarget[];
  station_codes: string[];
  estimated_api_calls: number;
  estimated_new_regimes_promotable: number;
  plan_metadata: Record<string, unknown>;
  targeted_backfill_args: Record<string, unknown>;
}

export interface BackfillTarget {
  station_code: string;
  city: string;
  regime_key: string;
  tier: string;
  rows_needed: number;
  dates_needed: number;
  missing_obs: number;
  promotion_priority: number;
  recommended_action: string;
}

export const api = {
  health: () => fetchJson<HealthStatus>('/health'),
  markets: () => fetchJson<MarketSummary[]>('/markets'),
  signals: () => fetchJson<Signal[]>('/signals'),
  trustDashboard: () => fetchJson<TrustDashboard>('/dashboard/trust'),
  backfillPlan: () => fetchJson<BackfillPlan>('/dashboard/backfill-plan'),
  evaluation: () => fetchJson<Record<string, unknown>>('/dashboard/evaluation'),
  performance: <T>() => fetchJson<T>('/dashboard/performance'),
};
