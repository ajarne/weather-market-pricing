const styles: Record<string, string> = {
  trusted: 'bg-green/10 text-green border-green/20',
  near_trusted: 'bg-yellow/10 text-yellow border-yellow/20',
  data_starved: 'bg-orange/10 text-orange border-orange/20',
  quality_blocked: 'bg-red/10 text-red border-red/20',
  mixed_blocked: 'bg-red/10 text-red-dim border-red/20',
  no_data: 'bg-text-muted/10 text-text-muted border-text-muted/20',
};

const labels: Record<string, string> = {
  trusted: 'Trusted',
  near_trusted: 'Near Trusted',
  data_starved: 'Data Starved',
  quality_blocked: 'Quality Blocked',
  mixed_blocked: 'Mixed Blocked',
  no_data: 'No Data',
};

export default function TierBadge({ tier }: { tier: string }) {
  return (
    <span
      className={`inline-block px-2 py-0.5 text-xs font-medium rounded border ${
        styles[tier] || styles.no_data
      }`}
    >
      {labels[tier] || tier}
    </span>
  );
}
