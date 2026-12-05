const colors: Record<string, string> = {
  trusted: 'bg-green',
  near_trusted: 'bg-yellow',
  data_starved: 'bg-orange',
  quality_blocked: 'bg-red',
  mixed_blocked: 'bg-red-dim',
  no_data: 'bg-text-muted',
};

export default function StatusDot({ tier }: { tier: string }) {
  return (
    <span className={`inline-block w-2 h-2 rounded-full ${colors[tier] || 'bg-text-muted'}`} />
  );
}
