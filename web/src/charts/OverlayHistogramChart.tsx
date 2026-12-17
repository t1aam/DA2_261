import {Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import {LegendSwatch} from './SeriesLinesChart';
import {ACCENT, GRID, MARGIN, TICK, tooltipProps} from './theme';

const NEUTRAL = [
  {stroke: 'var(--color-text-secondary)', dash: undefined},
  {stroke: 'var(--color-text-disabled)', dash: '6 3'},
  {stroke: 'var(--color-border-control)', dash: '2 3'},
];

export type Histogram = {name: string; edges: number[]; counts: number[]};

export function OverlayHistogramChart({series, label, format, height = 320}: {series: Histogram[]; label: string; format: (v: number) => string; height?: number}) {
  const first = series[0];
  if (!first) return null;
  const data = first.counts.map((_, i) => {
    const row: Record<string, number> = {x: (first.edges[i]! + first.edges[i + 1]!) / 2};
    for (const h of series) row[h.name] = h.counts[i] ?? 0;
    return row;
  });
  return (
    <div>
      <div role="img" aria-label={label} style={{width: '100%', height}}>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={MARGIN}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tick={TICK} tickLine={false} axisLine={{stroke: GRID}} tickFormatter={format} minTickGap={40} />
            <YAxis tick={TICK} tickLine={false} axisLine={false} width={48} />
            <Tooltip
              labelFormatter={(v) => (typeof v === 'number' ? `Lãi/lỗ quanh ${format(v)} đ` : String(v))}
              {...tooltipProps}
            />
            {series.map((h, i) => (
              <Area
                key={h.name}
                type="monotone"
                dataKey={h.name}
                name={h.name}
                stroke={i === 0 ? ACCENT : NEUTRAL[(i - 1) % NEUTRAL.length]!.stroke}
                strokeDasharray={i === 0 ? undefined : NEUTRAL[(i - 1) % NEUTRAL.length]!.dash}
                strokeWidth={i === 0 ? 2 : 1.5}
                fill={i === 0 ? ACCENT : 'none'}
                fillOpacity={0.1}
                dot={false}
                isAnimationActive={false}
              />
            ))}
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div style={{display: 'flex', flexWrap: 'wrap', gap: '4px 16px', paddingBlockStart: 8}}>
        {series.map((h, i) => (
          <LegendSwatch key={h.name} name={h.name} stroke={i === 0 ? ACCENT : NEUTRAL[(i - 1) % NEUTRAL.length]!.stroke} dash={i === 0 ? undefined : NEUTRAL[(i - 1) % NEUTRAL.length]!.dash} />
        ))}
      </div>
    </div>
  );
}
