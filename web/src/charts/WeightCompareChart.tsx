import {Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import {ACCENT, GRID, TICK, tooltipProps} from './theme';

const NEUTRAL = 'var(--color-border-control)';

export type WeightRow = {name: string; before: number; after: number};

export function WeightCompareChart({rows, beforeName, afterName, label}: {rows: WeightRow[]; beforeName: string; afterName: string; label: string}) {
  const pct = (v: number) => `${(v * 100).toLocaleString('vi-VN', {maximumFractionDigits: 1, minimumFractionDigits: 1})}%`;
  const height = Math.max(200, rows.length * 34 + 56);
  return (
    <div>
      <div role="img" aria-label={label} style={{width: '100%', height}}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} layout="vertical" margin={{top: 4, right: 16, bottom: 0, left: 0}} barCategoryGap={6} barGap={2}>
            <CartesianGrid stroke={GRID} horizontal={false} />
            <XAxis type="number" tick={TICK} tickLine={false} axisLine={false} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
            <YAxis type="category" dataKey="name" tick={TICK} tickLine={false} axisLine={false} width={44} interval={0} />
            <Tooltip
              cursor={{fill: 'var(--color-background-muted)'}}
              formatter={(v) => (typeof v === 'number' ? pct(v) : String(v))}
              {...tooltipProps}
            />
            <Bar dataKey="before" name={beforeName} fill={NEUTRAL} barSize={10} isAnimationActive={false} />
            <Bar dataKey="after" name={afterName} fill={ACCENT} barSize={10} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div style={{display: 'flex', flexWrap: 'wrap', gap: '4px 16px', paddingBlockStart: 8, fontSize: 12, color: 'var(--color-text-secondary)'}}>
        <span style={{display: 'inline-flex', alignItems: 'center', gap: 8}}>
          <span style={{width: 12, height: 12, background: NEUTRAL, display: 'inline-block'}} aria-hidden="true" />
          {beforeName}
        </span>
        <span style={{display: 'inline-flex', alignItems: 'center', gap: 8}}>
          <span style={{width: 12, height: 12, background: ACCENT, display: 'inline-block'}} aria-hidden="true" />
          {afterName}
        </span>
      </div>
    </div>
  );
}
