import {Bar, BarChart, CartesianGrid, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import {ACCENT, GRID, TICK, tooltipProps} from './theme';

const NEG = 'var(--color-data-neutral)';

function ValueLabel({format, labelProps}: {format: (v: number) => string; labelProps: object}) {
  const {x, y, width, height, value} = labelProps as {x?: number | string; y?: number | string; width?: number | string; height?: number | string; value?: number | string};
  if (typeof value !== 'number') return null;
  const right = Math.max(Number(x), Number(x) + Number(width));
  return (
    <text x={right + 6} y={Number(y) + Number(height) / 2} dominantBaseline="central" fill="var(--color-text-primary)" fontSize={12}>
      {format(value)}
    </text>
  );
}

export function HBarChart({data, label, format}: {data: {name: string; value: number}[]; label: string; format: (v: number) => string}) {
  const height = Math.max(160, data.length * 36 + 32);
  const axisWidth = Math.min(168, Math.max(96, Math.max(...data.map((d) => d.name.length)) * 6.4));
  const hi = Math.max(0, ...data.map((d) => d.value));
  const lo = Math.min(0, ...data.map((d) => d.value));
  const pad = Math.max(hi - lo, 1e-9) * 0.25;
  return (
    <div role="img" aria-label={label} style={{width: '100%', height}}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{top: 4, right: 64, bottom: 0, left: 0}}>
          <CartesianGrid stroke={GRID} horizontal={false} />
          <XAxis type="number" domain={[lo < 0 ? lo - pad : 0, hi + pad]} tick={TICK} tickLine={false} axisLine={false} tickFormatter={format} hide />
          <YAxis type="category" dataKey="name" tick={TICK} tickLine={false} axisLine={false} width={axisWidth} interval={0} />
          <ReferenceLine x={0} stroke={GRID} />
          <Tooltip
            cursor={{fill: 'var(--color-background-muted)'}}
            formatter={(v) => (typeof v === 'number' ? format(v) : String(v))}
            {...tooltipProps}
          />
          <Bar dataKey="value" isAnimationActive={false} barSize={14}>
            {data.map((d) => (
              <Cell key={d.name} fill={d.value >= 0 ? ACCENT : NEG} />
            ))}
            <LabelList dataKey="value" content={(p) => <ValueLabel format={format} labelProps={p} />} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
