import {Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import {ACCENT, GRID, MARGIN, TICK, tooltipFormatter, tooltipProps} from './theme';

type Point = Record<string, string | number | null>;


export function AreaSeriesChart({data, xKey, yKey, name, label, format, xTick, xLabel, height = 200}: {data: Point[]; xKey: string; yKey: string; name: string; label: string; format?: (v: number) => string; xTick?: (v: string) => string; xLabel?: (v: string) => string; height?: number}) {
  const ticks = xTick ? data.filter((p, i) => i === 0 || xTick(String(p[xKey])) !== xTick(String(data[i - 1]![xKey]))).map((p) => p[xKey] as string) : undefined;
  return (
    <div role="img" aria-label={label} style={{width: '100%', height}}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={MARGIN}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey={xKey} tick={TICK} tickLine={false} axisLine={{stroke: GRID}} minTickGap={48} tickFormatter={xTick} ticks={ticks} />
          <YAxis tick={TICK} tickLine={false} axisLine={false} width={56} tickFormatter={format} domain={['auto', 0]} />
          <Tooltip
            formatter={tooltipFormatter(format)}
            {...tooltipProps}
            labelFormatter={xLabel ? (v) => xLabel(String(v)) : undefined}
            labelStyle={{color: 'var(--color-text-secondary)'}}
            itemStyle={{color: 'var(--color-text-primary)'}}
          />
          <Area type="monotone" dataKey={yKey} name={name} stroke={ACCENT} strokeWidth={1.5} fill={ACCENT} fillOpacity={0.1} dot={false} isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
