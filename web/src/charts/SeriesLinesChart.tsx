import {CartesianGrid, Line, LineChart as RLineChart, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import {ACCENT, GRID, MARGIN, TICK, tooltipFormatter, tooltipProps} from './theme';

type Point = Record<string, string | number | null>;

const NEUTRAL = [
  {stroke: 'var(--color-border-control)', dash: undefined},
  {stroke: 'var(--color-text-disabled)', dash: '6 3'},
  {stroke: 'var(--color-text-secondary)', dash: '2 3'},
];

export type SeriesDef = {key: string; name: string};

export function LegendSwatch({stroke, dash, name}: {stroke: string; dash?: string; name: string}) {
  return (
    <span style={{display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 12, color: 'var(--color-text-secondary)'}}>
      <svg width="24" height="8" aria-hidden="true">
        <line x1="0" y1="4" x2="24" y2="4" stroke={stroke} strokeWidth="2" strokeDasharray={dash} />
      </svg>
      {name}
    </span>
  );
}

export function SeriesLinesChart({data, xKey, series, focus, bench, label, format, xTick, xLabel, height = 380}: {data: Point[]; xKey: string; series: SeriesDef[]; focus: string; bench?: SeriesDef; label: string; format?: (v: number) => string; xTick?: (v: string) => string; xLabel?: (v: string) => string; height?: number}) {
  const others = series.filter((x) => x.key !== focus);
  const main = series.find((x) => x.key === focus);
  const ticks = xTick ? data.filter((p, i) => i === 0 || xTick(String(p[xKey])) !== xTick(String(data[i - 1]![xKey]))).map((p) => p[xKey] as string) : undefined;
  return (
    <div>
      <div role="img" aria-label={label} style={{width: '100%', height}}>
        <ResponsiveContainer width="100%" height="100%">
          <RLineChart data={data} margin={MARGIN}>
            <CartesianGrid stroke={GRID} vertical={false} />
            <XAxis dataKey={xKey} tick={TICK} tickLine={false} axisLine={{stroke: GRID}} minTickGap={48} tickFormatter={xTick} ticks={ticks} />
            <YAxis tick={TICK} tickLine={false} axisLine={false} width={56} tickFormatter={format} domain={['auto', 'auto']} />
            <Tooltip
              formatter={tooltipFormatter(format)}
              {...tooltipProps}
              labelFormatter={xLabel ? (v) => xLabel(String(v)) : undefined}
              labelStyle={{color: 'var(--color-text-secondary)'}}
              itemStyle={{color: 'var(--color-text-primary)'}}
            />
            {others.map((x, i) => (
              <Line key={x.key} type="monotone" dataKey={x.key} name={x.name} stroke={NEUTRAL[i % NEUTRAL.length]!.stroke} strokeDasharray={NEUTRAL[i % NEUTRAL.length]!.dash} strokeWidth={1.25} dot={false} isAnimationActive={false} />
            ))}
            {bench ? <Line type="monotone" dataKey={bench.key} name={bench.name} stroke="var(--color-text-primary)" strokeDasharray="4 3" strokeWidth={1.5} dot={false} isAnimationActive={false} /> : null}
            {main ? <Line type="monotone" dataKey={main.key} name={main.name} stroke={ACCENT} strokeWidth={2.5} dot={false} isAnimationActive={false} /> : null}
          </RLineChart>
        </ResponsiveContainer>
      </div>
      <div style={{display: 'flex', flexWrap: 'wrap', gap: '4px 16px', paddingBlockStart: 8}}>
        {main ? <LegendSwatch stroke={ACCENT} name={main.name} /> : null}
        {bench ? <LegendSwatch stroke="var(--color-text-primary)" dash="4 3" name={bench.name} /> : null}
        {others.length ? <LegendSwatch stroke="var(--color-border-control)" name={`Các chiến lược khác (${others.length}): rê chuột vào đường để xem từng giá trị`} /> : null}
      </div>
    </div>
  );
}
