import {CartesianGrid, Legend, Line, LineChart as RLineChart, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import {ACCENT, GRID, MARGIN, NEUTRAL_LINE, TICK, tooltipFormatter, tooltipProps} from './theme';

type Point = Record<string, string | number | null>;


export function TwoLineChart({data, xKey, main, base, label, format, height = 320, legend = true}: {data: Point[]; xKey: string; main: {key: string; name: string}; base?: {key: string; name: string}; label: string; format?: (v: number) => string; height?: number; legend?: boolean}) {
  return (
    <div role="img" aria-label={label} style={{width: '100%', height}}>
      <ResponsiveContainer width="100%" height="100%">
        <RLineChart data={data} margin={MARGIN}>
          <CartesianGrid stroke={GRID} vertical={false} />
          <XAxis dataKey={xKey} tick={TICK} tickLine={false} axisLine={{stroke: GRID}} minTickGap={32} />
          <YAxis tick={TICK} tickLine={false} axisLine={false} width={64} tickFormatter={format} domain={['auto', 'auto']} />
          <Tooltip
            formatter={tooltipFormatter(format)}
            {...tooltipProps}
          />
          {legend ? <Legend iconType="plainline" wrapperStyle={{fontSize: 12, color: 'var(--color-text-secondary)'}} /> : null}
          {base ? <Line type="monotone" dataKey={base.key} name={base.name} stroke={NEUTRAL_LINE} strokeWidth={1.5} strokeDasharray="4 3" dot={false} isAnimationActive={false} /> : null}
          <Line type="monotone" dataKey={main.key} name={main.name} stroke={ACCENT} strokeWidth={2} dot={false} isAnimationActive={false} />
        </RLineChart>
      </ResponsiveContainer>
    </div>
  );
}
