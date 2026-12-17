import {CartesianGrid, ComposedChart, LabelList, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis} from 'recharts';
import {ACCENT, GRID, TICK, tooltipProps} from './theme';

export type FrontierPoint = {vol: number; ret: number};

const NEUTRAL = 'var(--color-data-neutral)';

function PointLabel(props: object) {
  const {x, y, value, index} = props as {x?: number | string; y?: number | string; value?: number | string; index?: number};
  const below = (index ?? 0) % 2 === 0;
  return (
    <text x={Number(x) + (below ? 8 : -8)} y={Number(y) + (below ? 16 : -8)} textAnchor={below ? 'start' : 'end'} fill="var(--color-text-primary)" fontSize={12}>
      {value}
    </text>
  );
}

export function FrontierChart({curve, corners, points, format, height = 380}: {curve: FrontierPoint[]; corners: FrontierPoint[]; points: {name: string; vol: number; ret: number}[]; format: (v: number) => string; height?: number}) {
  return (
    <div>
      <ul aria-hidden="true" style={{display: 'flex', flexWrap: 'wrap', gap: '4px 16px', margin: 0, padding: 0, listStyle: 'none', fontSize: 12, color: 'var(--color-text-secondary)'}}>
        <li>
          <span style={{color: ACCENT}}>&#9472;</span> Biên hiệu quả
        </li>
        <li>
          <span style={{color: NEUTRAL}}>&#9671;</span> Danh mục góc
        </li>
        <li>
          <span style={{color: ACCENT}}>&#9679;</span> Phương án
        </li>
      </ul>
      <div role="img" aria-label="Biên hiệu quả: độ lệch chuẩn và lợi suất kỳ vọng của đường biên và từng phương án" style={{width: '100%', height}}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart margin={{top: 16, right: 24, bottom: 16, left: 0}}>
            <CartesianGrid stroke={GRID} />
            <XAxis type="number" dataKey="vol" name="Độ lệch chuẩn" tick={TICK} tickLine={false} axisLine={{stroke: GRID}} tickFormatter={format} domain={['auto', 'auto']} label={{value: 'Độ lệch chuẩn', position: 'insideBottom', offset: -8, style: {fill: 'var(--color-text-secondary)', fontSize: 12}}} />
            <YAxis type="number" dataKey="ret" name="Lợi suất kỳ vọng" tick={TICK} tickLine={false} axisLine={false} width={56} tickFormatter={format} domain={['auto', 'auto']} />
            <Tooltip
              cursor={false}
              formatter={(v) => (typeof v === 'number' ? format(v) : String(v))}
              {...tooltipProps}
            />
            <Line name="Biên hiệu quả" data={curve} dataKey="ret" stroke={ACCENT} strokeWidth={2} dot={false} isAnimationActive={false} legendType="plainline" />
            <Scatter name="Danh mục góc" data={corners} fill="none" stroke={NEUTRAL} shape="diamond" isAnimationActive={false} />
            <Scatter name="Phương án" data={points} fill={ACCENT} shape="circle" isAnimationActive={false}>
              <LabelList dataKey="name" content={PointLabel} />
            </Scatter>
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
