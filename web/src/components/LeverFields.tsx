import * as stylex from '@stylexjs/stylex';
import {RotateCcw} from 'lucide-react';
import {Button} from '@astryxdesign/core/Button';
import {spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {NumField} from './NumField';
import {fmtNum} from '../lib/format';
import {LEVER_KEYS, LEVER_TEXT, type LeverKey, type LeverRanges, type LeverValues} from '../lib/levers';

const s = stylex.create({
  box: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-4'], paddingBlock: spacingVars['--spacing-3']},
  grid: {display: 'grid', gridTemplateColumns: {default: 'repeat(2, minmax(0, 1fr))', '@media (max-width: 700px)': 'minmax(0, 1fr)'}, gap: spacingVars['--spacing-4']},
});

export const fmtLever = (k: LeverKey, v: number | 'auto') => (v === 'auto' ? 'tự động' : k === 'tau' ? fmtNum(v, 3) : `${fmtNum(v * 100, k === 'fee_rate' ? 2 : k === 'reject_cost' ? 0 : 1)}%`);

type Props = {
  values: Record<LeverKey, number | null>;
  defaults: LeverValues;
  ranges: LeverRanges;
  expert: boolean;
  onChange: (k: LeverKey, v: number | null) => void;
  onReset: () => void;
  errors?: Record<string, string[]>;
};

export function LeverFields({values, defaults, ranges, expert, onChange, onReset, errors}: Props) {
  return (
    <div {...stylex.props(s.box)}>
      <div {...stylex.props(s.grid)}>
        {LEVER_KEYS.map((k) => {
          const t = LEVER_TEXT[k];
          const msg = errors?.[k]?.join(' ');
          return (
            <NumField
              key={k}
              label={expert ? t.expert : t.plain}
              description={`${t.help}${k === 'tau' ? '' : ' Nhập tỷ lệ (0,08 = 8%).'}${defaults[k] === 'auto' ? ' Để trống = tự động.' : ''}${expert ? '' : ` Mặc định ${fmtLever(k, defaults[k])}.`}`}
              value={values[k]}
              onChange={(v) => onChange(k, v)}
              min={ranges[k].min}
              max={ranges[k].max}
              step={t.step}
              status={msg ? {type: 'error', message: msg} : undefined}
            />
          );
        })}
      </div>
      <div>
        <Button label="Về mặc định" variant="secondary" size="sm" icon={<RotateCcw size={16} strokeWidth={1.5} />} onClick={onReset} />
      </div>
    </div>
  );
}
