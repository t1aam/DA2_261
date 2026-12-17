import {ArrowDown, ArrowUp, Info, Minus} from 'lucide-react';
import * as stylex from '@stylexjs/stylex';
import {Tooltip} from '@astryxdesign/core/Tooltip';
import {Text} from '@astryxdesign/core/Text';
import {colorVars, radiusVars, spacingVars} from '@astryxdesign/core/theme/tokens.stylex';

export type Kpi = {
  label: string;
  value: string;
  delta?: string;
  vs?: string;
  tone?: 'up' | 'down' | 'flat';
  help?: string;
};

const s = stylex.create({
  root: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
    gap: 1,
    margin: 0,
    backgroundColor: colorVars['--color-border'],
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colorVars['--color-border'],
    borderRadius: radiusVars['--radius-container'],
    overflow: 'hidden',
  },
  cell: {
    display: 'flex',
    flexDirection: 'column',
    gap: spacingVars['--spacing-1'],
    padding: spacingVars['--spacing-4'],
    backgroundColor: colorVars['--color-background-surface'],
    minWidth: 0,
  },
  value: {fontSize: 24, fontWeight: 600, lineHeight: 1.2, fontVariantNumeric: 'tabular-nums', overflowWrap: 'anywhere', margin: 0},
  label: {display: 'flex', alignItems: 'center', gap: spacingVars['--spacing-1']},
  helpBtn: {display: 'inline-flex', padding: 0, border: 'none', background: 'none', color: colorVars['--color-text-secondary'], cursor: 'help'},
  delta: {margin: 0, display: 'flex', alignItems: 'center', gap: spacingVars['--spacing-1']},
  up: {color: colorVars['--color-text-success']},
  down: {color: colorVars['--color-text-error']},
  flat: {color: colorVars['--color-text-secondary']},
});

const TONE_ICON = {up: ArrowUp, down: ArrowDown, flat: Minus};

export function KpiRow({items}: {items: Kpi[]}) {
  return (
    <dl {...stylex.props(s.root)}>
      {items.map((k) => {
        const tone = k.tone ?? 'flat';
        const Icon = TONE_ICON[tone];
        return (
          <div key={k.label} {...stylex.props(s.cell)}>
            <dt {...stylex.props(s.label)}>
              <Text color="secondary">{k.label}</Text>
              {k.help ? (
                <Tooltip content={k.help} placement="above">
                  <button type="button" aria-label={`Giải thích: ${k.label}. ${k.help}`} {...stylex.props(s.helpBtn)}>
                    <Info size={14} strokeWidth={1.5} aria-hidden="true" />
                  </button>
                </Tooltip>
              ) : null}
            </dt>
            <dd {...stylex.props(s.value)}>{k.value}</dd>
            {k.delta && k.vs ? (
              <dd {...stylex.props(s.delta, s[tone])}>
                <Icon size={16} strokeWidth={1.5} aria-hidden="true" />
                <Text color="inherit" hasTabularNumbers>
                  {k.delta} so với {k.vs}
                </Text>
              </dd>
            ) : null}
          </div>
        );
      })}
    </dl>
  );
}
