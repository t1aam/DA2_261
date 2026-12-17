import type {ReactNode} from 'react';
import {CircleCheck, Info, OctagonAlert, TriangleAlert} from 'lucide-react';
import * as stylex from '@stylexjs/stylex';
import {Text} from '@astryxdesign/core/Text';
import {colorVars, radiusVars, spacingVars} from '@astryxdesign/core/theme/tokens.stylex';

export type NoticeTone = 'ok' | 'info' | 'warn' | 'bad';

const s = stylex.create({
  root: {
    display: 'flex',
    gap: spacingVars['--spacing-3'],
    alignItems: 'flex-start',
    padding: spacingVars['--spacing-3'],
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colorVars['--color-border'],
    borderRadius: radiusVars['--radius-container'],
    minWidth: 0,
  },
  body: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-1'], minWidth: 0, overflowWrap: 'anywhere'},
  icon: {flexShrink: 0, marginTop: 2},
  ok: {backgroundColor: colorVars['--color-success-muted'], color: colorVars['--color-text-success']},
  info: {backgroundColor: colorVars['--color-info-muted'], color: colorVars['--color-text-info']},
  warn: {backgroundColor: colorVars['--color-warning-muted'], color: colorVars['--color-text-warning']},
  bad: {backgroundColor: colorVars['--color-error-muted'], color: colorVars['--color-text-error']},
});

const ICONS = {ok: CircleCheck, info: Info, warn: TriangleAlert, bad: OctagonAlert};

export function Notice({tone, title, children, actions}: {tone: NoticeTone; title: string; children?: ReactNode; actions?: ReactNode}) {
  const Icon = ICONS[tone];
  return (
    <div role={tone === 'bad' || tone === 'warn' ? 'alert' : 'status'} {...stylex.props(s.root, s[tone])}>
      <Icon size={16} strokeWidth={1.5} aria-hidden="true" {...stylex.props(s.icon)} />
      <div {...stylex.props(s.body)}>
        <Text weight="medium" color="inherit">
          {title}
        </Text>
        {children ? (
          <Text as="div" color="primary">
            {children}
          </Text>
        ) : null}
        {actions}
      </div>
    </div>
  );
}
