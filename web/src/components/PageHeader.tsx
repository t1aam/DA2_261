import type {ReactNode} from 'react';
import * as stylex from '@stylexjs/stylex';
import {Heading, Text} from '@astryxdesign/core/Text';
import {spacingVars} from '@astryxdesign/core/theme/tokens.stylex';

const s = stylex.create({
  root: {
    display: 'flex',
    flexWrap: 'wrap',
    alignItems: 'flex-end',
    justifyContent: 'space-between',
    gap: spacingVars['--spacing-4'],
    paddingBlock: spacingVars['--spacing-6'],
  },
  text: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-1'], minWidth: 0, maxWidth: '72ch'},
});

export function PageHeader({title, lead, actions}: {title: string; lead?: string; actions?: ReactNode}) {
  return (
    <header {...stylex.props(s.root)}>
      <div {...stylex.props(s.text)}>
        <Heading level={1}>{title}</Heading>
        {lead ? (
          <Text as="p" color="secondary">
            {lead}
          </Text>
        ) : null}
      </div>
      {actions}
    </header>
  );
}
