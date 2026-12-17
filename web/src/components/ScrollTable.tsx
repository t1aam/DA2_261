import {useEffect, useRef, useState, type ReactNode} from 'react';
import * as stylex from '@stylexjs/stylex';
import {Text} from '@astryxdesign/core/Text';
import {spacingVars} from '@astryxdesign/core/theme/tokens.stylex';

const s = stylex.create({
  root: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-1'], minWidth: 0, maxWidth: '100%'},
  scroll: {overflowX: 'auto', maxWidth: '100%'},
});

export function ScrollTable({caption, children}: {caption?: string; children: ReactNode}) {
  const ref = useRef<HTMLDivElement>(null);
  const [overflow, setOverflow] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const check = () => setOverflow(el.scrollWidth > el.clientWidth + 1);
    check();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(check);
    ro.observe(el);
    if (el.firstElementChild) ro.observe(el.firstElementChild);
    return () => ro.disconnect();
  }, []);
  return (
    <div {...stylex.props(s.root)}>
      <div ref={ref} {...stylex.props(s.scroll)} role="region" aria-label={caption} tabIndex={0}>
        {children}
      </div>
      {overflow ? (
        <Text color="secondary" size="sm">
          Kéo ngang để xem thêm cột.
        </Text>
      ) : null}
    </div>
  );
}

export const nowrapStyle = {whiteSpace: 'nowrap'} as const;
