import type {ReactNode} from 'react';
import * as stylex from '@stylexjs/stylex';
import {Button} from '@astryxdesign/core/Button';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import type {AsyncState} from '../hooks/useAsync';
import {Notice} from './Notice';

const s = stylex.create({
  retry: {alignSelf: 'flex-start'},
});

export function DataState<T>({state, empty, children}: {state: AsyncState<T>; empty: {title: string; description: string; actions?: ReactNode}; children: (data: T) => ReactNode}) {
  if (state.status === 'loading') return <Skeleton height={160} aria-busy="true" aria-label="Đang tải dữ liệu" />;
  if (state.status === 'error') {
    return (
      <Notice tone="bad" title="Không tải được dữ liệu" actions={
        <div {...stylex.props(s.retry)}>
          <Button label="Thử lại" variant="secondary" size="sm" onClick={state.reload} />
        </div>
      }>
        {state.error}
      </Notice>
    );
  }
  if (state.status === 'empty') return <EmptyState title={empty.title} description={empty.description} actions={empty.actions} />;
  return <>{children(state.data)}</>;
}
