import {useCallback, type ReactNode} from 'react';
import * as stylex from '@stylexjs/stylex';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {Button} from '@astryxdesign/core/Button';
import {colorVars, spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {DataState} from '../../components/DataState';
import {Notice} from '../../components/Notice';
import {useAsync, type AsyncState} from '../../hooks/useAsync';
import {useSetup, type Setup} from '../../hooks/useSetup';
import {pickLevers} from '../../lib/levers';
import {getDefaults, type Defaults, type SetupDto} from '../../api/web1';

const s = stylex.create({
  section: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-3'], paddingBlockEnd: spacingVars['--spacing-8'], minWidth: 0},
  stack: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-6'], minWidth: 0},
  after: {marginBlockStart: spacingVars['--spacing-6']},
  dl: {margin: 0, display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-3'], paddingBlock: spacingVars['--spacing-3']},
  term: {margin: 0, fontWeight: 600},
  desc: {margin: 0, color: colorVars['--color-text-secondary']},
  skeletonRow: {display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: spacingVars['--spacing-3']},
});

export function Section({title, children}: {title: string; children: ReactNode}) {
  return (
    <section {...stylex.props(s.section)}>
      <Heading level={2}>{title}</Heading>
      {children}
    </section>
  );
}

export function Stack({children}: {children: ReactNode}) {
  return <div {...stylex.props(s.stack)}>{children}</div>;
}

export function Glossary({terms}: {terms: string[]}) {
  const fetchDefaults = useCallback((signal: AbortSignal) => getDefaults(signal), []);
  const state = useAsync(fetchDefaults);
  if (state.status !== 'ready') return null;
  const all = state.data.glossary;
  return (
    <Collapsible defaultIsOpen={false} xstyle={s.after} trigger={<Text weight="medium">Thuật ngữ</Text>}>
      <dl {...stylex.props(s.dl)}>
        {terms.map((t) => (
          <div key={t}>
            <dt {...stylex.props(s.term)}>{t}</dt>
            <dd {...stylex.props(s.desc)}>{all[t]}</dd>
          </div>
        ))}
      </dl>
    </Collapsible>
  );
}

export function PageSkeleton({kpis = 4, blocks = 1}: {kpis?: number; blocks?: number}) {
  return (
    <div {...stylex.props(s.stack)} aria-busy="true" aria-label="Đang tải dữ liệu">
      {kpis > 0 ? (
        <div {...stylex.props(s.skeletonRow)}>
          {Array.from({length: kpis}, (_, i) => (
            <Skeleton key={i} height={88} />
          ))}
        </div>
      ) : null}
      {Array.from({length: blocks}, (_, i) => (
        <Skeleton key={i} height={320} />
      ))}
    </div>
  );
}

export function Load<T>({state, skeleton, empty, children}: {state: AsyncState<T>; skeleton: ReactNode; empty: {title: string; description: string}; children: (d: T) => ReactNode}) {
  if (state.status === 'loading') return <>{skeleton}</>;
  return (
    <DataState state={state} empty={empty}>
      {children}
    </DataState>
  );
}

export const setupToDto = (u: Setup): SetupDto => ({
  capital: u.capital,
  profile: u.profile,
  risk_lambda: u.riskLambda,
  w_max: u.wMax,
  g_max: u.gMax,
  holdings: Object.entries(u.holdings),
  view_model: u.viewModel,
  ...pickLevers(u.levers),
});

export const dtoToSetup = (d: SetupDto): Setup => ({
  capital: d.capital,
  profile: d.profile,
  riskLambda: d.risk_lambda,
  wMax: d.w_max,
  gMax: d.g_max,
  holdings: Object.fromEntries(d.holdings),
  viewModel: d.view_model,
  levers: pickLevers(d),
});

export function useEffectiveSetup(): {state: AsyncState<{defaults: Defaults; setup: SetupDto; saved: boolean}>} {
  const {setup} = useSetup();
  const fetchDefaults = useCallback((signal: AbortSignal) => getDefaults(signal), []);
  const raw = useAsync(fetchDefaults);
  if (raw.status !== 'ready') return {state: raw as AsyncState<never>};
  const d = raw.data;
  return {state: {status: 'ready', reload: raw.reload, data: {defaults: d, setup: setup ? setupToDto(setup) : d.default, saved: setup !== null}}};
}

export function SetupNote({saved}: {saved: boolean}) {
  if (saved) return null;
  return (
    <Notice
      tone="info"
      title="Đang dùng thiết lập mặc định"
      actions={
        <div>
          <Button label="Đổi ở trang Thiết lập" variant="secondary" size="sm" href="/thiet-lap" />
        </div>
      }>
      Vốn mặc định, hồ sơ Cân bằng, chưa có cổ phiếu đang giữ.
    </Notice>
  );
}
