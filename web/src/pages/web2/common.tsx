import {useCallback, useEffect, useMemo, useState, type ReactNode} from 'react';
import {Download, FileSpreadsheet, FileText} from 'lucide-react';
import * as stylex from '@stylexjs/stylex';
import {Button} from '@astryxdesign/core/Button';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Table as AxTable, proportional} from '@astryxdesign/core/Table';
import type {TableColumn} from '@astryxdesign/core/Table';
import {colorVars, radiusVars, spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import type {Table} from '../../api/types';
import {errorMessage} from '../../api/client';
import {downloadFile, getDefaults, type SetupBody} from '../../api/web2';
import {Notice} from '../../components/Notice';
import {useAsync} from '../../hooks/useAsync';
import {useSetup} from '../../hooks/useSetup';
import {fmtCell} from '../../lib/format';
import {pickLevers} from '../../lib/levers';
import {nowrapStyle, ScrollTable} from '../../components/ScrollTable';

export const s = stylex.create({
  stack: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-4'], minWidth: 0},
  stackLg: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-6'], minWidth: 0},
  row: {display: 'flex', flexWrap: 'wrap', gap: spacingVars['--spacing-3'], alignItems: 'flex-end', minWidth: 0},
  rowCenter: {display: 'flex', flexWrap: 'wrap', gap: spacingVars['--spacing-3'], alignItems: 'center', minWidth: 0},
  panel: {
    display: 'flex',
    flexDirection: 'column',
    gap: spacingVars['--spacing-3'],
    padding: spacingVars['--spacing-4'],
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colorVars['--color-border'],
    borderRadius: radiusVars['--radius-container'],
    minWidth: 0,
  },
  grid2: {display: 'grid', gridTemplateColumns: {default: 'repeat(2, minmax(0, 1fr))', '@media (max-width: 640px)': 'minmax(0, 1fr)'}, gap: spacingVars['--spacing-3']},
  grid3: {display: 'grid', gridTemplateColumns: {default: 'repeat(3, minmax(0, 1fr))', '@media (max-width: 760px)': 'minmax(0, 1fr)'}, gap: spacingVars['--spacing-3']},
  scroll: {overflowX: 'auto', maxWidth: '100%'},
  list: {margin: 0, paddingInlineStart: spacingVars['--spacing-5'], display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-1']},
  prose: {maxWidth: '72ch', margin: 0, overflowWrap: 'anywhere'},
  tabPanel: {paddingBlockStart: spacingVars['--spacing-4']},
});

export function stride<T>(xs: T[], target: number): T[] {
  if (xs.length <= target) return xs;
  const step = Math.ceil(xs.length / target);
  const out = xs.filter((_, i) => i % step === 0);
  if ((xs.length - 1) % step !== 0) out.push(xs[xs.length - 1]!);
  return out;
}

export type ActiveSetup = {body: SetupBody; saved: boolean};

export function useActiveSetup() {
  const {setup} = useSetup();
  const fetchDefaults = useCallback(async (signal: AbortSignal) => (setup ? null : (await getDefaults(signal)).default), [setup]);
  const state = useAsync(fetchDefaults);
  const savedKey = setup ? JSON.stringify(setup) : '';
  const defaults = state.status === 'ready' ? state.data : null;
  const body = useMemo<SetupBody | null>(() => {
    if (setup) {
      return {
        capital: setup.capital,
        profile: setup.profile,
        risk_lambda: setup.riskLambda,
        w_max: setup.wMax,
        g_max: setup.gMax,
        holdings: Object.entries(setup.holdings),
        view_model: setup.viewModel,
        ...pickLevers(setup.levers),
      };
    }
    return defaults;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [savedKey, defaults]);
  return {body, saved: Boolean(setup), state};
}

export function SetupNote({saved}: {saved: boolean}) {
  if (saved) return null;
  return (
    <Notice
      tone="info"
      title="Đang dùng thiết lập mặc định"
      actions={<Button label="Mở trang Thiết lập" variant="secondary" size="sm" href="/thiet-lap" />}>
      Vốn 500 triệu đồng, hồ sơ Cân bằng, chưa có cổ phiếu đang giữ. Đổi ở trang Thiết lập rồi lưu để các số bên dưới tính theo danh mục của bạn.
    </Notice>
  );
}

export function SectionTitle({children, hint}: {children: ReactNode; hint?: string}) {
  return (
    <div {...stylex.props(s.stack)}>
      <Heading level={2}>{children}</Heading>
      {hint ? (
        <Text as="p" color="secondary" xstyle={s.prose}>
          {hint}
        </Text>
      ) : null}
    </div>
  );
}

export const Caption = ({children}: {children: ReactNode}) => (
  <Text as="p" color="secondary" size="sm" xstyle={s.prose}>
    {children}
  </Text>
);

type Row = Record<string, unknown>;

const NUMERIC_CELL = /^[+\-−]?[\d.,]+%?$|^–$|^NOT RUN$/;

const LABEL_MIN = 200;

export function NumTable({table: full, caption, emphasize}: {table: Table; caption: string; emphasize?: (row: unknown[]) => boolean}) {
  const {table, note} = useMemo(() => {
    const rep = full.columns.findIndex((_, i) => i > 0 && full.rows.length > 1 && typeof full.rows[0]![i] === 'string' && String(full.rows[0]![i]).length > 24 && full.rows.every((r) => r[i] === full.rows[0]![i]));
    if (rep < 0) return {table: full, note: null};
    const keep = full.columns.map((_, i) => i).filter((i) => i !== rep);
    return {table: {columns: keep.map((i) => full.columns[i]!), rows: full.rows.map((r) => keep.map((i) => r[i]))}, note: `${full.columns[rep]}: ${String(full.rows[0]![rep])}`};
  }, [full]);
  const {columns, data} = useMemo(() => {
    const cols: TableColumn<Row>[] = table.columns.map((name, i) => ({
      key: `c${i}`,
      header: name,
      ...(i === 0 ? {width: proportional(1.6, {minWidth: LABEL_MIN})} : {}),
      align: i > 0 && table.rows.every((r) => r[i] === null || typeof r[i] === 'number' || NUMERIC_CELL.test(String(r[i]))) ? 'end' : 'start',
      renderCell: (row: Row) => (
        <span style={{...nowrapStyle, fontVariantNumeric: 'tabular-nums', fontWeight: row.bold ? 600 : undefined}}>{fmtCell(row[`c${i}`])}</span>
      ),
    }));
    const rows: Row[] = table.rows.map((r, idx) => Object.fromEntries([['id', idx], ['bold', emphasize?.(r) ?? false], ...r.map((v, i) => [`c${i}`, v])]));
    return {columns: cols, data: rows};
  }, [table, emphasize]);
  return (
    <>
      <ScrollTable caption={caption}>
        <div style={{minWidth: LABEL_MIN + (table.columns.length - 1) * 104}}>
          <AxTable data={data} columns={columns} idKey="id" density="compact" />
        </div>
      </ScrollTable>
      {note ? <Caption>{note}.</Caption> : null}
    </>
  );
}

export function transpose(t: Table): Table {
  return {columns: ['', ...t.rows.map((r) => String(r[0]))], rows: t.columns.slice(1).map((c, j) => [c, ...t.rows.map((r) => r[j + 1])])};
}

export const dropRows = (t: Table, drop: string[]): Table => ({columns: t.columns, rows: t.rows.filter((r) => !drop.includes(String(r[0])))});

export function pickColumns(t: Table, keep: string[]): Table {
  const idx = t.columns.map((c, i) => (i === 0 || keep.includes(c) ? i : -1)).filter((i) => i >= 0);
  return {columns: idx.map((i) => t.columns[i]!), rows: t.rows.map((r) => idx.map((i) => r[i]))};
}

export const column = (t: Table, name: string): (number | null)[] => {
  const i = t.columns.indexOf(name);
  return t.rows.map((r) => (typeof r[i] === 'number' ? (r[i] as number) : null));
};

const KIND = {xlsx: {label: 'Excel', Icon: FileSpreadsheet}, pdf: {label: 'PDF', Icon: FileText}, csv: {label: 'CSV', Icon: Download}} as const;

export function DownloadRow({items}: {items: {kind: keyof typeof KIND; label: string; path: string; body?: unknown}[]}) {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const run = async (path: string, body: unknown) => {
    setBusy(path);
    setError(null);
    try {
      await downloadFile(path, body);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(null);
    }
  };
  return (
    <div {...stylex.props(s.stack)}>
      <div {...stylex.props(s.rowCenter)}>
        {items.map((it) => {
          const {Icon} = KIND[it.kind];
          return (
            <Button
              key={it.path}
              label={it.label}
              variant="secondary"
              icon={<Icon size={16} strokeWidth={1.5} aria-hidden="true" />}
              isLoading={busy === it.path}
              isDisabled={busy !== null && busy !== it.path}
              onClick={() => void run(it.path, it.body)}
            />
          );
        })}
      </div>
      {error ? (
        <Notice tone="bad" title="Không tải được file">
          {error}
        </Notice>
      ) : null}
    </div>
  );
}

export function Glossary({terms}: {terms: string[]}) {
  const fn = useCallback((signal: AbortSignal) => getDefaults(signal), []);
  const state = useAsync(fn);
  if (state.status !== 'ready') return null;
  const gl = state.data.glossary;
  return (
    <Collapsible trigger={<Text weight="medium">Thuật ngữ</Text>} defaultIsOpen={false}>
      <dl {...stylex.props(s.stack)} style={{margin: 0, paddingBlockStart: 8}}>
        {terms
          .filter((t) => gl[t])
          .map((t) => (
            <div key={t}>
              <dt>
                <Text weight="medium">{t}</Text>
              </dt>
              <dd style={{margin: 0}}>
                <Text color="secondary">{gl[t]}</Text>
              </dd>
            </div>
          ))}
      </dl>
    </Collapsible>
  );
}

type Live<T> = {data: T | undefined; error: string | undefined; loading: boolean};

export function useLive<T>(fn: (signal: AbortSignal) => Promise<T>): Live<T> {
  const [res, setRes] = useState<{fn: unknown; data?: T; error?: string} | null>(null);
  useEffect(() => {
    const ctl = new AbortController();
    fn(ctl.signal).then(
      (data) => setRes({fn, data}),
      (e: unknown) => {
        if (!ctl.signal.aborted) setRes((r) => ({fn, data: r?.data, error: errorMessage(e)}));
      },
    );
    return () => ctl.abort();
  }, [fn]);
  return {data: res?.data, error: res?.fn === fn ? res.error : undefined, loading: !res || res.fn !== fn};
}

export function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setV(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return v;
}
