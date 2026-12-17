import type {Table} from '../../api/types';

export function view(t: Table, names: Record<string, string> = {}, drop: string[] = []): Table {
  const keep = t.columns.map((c, i) => (i === 0 && c === '') || drop.includes(c) ? -1 : i).filter((i) => i >= 0);
  return {columns: keep.map((i) => names[t.columns[i]!] ?? t.columns[i]!), rows: t.rows.map((r) => keep.map((i) => r[i]))};
}

export const where = (t: Table, col: string, value: unknown): Table => {
  const i = t.columns.indexOf(col);
  return {columns: t.columns, rows: t.rows.filter((r) => r[i] === value)};
};

export const fmtWhen = (v: unknown) => {
  if (typeof v !== 'string') return '–';
  const d = new Date(v);
  if (Number.isNaN(d.getTime())) return v;
  return new Intl.DateTimeFormat('vi-VN', {hour: '2-digit', minute: '2-digit', day: '2-digit', month: '2-digit', year: 'numeric', hour12: false}).format(d);
};
