import {useMemo} from 'react';
import {Table} from '@astryxdesign/core/Table';
import type {TableColumn} from '@astryxdesign/core/Table';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import type {Table as ApiTable} from '../api/types';
import {fmtCell} from '../lib/format';
import {nowrapStyle, ScrollTable} from './ScrollTable';

type Row = Record<string, unknown>;

const NUMERIC_TEXT = /^[-+−]?\d[\d.,]*%?$|^–$/;
const isNum = (v: unknown) => v === null || v === undefined || typeof v === 'number' || (typeof v === 'string' && NUMERIC_TEXT.test(v));

export function DataTable({table, formatters, caption}: {table: ApiTable; formatters?: Record<string, (v: unknown) => string>; caption?: string}) {
  const {columns, data} = useMemo(() => {
    const cols: TableColumn<Row>[] = table.columns.map((name, i) => {
      const numeric = i > 0 && table.rows.length > 0 && table.rows.every((r) => isNum(r[i]));
      const fmt = formatters?.[name] ?? fmtCell;
      return {
        key: `c${i}`,
        header: name,
        align: numeric ? 'end' : 'start',
        ...(!numeric ? {width: {type: 'proportional' as const, value: 1, minWidth: i === 0 ? 128 : 160}} : {}),
        renderCell: (row: Row) => (numeric ? <span style={nowrapStyle}>{fmt(row[`c${i}`])}</span> : fmt(row[`c${i}`])),
      };
    });
    const rows: Row[] = table.rows.map((r, idx) => Object.fromEntries([['id', idx], ...r.map((v, i) => [`c${i}`, v])]));
    return {columns: cols, data: rows};
  }, [table, formatters]);

  return (
    <ScrollTable caption={caption}>
      <Table
        data={data}
        columns={columns}
        idKey="id"
        density="compact"
        emptyState={<EmptyState title="Chưa có dòng nào" description="Bảng này chưa có dữ liệu cho thiết lập hiện tại." isCompact />}
      />
    </ScrollTable>
  );
}
