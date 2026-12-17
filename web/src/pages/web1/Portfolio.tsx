import {useCallback, useMemo} from 'react';
import {Text} from '@astryxdesign/core/Text';
import {PageHeader} from '../../components/PageHeader';
import {DataTable} from '../../components/DataTable';
import {Notice} from '../../components/Notice';
import {FrontierChart} from '../../charts/FrontierChart';
import {useAsync} from '../../hooks/useAsync';
import {useMode} from '../../hooks/useMode';
import {fmtPct} from '../../lib/format';
import {getCandidates, type Candidates} from '../../api/web1';
import {Glossary, Load, PageSkeleton, Section, SetupNote, Stack, useEffectiveSetup} from './shared';
import {NAV} from '../../nav';

const NAV_ITEM = NAV[1]!.items[1]!;

function weightTable(c: Candidates, expert: boolean) {
  const t = c.weights;
  const columns = t.columns.map((n, i) => (i === 0 ? 'Mã' : expert ? n : (c.labels[n] ?? n)));
  const formatters: Record<string, (v: unknown) => string> = {};
  columns.forEach((n, i) => {
    if (i > 0) formatters[n] = (v) => (typeof v === 'number' ? fmtPct(v, 2) : '–');
  });
  return {table: {columns, rows: t.rows}, formatters};
}

function Frontier({c}: {c: Candidates}) {
  const f = c.frontier;
  const data = useMemo(() => {
    if (!f) return null;
    const pt = (r: unknown[]) => ({vol: r[1] as number, ret: r[2] as number});
    return {curve: f.curve.rows.map(pt), corners: f.corners.rows.map(pt), points: Object.entries(f.points).map(([name, p]) => ({name, ...p}))};
  }, [f]);
  if (c.frontier_error) return <Notice tone="bad" title="Không dựng được biên hiệu quả">{c.frontier_error}</Notice>;
  if (!data) return null;
  return (
    <>
      <FrontierChart {...data} format={(v) => fmtPct(v, 1)} />
      <Text color="secondary" as="p">
        Biên chỉ ràng buộc w_max (không có trần ngành g_max), nên các phương án có trần ngành có thể nằm bên trong biên. Lợi suất và độ lệch chuẩn theo kỳ giữ H phiên.
      </Text>
    </>
  );
}

function Content({c, expert}: {c: Candidates; expert: boolean}) {
  const bad = c.violating;
  const w = useMemo(() => weightTable(c, expert), [c, expert]);
  return (
    <Stack>
      {expert ? (
        <Text color="secondary" as="p">
          Ngày dữ liệu {c.as_of_fmt}, hồ sơ {c.profile}, w_max {fmtPct(c.w_max, 0)}, g_max {fmtPct(c.g_max, 0)}. {c.view_note}
        </Text>
      ) : (
        <>
          <Text color="secondary" as="p">
            Dữ liệu phiên {c.as_of_fmt}, hồ sơ {c.profile}, tối đa {fmtPct(c.w_max, 0)} mỗi mã, {fmtPct(c.g_max, 0)} mỗi ngành
          </Text>
          {!c.has_view ? <Text color="secondary" as="p">Chưa có nhận định của mô hình dự báo nên lợi suất kỳ vọng lấy theo mức cân bằng thị trường (π).</Text> : null}
        </>
      )}

      {expert ? (
        <>
          <Section title="Biên hiệu quả">
            <Frontier c={c} />
          </Section>
          <Section title="Chỉ số và kết quả luật cứng">
            <DataTable caption="Chỉ số và kết quả luật cứng của từng phương án" table={c.table_expert} />
            {bad.length ? (
              <>
                <Text as="p">Phương án vi phạm luật cứng: {bad.join(', ')}. Chi tiết:</Text>
                <DataTable
                  caption="Chi tiết vi phạm luật cứng"
                  table={{columns: ['Luật', 'Phương án', 'Nội dung'], rows: c.violations.map((v) => [v.rule, v.candidate, v.message])}}
                />
              </>
            ) : null}
            <Text color="secondary" as="p">Phương án không qua luật cứng không được chọn làm quyết định.</Text>
          </Section>
        </>
      ) : (
        <Section title="So sánh nhanh">
          <Text as="p">
            Hệ thống dựng sẵn các phương án từ an toàn đến mạo hiểm; khuyến nghị chỉ chọn trong các phương án đạt điều kiện an toàn.{' '}
            {bad.length ? `Không đạt: ${bad.map((x) => c.labels[x] ?? x).join(', ')}.` : 'Hiện mọi phương án đều đạt.'}
          </Text>
          <DataTable caption="So sánh nhanh các phương án" table={c.table_basic} />
        </Section>
      )}

      <Section title="Tỷ trọng theo mã">
        <DataTable caption="Tỷ trọng theo mã của từng phương án" table={w.table} formatters={w.formatters} />
        <Text color="secondary" as="p">
          Chỉ hiện mã có tỷ trọng từ 0,5% ở ít nhất một phương án. {expert ? 'HOLD' : 'Giữ nguyên'} là danh mục đang giữ (phần còn lại là tiền mặt).
        </Text>
      </Section>
    </Stack>
  );
}

export function PortfolioPage() {
  const {expert} = useMode();
  const {state: eff} = useEffectiveSetup();
  const ready = eff.status === 'ready' ? eff.data : null;
  const key = ready ? JSON.stringify(ready.setup) : '';
  const fetcher = useCallback(
    (signal: AbortSignal) => {
      if (!key) return Promise.resolve(null);
      return getCandidates(JSON.parse(key), expert, signal);
    },
    [key, expert],
  );
  const state = useAsync(fetcher);
  const merged = eff.status !== 'ready' ? eff : state;
  return (
    <>
      <PageHeader title="Phương án danh mục" lead={NAV_ITEM.lead} />
      {ready ? <SetupNote saved={ready.saved} /> : null}
      <Load state={merged} skeleton={<PageSkeleton kpis={0} blocks={2} />} empty={NAV_ITEM.empty}>
        {(c) =>
          c ? (
            <>
              <Content c={c as Candidates} expert={expert} />
              <Glossary terms={['Luật cứng', 'λ']} />
            </>
          ) : null
        }
      </Load>
    </>
  );
}
