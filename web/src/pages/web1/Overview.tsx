import {useCallback, useMemo, useState} from 'react';
import * as stylex from '@stylexjs/stylex';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {Text} from '@astryxdesign/core/Text';
import {spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {PageHeader} from '../../components/PageHeader';
import {KpiRow} from '../../components/KpiRow';
import {DataTable} from '../../components/DataTable';
import {Notice} from '../../components/Notice';
import {TwoLineChart} from '../../charts/TwoLineChart';
import {HBarChart} from '../../charts/HBarChart';
import {useAsync} from '../../hooks/useAsync';
import {useMode} from '../../hooks/useMode';
import {fmtDate, fmtNum} from '../../lib/format';
import {PERIODS, getOverview, type NamedValue, type Overview, type Period} from '../../api/web1';
import {Glossary, Load, PageSkeleton, Section, Stack} from './shared';
import {NAV} from '../../nav';

const s = stylex.create({
  two: {
    display: 'grid',
    gridTemplateColumns: {default: 'minmax(0, 3fr) minmax(0, 2fr)', '@media (max-width: 900px)': 'minmax(0, 1fr)'},
    gap: spacingVars['--spacing-8'],
    alignItems: 'start',
  },
  col: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-6'], minWidth: 0},
});

const NAV_ITEM = NAV[0]!.items[0]!;

function Movers({title, rows}: {title: string; rows: NamedValue[]}) {
  return (
    <Section title={title}>
      <DataTable caption={title} table={{columns: ['Mã', 'Lợi suất'], rows: rows.map((r) => [r.name, r.fmt])}} />
    </Section>
  );
}

function Content({ov, expert}: {ov: Overview; expert: boolean}) {
  const st = ov.status;
  const chart = useMemo(
    () => ov.index_chart.rows.map((r) => ({date: fmtDate(String(r[0])), 'VN30-Index': r[1] as number | null, VNINDEX: r[2] as number | null})),
    [ov.index_chart],
  );
  const flags = st.flag_counts.rows.map((r) => `${String(r[0])} ${fmtNum(Number(r[1]))} dòng`);
  const helps = ov.kpis.filter((k) => k.help);
  return (
    <Stack>
      {st.lag > 1 ? (
        <Notice tone="warn" title="Dữ liệu chưa mới">
          Dữ liệu mới nhất ngày {st.latest_fmt}, chậm {st.lag} phiên: khuyến nghị sẽ tạm khoá cho tới khi cập nhật.
          {expert ? ' Hệ luật R01; cập nhật bằng `python -m app.data.jobs run_daily`.' : ''}
        </Notice>
      ) : (
        <Text color="secondary" as="p">
          Dữ liệu cập nhật đến phiên {st.latest_fmt}, {st.n_latest} mã có giá, kỳ {ov.period_label.toLowerCase()} {ov.period_start_fmt} – {ov.period_end_fmt}
        </Text>
      )}
      {expert ? (
        <Text color="secondary" as="p">
          {flags.length ? `Cờ chất lượng: ${flags.join('; ')}. Chi tiết ở trang Dữ liệu và mô hình.` : 'Cờ chất lượng: không có dòng nào bị gắn cờ.'}
        </Text>
      ) : null}

      <KpiRow items={ov.kpis.map((k) => ({label: k.label, value: k.value}))} />
      {helps.length ? (
        <Collapsible defaultIsOpen={false} trigger={<Text weight="medium">Cách tính các chỉ số</Text>}>
          <ul>
            {helps.map((k) => (
              <li key={k.label}>
                <Text color="secondary">
                  {k.label}: {k.help}
                </Text>
              </li>
            ))}
          </ul>
        </Collapsible>
      ) : null}

      {expert ? <DataTable caption="Lợi suất và biến động thực hiện" table={ov.expert_table} /> : null}

      <Section title="Diễn biến chỉ số">
        <Text color="secondary">Quy về 100 đầu đoạn. Đường đứt là VNINDEX để so sánh.</Text>
        <TwoLineChart
          data={chart}
          xKey="date"
          main={{key: 'VN30-Index', name: 'VN30-Index'}}
          base={{key: 'VNINDEX', name: 'VNINDEX'}}
          label="Diễn biến VN30-Index và VNINDEX, quy về 100 đầu đoạn"
          format={(v) => fmtNum(v, 0)}
          height={360}
        />
      </Section>

      <div {...stylex.props(s.two)}>
        <Section title="Lợi suất theo ngành (trung bình các mã)">
          {ov.sector_return.length ? (
            <HBarChart data={ov.sector_return.map((r) => ({name: r.name, value: r.value ?? 0}))} label="Lợi suất theo ngành, trung bình các mã" format={(v) => `${v >= 0 ? '+' : ''}${fmtNum(v * 100, 2)}%`} />
          ) : (
            <Text color="secondary">Chưa có số liệu theo ngành cho kỳ này.</Text>
          )}
        </Section>
        <div {...stylex.props(s.col)}>
          <Movers title="Tăng mạnh nhất" rows={ov.top_gain} />
          <Movers title="Giảm mạnh nhất" rows={ov.top_loss} />
        </div>
      </div>
    </Stack>
  );
}

export function OverviewPage() {
  const {expert} = useMode();
  const [period, setPeriod] = useState<Period>('M');
  const fetcher = useCallback((signal: AbortSignal) => getOverview(period, signal), [period]);
  const state = useAsync(fetcher, (d) => d.index_chart.rows.length === 0);
  return (
    <>
      <PageHeader
        title="Tổng quan thị trường VN30"
        lead="Diễn biến rổ VN30 và VNINDEX theo kỳ bạn chọn."
        actions={
          <SegmentedControl label="Kỳ" value={period} onChange={(v) => setPeriod(v as Period)} size="sm">
            {(Object.keys(PERIODS) as Period[]).map((p) => (
              <SegmentedControlItem key={p} value={p} label={PERIODS[p]} />
            ))}
          </SegmentedControl>
        }
      />
      <Load state={state} skeleton={<PageSkeleton blocks={2} />} empty={NAV_ITEM.empty}>
        {(ov) => (
          <>
            <Content ov={ov} expert={expert} />
            <Glossary terms={['β (beta)']} />
          </>
        )}
      </Load>
    </>
  );
}
