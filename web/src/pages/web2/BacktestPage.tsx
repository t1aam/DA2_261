import {useCallback, useMemo, useState} from 'react';
import * as stylex from '@stylexjs/stylex';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {Selector} from '@astryxdesign/core/Selector';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {Button} from '@astryxdesign/core/Button';
import {getBacktestRun, getBacktestRuns, type BacktestRun} from '../../api/web2';
import {AreaSeriesChart} from '../../charts/AreaSeriesChart';
import {SeriesLinesChart} from '../../charts/SeriesLinesChart';
import {DataState} from '../../components/DataState';
import {KpiRow} from '../../components/KpiRow';
import {Notice} from '../../components/Notice';
import {PageHeader} from '../../components/PageHeader';
import {useAsync} from '../../hooks/useAsync';
import {useMode} from '../../hooks/useMode';
import {fmtDate, fmtNum, fmtPct} from '../../lib/format';
import {Caption, DownloadRow, Glossary, NumTable, s, SectionTitle, stride} from './common';

const LEAD = 'Mô phỏng quá khứ theo rổ VN30 từng thời kỳ, có tính phí giao dịch và thuế bán.';
const VN30 = 'VN30-Index';

export function BacktestPage() {
  const runsFn = useCallback((signal: AbortSignal) => getBacktestRuns(signal), []);
  const runs = useAsync(runsFn, (d) => d.runs === null);
  return (
    <>
      <PageHeader title="Backtest và đánh giá" lead={LEAD} />
      <DataState
        state={runs}
        empty={{
          title: 'Chưa có kết quả backtest',
          description: 'Cơ sở dữ liệu chưa có lần chạy backtest nào. Chạy `PYTHONPATH=. python scripts/run_backtest.py baseline` (job dài) rồi tải lại trang.',
          actions: <Button label="Tải lại trang" variant="secondary" onClick={runs.reload} />,
        }}>
        {(d) => <RunView runs={d.runs!} initial={d.default ?? 0} />}
      </DataState>
    </>
  );
}

function RunView({runs, initial}: {runs: {columns: string[]; rows: unknown[][]}; initial: number}) {
  const {expert} = useMode();
  const col = (name: string) => runs.columns.indexOf(name);
  const options = useMemo(
    () => runs.rows.map((r) => ({value: String(r[col('run_id')]), label: String(r[col(expert ? 'label_expert' : 'label_basic')]).replace(' · ', ', ')})),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [runs, expert],
  );
  const [runId, setRunId] = useState<string>(() => String(runs.rows[initial]?.[col('run_id')] ?? runs.rows[0]![col('run_id')]));
  const fn = useCallback((signal: AbortSignal) => getBacktestRun(runId, signal), [runId]);
  const run = useAsync(fn);
  return (
    <div {...stylex.props(s.stackLg)}>
      <div {...stylex.props(s.row)}>
        <Selector label="Lần chạy" options={options} value={runId} onChange={setRunId} width="min(100%, 480px)" />
      </div>
      {run.status === 'loading' ? <Skeleton height={420} aria-busy="true" aria-label="Đang tải kết quả backtest" /> : null}
      {run.status === 'error' ? (
        <Notice tone="bad" title="Không tải được lần chạy này" actions={<Button label="Thử lại" variant="secondary" size="sm" onClick={run.reload} />}>
          {run.error}
        </Notice>
      ) : null}
      {run.status === 'ready' ? <RunDetail key={run.data.run_id} run={run.data} /> : null}
    </div>
  );
}

function RunDetail({run}: {run: BacktestRun}) {
  const {expert} = useMode();
  const codes = run.strategies.map((x) => x.code);
  const [sel, setSel] = useState<string>(codes[0]!);
  const focus = codes.includes(sel) ? sel : codes[0]!;
  const nameOf = useCallback((code: string) => (expert ? code : (run.strategies.find((x) => x.code === code)?.label ?? code)), [expert, run.strategies]);
  const perf = run.performance[focus];

  const navData = useMemo(() => {
    if (!run.nav) return null;
    const {columns, rows} = run.nav;
    return stride(rows, 520).map((r) => Object.fromEntries(columns.map((c, i) => [c === 'date' ? 'date' : c, r[i] as string | number | null])));
  }, [run.nav]);
  const ddData = useMemo(() => {
    if (!run.drawdown) return null;
    const {columns, rows} = run.drawdown;
    return stride(rows, 520).map((r) => Object.fromEntries(columns.map((c, i) => [c, r[i] as string | number | null])));
  }, [run.drawdown]);

  const year = (v: string) => v.slice(0, 4);
  const hasVn30 = Boolean(run.nav?.columns.includes(VN30));

  return (
    <div {...stylex.props(s.stackLg)}>
      {expert ? (
        <Caption>
          Tạo lúc {run.created_at.slice(11, 16)} {fmtDate(run.created_at.slice(0, 10))}, git {run.git_commit}, seed {run.seed ?? '–'}, mô phỏng đến {run.end ?? '–'}. Jev: {run.jev_mode ?? '–'}. R và R_B4 là quyết định
          của hệ 14 luật; chỉ số chất lượng quyết định Jev (Brier, ECE, top-1) là NOT RUN khi Jev tắt.
        </Caption>
      ) : (
        <Caption>
          {run.end_fmt ? `Mô phỏng đến ${run.end_fmt}. ` : ''}
          {run.historical ? 'Rổ VN30 theo từng thời kỳ. ' : ''}Có tính phí giao dịch và thuế bán.
          {run.jev_mode === 'OFF' ? ' Backtest không dùng Jev: quyết định do hệ luật an toàn đưa ra.' : ''}
        </Caption>
      )}

      {codes.length > 1 && expert ? (
        <SegmentedControl label="Xem chiến lược" value={focus} onChange={setSel}>
          {codes.map((c) => (
            <SegmentedControlItem key={c} value={c} label={nameOf(c)} />
          ))}
        </SegmentedControl>
      ) : null}
      {codes.length > 1 && !expert ? (
        <Selector label="Xem chiến lược" options={codes.map((c) => ({value: c, label: nameOf(c)}))} value={focus} onChange={setSel} width="min(100%, 360px)" />
      ) : null}

      {perf ? (
        <KpiRow
          items={[
            {label: 'Lợi suất năm', value: perf.ann_return.fmt},
            {label: 'Sharpe', value: perf.sharpe.fmt},
            {label: 'Sụt giảm tối đa', value: perf.mdd.fmt},
            {label: 'NAV cuối', value: `${perf.final_nav.fmt} đ`},
          ]}
        />
      ) : null}

      {navData ? (
        <section {...stylex.props(s.stack)} aria-label="Giá trị danh mục so với VN30-Index">
          <Heading level={2}>Giá trị danh mục so với VN30-Index</Heading>
          <SeriesLinesChart
            data={navData}
            xKey="date"
            series={codes.map((c) => ({key: c, name: nameOf(c)}))}
            focus={focus}
            bench={hasVn30 ? {key: VN30, name: VN30} : undefined}
            label={`Đường giá trị tài sản quy về 100 của ${codes.length} chiến lược và ${VN30}; đang nhấn ${nameOf(focus)}`}
            format={(v) => fmtNum(v, 0)}
            xTick={year}
            xLabel={fmtDate}
          />
          <Caption>NAV quy về 100 tại ngày bắt đầu; đường VN30-Index là chỉ số giá, không gồm cổ tức.</Caption>
        </section>
      ) : (
        <Notice tone="warn" title="Không có chuỗi NAV">
          Run này có chỉ số nhưng không có chuỗi NAV, nên chưa vẽ được đường giá trị tài sản. Chọn lần chạy khác ở ô Lần chạy.
        </Notice>
      )}

      {ddData ? (
        <section {...stylex.props(s.stack)} aria-label="Mức sụt giảm từ đỉnh">
          <Heading level={2}>{expert ? 'Sụt giảm từ đỉnh' : `Mức sụt giảm từ đỉnh: ${nameOf(focus)}`}</Heading>
          <AreaSeriesChart data={ddData} xKey="date" yKey={focus} name={nameOf(focus)} label={`Mức sụt giảm từ đỉnh của ${nameOf(focus)}`} format={(v) => fmtPct(v, 0)} xTick={year} xLabel={fmtDate} />
        </section>
      ) : null}

      {expert ? (
        Object.entries(run.expert_tables).map(([title, tbl]) => (
          <section key={title} {...stylex.props(s.stack)}>
            <Heading level={2}>{title}</Heading>
            <NumTable table={tbl} caption={title} />
          </section>
        ))
      ) : (
        <section {...stylex.props(s.stack)}>
          <SectionTitle>So sánh các chiến lược</SectionTitle>
          <NumTable table={run.basic_table} caption="So sánh các chiến lược" />
        </section>
      )}

      {run.has_metrics_xlsx ? (
        <DownloadRow items={[{kind: 'xlsx', label: 'Tải metrics.xlsx', path: '/backtest/metrics.xlsx'}]} />
      ) : expert ? (
        <Caption>Chưa có reports/tables/metrics.xlsx. Tạo bằng `PYTHONPATH=. python -m app.backtest.report --group all`.</Caption>
      ) : null}

      {expert ? (
        <section {...stylex.props(s.stack)}>
          <Heading level={2}>Ghi chú khi đọc kết quả</Heading>
          <ul {...stylex.props(s.list)}>
            <li>
              <Text>A25: Sharpe tính với lãi suất phi rủi ro bằng 0 (chưa có chuỗi lợi suất TPCP 1 năm có nguồn).</Text>
            </li>
            <li>
              <Text>A31: quyết định dùng dữ liệu đến ngày t, lệnh khớp ở giá đóng cửa điều chỉnh phiên t+1.</Text>
            </li>
            <li>
              <Text>{run.universe_note}.</Text>
            </li>
            <li>
              <Text>A33: tracking error và IR so với VN30-Index giá thuần trong khi NAV có cổ tức tái đầu tư, nên IR thiên cao.</Text>
            </li>
          </ul>
        </section>
      ) : (
        <Collapsible trigger={<Text weight="medium">Lưu ý khi đọc kết quả</Text>}>
          <ul {...stylex.props(s.list)} style={{paddingBlockStart: 8}}>
            <li>
              <Text>Đây là mô phỏng trên dữ liệu quá khứ, không bảo đảm kết quả tương lai.</Text>
            </li>
            <li>
              <Text>Quyết định dùng dữ liệu đến hết ngày t, lệnh giả định khớp ở giá đóng cửa phiên kế tiếp.</Text>
            </li>
            <li>
              <Text>
                {run.historical
                  ? 'Rổ VN30 thay đổi theo từng kỳ như thực tế, nên kết quả không chỉ tính các mã còn trụ lại tới nay.'
                  : 'Rổ VN30 hiện tại được dùng cho cả kỳ nên kết quả có thể lạc quan hơn thực tế.'}
              </Text>
            </li>
            <li>
              <Text>Đường VN30-Index là chỉ số giá (không gồm cổ tức), còn NAV có cổ tức tái đầu tư.</Text>
            </li>
          </ul>
        </Collapsible>
      )}

      <Glossary terms={['Sharpe', 'MDD']} />
    </div>
  );
}
