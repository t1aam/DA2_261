import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {Download, RefreshCw} from 'lucide-react';
import * as stylex from '@stylexjs/stylex';
import {Button} from '@astryxdesign/core/Button';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {NumField} from '../../components/NumField';
import {Selector} from '@astryxdesign/core/Selector';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {Heading, Text} from '@astryxdesign/core/Text';
import {colorVars, spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {errorMessage} from '../../api/client';
import type {Table} from '../../api/types';
import {downloadMonitor, postMonitor, toSetupIn, type HistPoint, type IntradayRec, type MonitorBody, type MonitorSnapshot} from '../../api/web3';
import {TwoLineChart} from '../../charts/TwoLineChart';
import {DataTable} from '../../components/DataTable';
import {KpiRow} from '../../components/KpiRow';
import {Notice} from '../../components/Notice';
import {PageHeader} from '../../components/PageHeader';
import {useMode} from '../../hooks/useMode';
import {useSetup, type Setup} from '../../hooks/useSetup';
import {fmtDate, fmtNum, fmtPct} from '../../lib/format';
import {view} from './tables';
import {Wide} from './Wide';

const s = stylex.create({
  stack: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-8'], minWidth: 0},
  section: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-3'], minWidth: 0},
  form: {display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: spacingVars['--spacing-3'], alignItems: 'end'},
  row: {display: 'flex', flexWrap: 'wrap', gap: spacingVars['--spacing-2'], alignItems: 'center'},
  box: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-4'], padding: spacingVars['--spacing-4'], borderWidth: 1, borderStyle: 'solid', borderColor: colorVars['--color-border'], borderRadius: 12},
  list: {margin: 0, paddingLeft: spacingVars['--spacing-5']},
});

export const REC_RUN_KEY = 'dss.recRunId';
const readRunId = () => {
  try {
    return localStorage.getItem(REC_RUN_KEY);
  } catch {
    return null;
  }
};

const EVERY = [
  {value: '0', label: 'Tắt'},
  {value: '15', label: '15 giây'},
  {value: '30', label: '30 giây'},
  {value: '60', label: '60 giây'},
  {value: '300', label: '5 phút'},
];

type Params = {cost: Record<string, number>; loss: number; gain: number};
type Snap = {key: string; tick: number; data?: MonitorSnapshot; error?: string};

function useSnapshot(setup: Setup, p: Params, runId: string | null, tick: number) {
  const hist = useRef<{scope: string; points: HistPoint[]}>({scope: '', points: []});
  const [snap, setSnap] = useState<Snap | null>(null);
  const scope = JSON.stringify([setup, p.cost, runId]);
  const key = JSON.stringify([scope, p.loss, p.gain]);
  const bodyOf = useCallback((history: HistPoint[]): MonitorBody => ({setup: toSetupIn(setup), cost: p.cost, loss_pct: p.loss, gain_pct: p.gain, run_id: runId, history, live: true}), [setup, p.cost, p.loss, p.gain, runId]);
  useEffect(() => {
    const ctl = new AbortController();
    if (hist.current.scope !== scope) hist.current = {scope, points: []};
    postMonitor(bodyOf(hist.current.points), ctl.signal).then(
      (data) => {
        hist.current.points = data.history.slice(-500);
        setSnap({key, tick, data});
      },
      (e: unknown) => {
        if (!ctl.signal.aborted) setSnap({key, tick, error: errorMessage(e)});
      },
    );
    return () => ctl.abort();
  }, [bodyOf, scope, key, tick]);
  const fresh = snap?.key === key && snap.tick === tick;
  return {data: snap?.data, error: snap?.error, busy: !fresh, bodyOf, history: () => hist.current.points};
}

function CostForm({tickers, params, onApply}: {tickers: string[]; params: Params; onApply: (p: Params) => void}) {
  const [cost, setCost] = useState(params.cost);
  const [loss, setLoss] = useState(params.loss);
  const [gain, setGain] = useState(params.gain);
  return (
    <section {...stylex.props(s.section)} aria-label="Giá vốn và ngưỡng cảnh báo">
      <Heading level={2}>Giá vốn và ngưỡng cảnh báo</Heading>
      <Text color="secondary" as="p">
        Giá vốn không bắt buộc: nhập giá mua trung bình để so lãi/lỗ; để 0 thì so với giá đóng cửa của phiên dữ liệu gần nhất.
      </Text>
      <div {...stylex.props(s.form)}>
        {tickers.map((t) => (
          <NumField key={t} label={`Giá vốn ${t} (đồng/cổ phiếu)`} value={cost[t] ?? 0} min={0} step={100} onChange={(v) => setCost({...cost, [t]: v})} />
        ))}
        <NumField label="Ngưỡng cắt lỗ mỗi mã (%)" description="0 là tắt" value={loss} min={0} max={100} onChange={setLoss} />
        <NumField label="Ngưỡng chốt lời mỗi mã (%)" description="0 là tắt" value={gain} min={0} max={500} onChange={setGain} />
      </div>
      <div {...stylex.props(s.row)}>
        <Button label="Áp dụng" variant="primary" onClick={() => onApply({cost, loss, gain})} />
      </div>
    </section>
  );
}

const DRIFT_NAMES = {current: 'Hiện tại', target: 'Mục tiêu', drift: 'Lệch'};
const pct = (v: unknown) => (typeof v === 'number' ? fmtPct(v) : '–');

function positionsTable(d: MonitorSnapshot, expert: boolean): Table {
  const c = d.positions.columns;
  const col = (name: string) => c.indexOf(name);
  const basisAsOf = `đóng cửa ${fmtDate(d.as_of)}`;
  const names = ['Mã', 'Số cổ phiếu', 'Giá (đồng)', ...(expert ? ['Giá so sánh (đồng)'] : []), 'Giá trị (đồng)', 'Lãi/lỗ (đồng)', 'Lãi/lỗ (%)', ...(expert ? ['So với'] : [])];
  const rows = d.positions.rows.map((r) => [
    r[col('ticker')], r[col('shares')], r[col('price')], ...(expert ? [r[col('base')]] : []), r[col('value')], r[col('pnl')], r[col('pnl_pct')], ...(expert ? [r[col('from_cost')] ? 'giá vốn' : basisAsOf] : []),
  ]);
  return {columns: names, rows};
}

const JEV_VI = {
  OFF: 'tắt, dùng hệ luật',
  CALLED: 'đã gọi',
  REUSED: 'dùng lại câu trả lời trước (quyết định chưa đổi)',
  UNAVAILABLE: 'không khả dụng, dùng hệ luật',
  IDLE: 'không gọi (không có phương án để hỏi)',
} as const;

function IntradaySection({rec}: {rec: IntradayRec}) {
  const weights: Table = {columns: ['Mã', 'Hiện tại', 'Mục tiêu'], rows: (rec.weights ?? []).map((w) => [w.ticker, w.current, w.target])};
  const orders: Table = {columns: ['Mã', 'Lệnh', 'Số cổ phiếu', 'Giá trị (đồng)'], rows: (rec.orders ?? []).map((o) => [o.ticker, o.side === 'BUY' ? 'Mua' : 'Bán', o.shares, o.value])};
  return (
    <section {...stylex.props(s.section)} aria-label="Khuyến nghị trong phiên">
      <Heading level={2}>Khuyến nghị trong phiên (chỉ tham khảo)</Heading>
      {rec.error ? (
        <Notice tone="warn" title="Chưa tính được khuyến nghị trong phiên">
          {rec.error}
        </Notice>
      ) : (
        <>
          <Text as="p">
            Quyết định: phương án {rec.portfolio ?? 'không có'} (trạng thái {rec.status}, nguồn {rec.source}). Tính trong {fmtNum(rec.ms ?? 0, 0)} ms.
          </Text>
          <Text color="secondary" as="p">
            Jev: {rec.jev_status ? JEV_VI[rec.jev_status] : 'không rõ'} (chế độ {rec.jev_mode ?? 'OFF'})
            {rec.jev_ms != null ? `; độ trễ lần gọi gần nhất ${fmtNum(rec.jev_ms, 0)} ms.` : '.'}
          </Text>
          {weights.rows.length ? <DataTable table={weights} formatters={{'Hiện tại': pct, 'Mục tiêu': pct}} caption="Tỷ trọng hiện tại và mục tiêu trong phiên" /> : null}
          {orders.rows.length ? <DataTable table={orders} formatters={{'Giá trị (đồng)': (v) => (typeof v === 'number' ? fmtNum(v) : '–')}} caption="Lệnh đề xuất, lô 100" /> : <Text as="p">Không có lệnh đề xuất ở giá hiện tại.</Text>}
        </>
      )}
      <Text color="secondary">{rec.note}</Text>
    </section>
  );
}

function Body({setup}: {setup: Setup}) {
  const {expert} = useMode();
  const tickers = useMemo(() => Object.entries(setup.holdings).filter(([, n]) => n > 0).map(([t]) => t), [setup]);
  const [params, setParams] = useState<Params>({cost: {}, loss: 10, gain: 0});
  const [tick, setTick] = useState(0);
  const [every, setEvery] = useState<string | null>(null);
  const [exportErr, setExportErr] = useState<string | null>(null);
  const [exporting, setExporting] = useState<string | null>(null);
  const runId = readRunId();
  const {data, error, busy, bodyOf, history} = useSnapshot(setup, params, runId, tick);
  const seconds = Number(every ?? (data?.is_live ? '60' : '0'));
  useEffect(() => {
    if (!seconds) return;
    const id = setInterval(() => setTick((t) => t + 1), seconds * 1000);
    return () => clearInterval(id);
  }, [seconds]);

  const exportFile = async (kind: 'xlsx' | 'csv') => {
    setExportErr(null);
    setExporting(kind);
    try {
      await downloadMonitor(kind, bodyOf(history()));
    } catch (e) {
      setExportErr(errorMessage(e));
    } finally {
      setExporting(null);
    }
  };

  const curve = useMemo(() => {
    const t = data?.curve60;
    if (!t) return null;
    return t.rows.map((r) => ({date: fmtDate(String(r[0])).slice(0, 5), a: r[1] as number | null, b: (r[2] ?? null) as number | null}));
  }, [data?.curve60]);
  const intraday = useMemo(() => data?.history_chart?.rows.map((r) => ({time: String(r[0]).slice(11, 16), nav: r[1] as number})) ?? null, [data?.history_chart]);

  return (
    <div {...stylex.props(s.stack)}>
      <CostForm tickers={tickers} params={params} onApply={setParams} />

      {error && !data ? (
        <Notice tone="bad" title="Không tải được dữ liệu theo dõi" actions={<Button label="Thử lại" variant="secondary" size="sm" onClick={() => setTick((t) => t + 1)} />}>
          {error}
        </Notice>
      ) : null}
      {!data && !error ? <Skeleton height={160} aria-busy="true" aria-label="Đang tải dữ liệu theo dõi" /> : null}

      {data ? (
        <>
          {error ? (
            <Notice tone="warn" title="Lần làm mới gần nhất bị lỗi, đang hiện dữ liệu trước đó">
              {error}
            </Notice>
          ) : null}
          {data.warning ? <Notice tone="warn" title={data.warning} /> : null}
          <section {...stylex.props(s.section)} aria-label="Giá trị danh mục" aria-busy={busy}>
            <div {...stylex.props(s.row)}>
              <Selector label="Tự làm mới" size="sm" options={EVERY} value={String(seconds)} onChange={setEvery} width={160} />
              <Button label="Làm mới giá" variant="secondary" size="sm" icon={<RefreshCw size={16} strokeWidth={1.5} aria-hidden="true" />} onClick={() => setTick((t) => t + 1)} isDisabled={busy} />
            </div>
            <Text color="secondary" as="p">
              {data.is_live ? `Nguồn giá: ${data.source}. Thời điểm dữ liệu: ${data.when_fmt}.` : `Nguồn giá: ${data.source}. Ngày dữ liệu: ${data.when_fmt}.`}
            </Text>
            <KpiRow
              items={[
                {
                  label: 'Giá trị danh mục',
                  value: `${fmtNum(data.nav)} đồng`,
                  ...(data.delta !== null && Math.abs(data.delta) >= 0.5 ? {delta: `${fmtNum(data.delta)} đồng`, vs: 'lần trước', tone: data.delta > 0 ? ('up' as const) : ('down' as const)} : {}),
                },
                {label: 'Lãi/lỗ tổng', value: `${fmtNum(data.pnl)} đồng`},
                {label: 'Tiền mặt', value: `${fmtNum(data.cash)} đồng`},
              ]}
            />
            <Text as="p">{data.vn30_text}.</Text>
          </section>

          {curve && curve.length >= 2 ? (
            <section {...stylex.props(s.section)} aria-label="Giá trị danh mục 60 phiên gần nhất">
              <Heading level={2}>Giá trị danh mục đang giữ 60 phiên gần nhất</Heading>
              <TwoLineChart data={curve} xKey="date" main={{key: 'a', name: 'Danh mục đang giữ'}} base={curve.every((p) => p.b !== null) ? {key: 'b', name: 'VN30-Index'} : undefined} label="Thay đổi giá trị danh mục đang giữ so với đầu kỳ, 60 phiên gần nhất" format={(v) => fmtPct(v)} />
              <Text color="secondary">Giữ nguyên số cổ phiếu hiện tại suốt 60 phiên, theo giá đóng cửa (không phải lịch sử giao dịch thật).</Text>
            </section>
          ) : null}

          <section {...stylex.props(s.section)} aria-label="Giá trị danh mục trong phiên">
            <Heading level={2}>Giá trị danh mục trong phiên</Heading>
            {intraday ? <TwoLineChart data={intraday} xKey="time" main={{key: 'nav', name: 'Giá trị danh mục'}} legend={false} label="Giá trị danh mục theo từng lần lấy giá trong phiên (đồng)" format={(v) => fmtNum(v)} height={200} /> : null}
            <Text color="secondary">{data.history_note}</Text>
          </section>

          <section {...stylex.props(s.section)} aria-label="Lãi lỗ theo mã">
            <Heading level={2}>Lãi/lỗ theo mã</Heading>
            <Wide min={expert ? 900 : 560}><DataTable table={positionsTable(data, expert)} formatters={{'Lãi/lỗ (%)': pct}} caption="Lãi lỗ theo mã" /></Wide>
          </section>

          {data.intraday ? <IntradaySection rec={data.intraday} /> : null}

          <section {...stylex.props(s.section)} aria-label="Dự báo B4 trong phiên">
            <Heading level={2}>Dự báo B4 cập nhật trong phiên</Heading>
            <Notice tone="info" title="Chưa có ở bản React">
              Mục này cần huấn luyện Hypernetwork-LSTM (khoảng 15 giây) nên API chưa cung cấp. Dùng trang Theo dõi danh mục của bản Streamlit để xem dự báo trong phiên.
            </Notice>
          </section>

          <section {...stylex.props(s.section)} aria-label="Tỷ trọng so với khuyến nghị">
            <Heading level={2}>Tỷ trọng so với khuyến nghị</Heading>
            {data.drift ? (
              <DataTable table={view(data.drift, DRIFT_NAMES)} formatters={{'Hiện tại': pct, 'Mục tiêu': pct, Lệch: pct}} caption="Tỷ trọng hiện tại và mục tiêu" />
            ) : (
              <Text as="p">Chưa có khuyến nghị còn hiệu lực cho thiết lập này. Chạy Khuyến nghị ở trang Khuyến nghị để có tỷ trọng mục tiêu.</Text>
            )}
            <Notice tone={data.light === 'Xanh' ? 'ok' : data.light === 'Đỏ' ? 'bad' : 'warn'} title={data.light_text}>
              {data.alerts.length ? (
                <ul {...stylex.props(s.list)}>
                  {data.alerts.map((a) => (
                    <li key={a.message}>{a.message}</li>
                  ))}
                </ul>
              ) : null}
            </Notice>
            <Text color="secondary">
              {expert ? `Ngưỡng lệch ${fmtPct(data.drift_threshold, 0)} (giả định A66), trần mỗi mã ${fmtPct(data.w_max)} và mỗi ngành ${fmtPct(data.g_max)} lấy từ Thiết lập. ` : ''}
              Trang này chỉ đọc dữ liệu, không đặt lệnh.
            </Text>
          </section>

          <section {...stylex.props(s.section)} aria-label="Xuất dữ liệu">
            <div {...stylex.props(s.row)}>
              <Button label="Tải Excel theo dõi" variant="secondary" icon={<Download size={16} strokeWidth={1.5} aria-hidden="true" />} onClick={() => void exportFile('xlsx')} isDisabled={exporting !== null} />
              <Button label="Tải CSV vị thế" variant="secondary" icon={<Download size={16} strokeWidth={1.5} aria-hidden="true" />} onClick={() => void exportFile('csv')} isDisabled={exporting !== null} />
            </div>
            {exportErr ? (
              <Notice tone="bad" title="Không xuất được file">
                {exportErr}
              </Notice>
            ) : null}
          </section>
        </>
      ) : null}
    </div>
  );
}

export function MonitorPage() {
  const {setup} = useSetup();
  const has = setup !== null && Object.values(setup.holdings).some((n) => n > 0);
  return (
    <>
      <PageHeader title="Theo dõi danh mục" lead="So sánh danh mục bạn đang giữ với khuyến nghị gần nhất và theo dõi mức lệch." />
      {has ? (
        <Body setup={setup} />
      ) : (
        <EmptyState
          title="Chưa có danh mục để theo dõi"
          description="Nhập mã và số cổ phiếu ở trang Thiết lập, bấm Lưu thiết lập rồi quay lại trang này."
          actions={<Button label="Mở trang Thiết lập" variant="secondary" href="/thiet-lap" />}
        />
      )}
    </>
  );
}
