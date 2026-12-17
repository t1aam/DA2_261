import {useCallback, useEffect, useMemo, useState} from 'react';
import {Check, CircleCheck, Info, Play, TriangleAlert, X} from 'lucide-react';
import * as stylex from '@stylexjs/stylex';
import {Button} from '@astryxdesign/core/Button';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {Text} from '@astryxdesign/core/Text';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {colorVars, radiusVars, spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {askJev, getRec, jevStatus, previewRec, runRec, setApproval, type Approval, type JevAnswer, type RecResult, type SetupBody} from '../../api/web2';
import {ApiError, errorMessage} from '../../api/client';
import {HBarChart} from '../../charts/HBarChart';
import {WeightCompareChart} from '../../charts/WeightCompareChart';
import {KpiRow} from '../../components/KpiRow';
import {Notice} from '../../components/Notice';
import {OrderTicketList, type Order} from '../../components/OrderTicket';
import {PageHeader} from '../../components/PageHeader';
import {useAsync} from '../../hooks/useAsync';
import {useMode} from '../../hooks/useMode';
import {fmtDate, fmtNum, fmtPct} from '../../lib/format';
import {Caption, DownloadRow, Glossary, NumTable, s, SectionTitle, SetupNote, useActiveSetup} from './common';

const REC_RUN_KEY = 'dss.recRunId';
const LEAD = 'Tỷ trọng hiện tại, tỷ trọng mục tiêu và danh sách lệnh mua bán kèm lý do và luật đã kiểm tra.';

const d = stylex.create({
  decision: {
    display: 'flex',
    flexDirection: 'column',
    gap: spacingVars['--spacing-2'],
    padding: spacingVars['--spacing-6'],
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colorVars['--color-border'],
    borderRadius: radiusVars['--radius-container'],
    minWidth: 0,
  },
  head: {display: 'flex', alignItems: 'center', gap: spacingVars['--spacing-2']},
  value: {fontSize: 32, lineHeight: 1.2, fontWeight: 600, margin: 0, overflowWrap: 'anywhere'},
  ok: {color: colorVars['--color-text-success']},
  info: {color: colorVars['--color-text-info']},
  warn: {color: colorVars['--color-text-warning']},
  bad: {color: colorVars['--color-text-error']},
  actions: {display: 'flex', flexWrap: 'wrap', gap: spacingVars['--spacing-3']},
});

const TONE_ICON = {ok: CircleCheck, info: Info, warn: TriangleAlert, bad: TriangleAlert} as const;
const stamp = (iso: string) => `${iso.slice(11, 19)} ${fmtDate(iso.slice(0, 10))}`;

export function RecommendationPage() {
  const {body, saved, state} = useActiveSetup();
  return (
    <>
      <PageHeader title="Khuyến nghị" lead={LEAD} />
      <div {...stylex.props(s.stackLg)}>
        <SetupNote saved={saved} />
        {state.status === 'error' ? (
          <Notice tone="bad" title="Không tải được thiết lập mặc định" actions={<Button label="Thử lại" variant="secondary" size="sm" onClick={state.reload} />}>
            {state.error}
          </Notice>
        ) : body ? (
          <Flow body={body} />
        ) : (
          <Skeleton height={320} aria-busy="true" aria-label="Đang tải thiết lập" />
        )}
      </div>
    </>
  );
}

function Flow({body}: {body: SetupBody}) {
  const {expert} = useMode();
  const key = useMemo(() => JSON.stringify(body), [body]);
  const previewFn = useCallback((signal: AbortSignal) => previewRec(body, signal), [body]);
  const preview = useAsync(previewFn);
  const [run, setRun] = useState<{key: string; rec: RecResult} | null>(null);
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [recalled, setRecalled] = useState<RecResult | null>(null);
  useEffect(() => {
    let id: string | null;
    try {
      id = localStorage.getItem(REC_RUN_KEY);
    } catch {
      return;
    }
    if (!id) return;
    const ctl = new AbortController();
    getRec(id, ctl.signal).then(setRecalled, (e: unknown) => {
      if (e instanceof ApiError && e.status === 404) {
        try {
          localStorage.removeItem(REC_RUN_KEY);
        } catch {
          // bộ nhớ trình duyệt bị chặn
        }
      }
    });
    return () => ctl.abort();
  }, []);

  const current = run && run.key === key ? run.rec : null;
  const stale = run !== null && run.key !== key;

  const onRun = async () => {
    setRunning(true);
    setRunError(null);
    try {
      const rec = await runRec(body);
      setRun({key, rec});
      if (rec.run_id) {
        try {
          localStorage.setItem(REC_RUN_KEY, rec.run_id);
        } catch {
          // bộ nhớ trình duyệt bị chặn: trang Theo dõi sẽ không thấy lần chạy này
        }
      }
    } catch (e) {
      setRun(null);
      setRunError(errorMessage(e));
    } finally {
      setRunning(false);
    }
  };

  const shown = current ?? (run === null ? recalled : null) ?? (preview.status === 'ready' ? preview.data : null);
  const showingRecalled = shown !== null && shown === recalled;

  return (
    <div {...stylex.props(s.stackLg)}>
      {expert ? (
        <>
          <Notice tone="info" title="Trạng thái Jev: tắt (chế độ OFF)">
            Quyết định do hệ luật đưa ra, chưa gọi Jev; trạng thái Judge hiển thị là OFF.
          </Notice>
          {shown ? <Caption>{shown.view_note}</Caption> : null}
        </>
      ) : (
        <>
          <Notice tone="info" title="Khuyến nghị do hệ luật an toàn đưa ra">
            Từ các phương án đã kiểm tra; trợ lý Jev đang tắt.
          </Notice>
          {shown && !shown.has_view ? <Caption>Chưa có nhận định của mô hình dự báo nên lợi suất kỳ vọng lấy theo mức cân bằng thị trường (π).</Caption> : null}
        </>
      )}

      {shown?.levers?.length ? (
        <Collapsible trigger={<Text weight="medium">Tham số đang dùng</Text>}>
          <NumTable
            caption="Tham số điều chỉnh đang dùng cho khuyến nghị này"
            table={{columns: ['Tham số', 'Giá trị', 'Nguồn'], rows: shown.levers.map((l) => [l.label, l.value_fmt, l.custom ? 'Đã chỉnh' : 'Mặc định'])}}
          />
        </Collapsible>
      ) : null}

      <div {...stylex.props(s.rowCenter)}>
        <Button
          label="Chạy khuyến nghị"
          variant="primary"
          icon={<Play size={16} strokeWidth={1.5} aria-hidden="true" />}
          isLoading={running}
          onClick={() => void onRun()}
        />
        {current ? null : <Text color="secondary">Bấm để tính và lưu lần chạy; chỉ khi đó mới xuất file và phê duyệt được.</Text>}
      </div>

      {showingRecalled ? (
        <Notice tone="info" title="Khuyến nghị đã chạy gần nhất">
          Đây là lần chạy {recalled?.run_id}, còn lưu trong bộ nhớ của máy chủ. Nếu đã đổi thiết lập thì bấm Chạy khuyến nghị để tính lại.
        </Notice>
      ) : null}
      {stale ? (
        <Notice tone="warn" title="Khuyến nghị cũ đã bị huỷ">
          Thiết lập đã đổi so với lần chạy trước nên không thể phê duyệt khuyến nghị đó. Bấm Chạy khuyến nghị để tính lại.
        </Notice>
      ) : null}
      {runError ? (
        <Notice tone="bad" title="Không tính được khuyến nghị">
          {runError}
        </Notice>
      ) : null}

      {!shown && preview.status === 'loading' ? <Skeleton height={320} aria-busy="true" aria-label="Đang tính khuyến nghị" /> : null}
      {preview.status === 'error' && !shown ? (
        <Notice tone="bad" title="Không tính được khuyến nghị" actions={<Button label="Thử lại" variant="secondary" size="sm" onClick={preview.reload} />}>
          {preview.error}
        </Notice>
      ) : null}
      {shown ? <Result rec={shown} setup={body} /> : null}
    </div>
  );
}

function Result({rec, setup}: {rec: RecResult; setup: SetupBody}) {
  const {expert} = useMode();
  const [approval, setApprovalState] = useState<{runId: string; value: Approval} | null>(null);
  const [apprBusy, setApprBusy] = useState<'APPROVE' | 'SKIP' | null>(null);
  const [apprError, setApprError] = useState<string | null>(null);
  const persisted = rec.persisted && rec.run_id !== null;
  const cur = approval && approval.runId === rec.run_id ? approval.value : rec.approval;

  const onApprove = async (decision: 'APPROVE' | 'SKIP') => {
    if (!rec.run_id) return;
    setApprBusy(decision);
    setApprError(null);
    try {
      const r = await setApproval(rec.run_id, decision);
      setApprovalState({runId: rec.run_id, value: r.approval});
    } catch (e) {
      setApprError(errorMessage(e));
    } finally {
      setApprBusy(null);
    }
  };

  const orders = useMemo<Order[]>(() => {
    const sorted = [...rec.orders].sort((a, b) => (a.side === b.side ? 0 : a.side === 'SELL' ? -1 : 1));
    return sorted.map((o) => ({side: o.side_vi, symbol: o.ticker, lots: o.shares / rec.lot}));
  }, [rec]);
  const buy = rec.orders.filter((o) => o.side === 'BUY').reduce((a, o) => a + o.est_value, 0);
  const sell = rec.orders.filter((o) => o.side === 'SELL').reduce((a, o) => a + o.est_value, 0);

  return (
    <div {...stylex.props(s.stackLg)}>
      {!persisted ? (
        <Notice tone="info" title="Bản xem trước, chưa lưu">
          Đây là kết quả tính ngay theo thiết lập hiện tại. Bấm Chạy khuyến nghị để lưu lần chạy trước khi xuất file hoặc phê duyệt.
        </Notice>
      ) : expert ? (
        <Caption>
          Lần chạy {rec.run_id}, tính trong {fmtNum(rec.seconds, 2)} giây.
        </Caption>
      ) : null}

      <Decision rec={rec} />

      {!expert && rec.kpis ? (
        <div {...stylex.props(s.stack)}>
          <KpiRow items={rec.kpis.map((k) => ({label: k.label, value: k.value, help: k.help}))} />
          {rec.light ? <Caption>{rec.light.text}. Khoảng 1 trong 20 kỳ {rec.horizon} phiên có thể lỗ nhiều hơn mức VaR (ước theo phân phối chuẩn).</Caption> : null}
        </div>
      ) : null}

      <Weights rec={rec} />
      <NewsAlerts rec={rec} />

      <section {...stylex.props(s.stack)} aria-label="Lệnh">
        <SectionTitle>{expert ? `Lệnh lô ${rec.lot}` : 'Lệnh cần đặt'}</SectionTitle>
        {orders.length ? (
          <>
            <OrderTicketList orders={orders} label="Danh sách lệnh khuyến nghị" />
            <Caption>
              Giá trị ước tính: mua {fmtNum(buy)} đ, bán {fmtNum(sell)} đ. Lô {rec.lot} cổ phiếu, lệnh bán đứng trước lệnh mua. Tiền và cổ phiếu về tài khoản sau T+2.
            </Caption>
            <Collapsible trigger={<Text weight="medium">Giá trị ước tính từng lệnh</Text>} defaultIsOpen={expert}>
              <div style={{paddingBlockStart: 8}}>
                <NumTable
                  caption="Giá trị ước tính từng lệnh"
                  table={{
                    columns: ['Mã', 'Chiều', 'Số cổ phiếu', 'Giá trị ước tính (đồng)'],
                    rows: rec.orders.map((o) => [o.ticker, o.side_vi, o.shares_fmt, o.value_fmt]),
                  }}
                />
              </div>
            </Collapsible>
          </>
        ) : (
          <Text>Không có lệnh nào cần đặt.</Text>
        )}
        {rec.adjust_notes.length && expert ? <Caption>Điều chỉnh lệnh: {rec.adjust_notes.join('; ')}</Caption> : null}
        {rec.adjust_notes.length && !expert ? (
          <Caption>Một số lệnh đã được làm tròn hoặc điều chỉnh để đúng lô {rec.lot} cổ phiếu và số tiền hiện có; xem chi tiết ở chế độ Chuyên gia.</Caption>
        ) : null}
      </section>

      <section {...stylex.props(s.stack)} aria-label="Diễn giải">
        <SectionTitle>Diễn giải</SectionTitle>
        <Text as="p" xstyle={s.prose}>
          {expert ? rec.explain : rec.explain_plain}
        </Text>
        {expert ? (
          <>
            <Caption>Diễn giải sinh từ mẫu văn bản và số liệu của lần chạy này, không dùng mô hình ngôn ngữ (A21). Ngưỡng đèn rủi ro và VaR theo giả định A56.</Caption>
            <NumTable caption="Kết luận của Judge" table={{columns: ['', 'Giá trị'], rows: rec.judge_table.map((r) => [r.label, r.value])}} />
          </>
        ) : null}
      </section>

      <section {...stylex.props(s.stack)} aria-label="Cảnh báo">
        {expert ? (
          <>
            <SectionTitle>Cảnh báo</SectionTitle>
            {rec.warnings.length ? (
              <NumTable caption="Cảnh báo mềm theo luật" table={{columns: ['Luật', 'Phương án', 'Nội dung'], rows: rec.warnings.map((w) => [w.rule, w.candidate, w.message])}} />
            ) : (
              <Text>Không có cảnh báo mềm.</Text>
            )}
          </>
        ) : rec.warnings.length ? (
          <Caption>Có {rec.warnings.length} cảnh báo nhẹ (không chặn quyết định); xem chi tiết ở chế độ Chuyên gia.</Caption>
        ) : null}
      </section>

      <section {...stylex.props(s.stack)} aria-label="Xuất báo cáo">
        <SectionTitle>Xuất báo cáo</SectionTitle>
        {persisted ? (
          <>
            <DownloadRow
              items={[
                {kind: 'xlsx', label: 'Tải Excel', path: `/recommendation/${rec.run_id}/export/xlsx`},
                {kind: 'pdf', label: 'Tải PDF', path: `/recommendation/${rec.run_id}/export/pdf`},
                {kind: 'csv', label: 'Tải CSV lệnh', path: `/recommendation/${rec.run_id}/export/csv`},
              ]}
            />
            <Caption>Excel gồm Tóm tắt (kèm lợi suất kỳ vọng, độ lệch chuẩn, VaR 95%), Danh mục, Lệnh, Luật và Phân bổ theo ngành.</Caption>
          </>
        ) : (
          <Caption>Bấm Chạy khuyến nghị ở trên để lưu lần chạy; sau đó tải được Excel, PDF và CSV lệnh.</Caption>
        )}
      </section>

      <section {...stylex.props(s.stack)} aria-label="Phê duyệt">
        <SectionTitle>Phê duyệt</SectionTitle>
        {cur ? (
          <Notice tone="ok" title={`Đã ghi ${cur.decision === 'APPROVE' ? 'Phê duyệt' : 'Bỏ qua'} lúc ${stamp(cur.approved_at)}`} />
        ) : null}
        <div {...stylex.props(d.actions)}>
          <Button
            label="Phê duyệt"
            variant="primary"
            icon={<Check size={16} strokeWidth={1.5} aria-hidden="true" />}
            isDisabled={!persisted || rec.blocked || apprBusy === 'SKIP'}
            isLoading={apprBusy === 'APPROVE'}
            onClick={() => void onApprove('APPROVE')}
          />
          <Button
            label="Bỏ qua"
            variant="secondary"
            icon={<X size={16} strokeWidth={1.5} aria-hidden="true" />}
            isDisabled={!persisted || apprBusy === 'APPROVE'}
            isLoading={apprBusy === 'SKIP'}
            onClick={() => void onApprove('SKIP')}
          />
        </div>
        {apprError ? (
          <Notice tone="bad" title="Chưa ghi được quyết định">
            {apprError}
          </Notice>
        ) : null}
        <Caption>
          Phê duyệt chỉ ghi lại quyết định của bạn vào CSDL; hệ thống không gửi lệnh ra thị trường.
          {!persisted ? ' Cần Chạy khuyến nghị trước.' : rec.blocked ? ' Quyết định bị chặn nên không thể phê duyệt.' : ''}
        </Caption>
      </section>

      {expert ? <JevSection rec={rec} setup={setup} persisted={persisted} /> : null}

      <Glossary terms={['VaR', 'Luật cứng', 'Jev']} />
    </div>
  );
}

function Decision({rec}: {rec: RecResult}) {
  if (rec.blocked) {
    return (
      <Notice tone="bad" title="Quyết định bị chặn">
        {rec.blocked_text?.replace(/^Quyết định bị chặn:\s*/, '') ?? 'Có luật cứng bị vi phạm.'}
      </Notice>
    );
  }
  const card = rec.card;
  if (!card) return null;
  const Icon = TONE_ICON[card.kind];
  const {hard_ids: hardIds, n_warn: nWarn} = rec.facts;
  return (
    <section {...stylex.props(d.decision)} aria-label="Quyết định">
      <div {...stylex.props(d.head, d[card.kind])}>
        <Icon size={16} strokeWidth={1.5} aria-hidden="true" />
        <Text weight="medium" color="inherit">
          {card.key}
        </Text>
      </div>
      <p {...stylex.props(d.value)}>{card.value}</p>
      {card.sub.split(' · ').map((part) => (
        <Text key={part} as="p" xstyle={s.prose}>
          {part.charAt(0).toUpperCase() + part.slice(1)}.
        </Text>
      ))}
      <Text as="p" color="secondary" xstyle={s.prose}>
        Luật đã kiểm tra: {hardIds.length ? `vi phạm luật cứng ${hardIds.join(', ')}` : 'không vi phạm luật cứng nào'}, {fmtNum(nWarn)} cảnh báo mềm (không chặn quyết định).
      </Text>
    </section>
  );
}

type Row = {name: string; before: number; after: number};

function Weights({rec}: {rec: RecResult}) {
  const {expert} = useMode();
  const w = rec.weights;
  if (!w) return null;
  if (w.mode === 'all_cash') {
    return (
      <section {...stylex.props(s.stack)} aria-label="Tỷ trọng sau quyết định">
        <SectionTitle>Tỷ trọng sau quyết định</SectionTitle>
        <Notice tone="warn" title="Danh mục vẫn là tiền mặt">
          Không có lệnh nào nên danh mục vẫn là tiền mặt; vốn có thể chưa đủ mua một lô {rec.lot} cổ phiếu.
        </Notice>
      </section>
    );
  }
  if (w.mode === 'unchanged') {
    const data = w.table.rows.map((r) => ({name: String(r[0]), value: Number(r[1])})).sort((a, b) => b.value - a.value);
    return (
      <section {...stylex.props(s.stack)} aria-label="Danh mục giữ nguyên">
        <SectionTitle>Danh mục giữ nguyên</SectionTitle>
        <HBarChart data={data} label="Tỷ trọng từng mã của danh mục giữ nguyên" format={(v) => fmtPct(v, 1)} />
        <Caption>Phần còn lại {w.cash_fmt} là tiền mặt.</Caption>
        {expert ? <NumTable caption="Tỷ trọng giữ nguyên" table={w.table_fmt} /> : null}
      </section>
    );
  }
  const rows: Row[] = w.table.rows
    .map((r) => ({name: String(r[0]), before: Number(r[1]), after: Number(r[2])}))
    .sort((a, b) => b.after - a.after || b.before - a.before);
  return (
    <section {...stylex.props(s.stack)} aria-label="Tỷ trọng hiện tại và sau quyết định">
      <SectionTitle>Tỷ trọng sau quyết định</SectionTitle>
      <WeightCompareChart rows={rows} beforeName="Hiện tại" afterName="Sau quyết định" label="Tỷ trọng từng mã: hiện tại và sau quyết định" />
      <Collapsible trigger={<Text weight="medium">Bảng tỷ trọng</Text>} defaultIsOpen={expert}>
        <div style={{paddingBlockStart: 8}}>
          <NumTable caption="Tỷ trọng hiện tại và sau quyết định" table={w.table_fmt} />
        </div>
      </Collapsible>
    </section>
  );
}

function NewsAlerts({rec}: {rec: RecResult}) {
  const {expert} = useMode();
  const n = rec.news_alerts;
  const unlabeled = n.n_news - n.n_labeled;
  return (
    <section {...stylex.props(s.stack)} aria-label="Tin cần lưu ý">
      <SectionTitle>Tin cần lưu ý</SectionTitle>
      {n.error ? (
        <Text>Chưa đọc được tin ({n.error}); khuyến nghị ở trên không bị ảnh hưởng.</Text>
      ) : !n.tickers.length ? (
        <Text>Danh mục chưa có mã nào.</Text>
      ) : n.items.length ? (
        <ul style={{margin: 0, paddingInlineStart: 20, display: 'grid', gap: 6}}>
          {n.items.map((i) => (
            <li key={i.ticker + i.url}>
              <Text>
                <strong>{i.ticker}</strong> · {i.published_at} ·{' '}
                {i.link ? (
                  <a href={i.link} target="_blank" rel="noreferrer">
                    {i.title}
                  </a>
                ) : (
                  i.title
                )}
                {expert && i.p_bad !== null ? ` (p xấu ${i.p_bad.toFixed(2).replace('.', ',')})` : ''}
              </Text>
            </li>
          ))}
        </ul>
      ) : unlabeled ? (
        <Text>
          Jev chưa xếp loại {unlabeled}/{n.n_news} tin trong 20 phiên gần nhất nên chưa biết có tin xấu hay không.
        </Text>
      ) : (
        <Text>Không có tin nào được Jev xếp là xấu cho cổ đông trong 20 phiên gần nhất.</Text>
      )}
      {!n.error && n.items.length > 0 && unlabeled > 0 && (
        <Text>
          Còn {unlabeled}/{n.n_news} tin chưa được Jev xếp loại, chưa rõ có xấu hay không.
        </Text>
      )}
      <Caption>
        Jev đọc tiêu đề tin CafeF của các mã đang giữ hoặc sẽ giữ (10 tin mới nhất mỗi mã trong 20 phiên tới ngày dữ liệu; đã xếp loại{' '}
        {n.n_labeled}/{n.n_news} tin). Chỉ để tham khảo: không đổi tỷ trọng, không vào hệ luật và không dự báo giá
        {expert ? ' (A114; kiểm tra: đúng 85% trên 200 tiêu đề gán tay, AUC dự báo 0,517).' : '.'}
      </Caption>
    </section>
  );
}

function JevSection({rec, setup, persisted}: {rec: RecResult; setup: SetupBody; persisted: boolean}) {
  const fn = useCallback((signal: AbortSignal) => jevStatus(signal), []);
  const status = useAsync(fn);
  const [answer, setAnswer] = useState<{runId: string; value: JevAnswer} | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ask = async () => {
    if (!rec.run_id) return;
    setBusy(true);
    setError(null);
    try {
      setAnswer({runId: rec.run_id, value: await askJev(setup, rec.run_id)});
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };
  const shown = answer && answer.runId === rec.run_id ? answer.value : null;
  return (
    <section {...stylex.props(s.stack)} aria-label="Hỏi Jev (tham khảo)">
      <SectionTitle hint="Gọi Jev thật một lần cho đúng tình huống này để xem Jev sẽ chọn gì và Judge có chấp nhận không. Khuyến nghị chính thức ở trên KHÔNG đổi và không có gì được ghi vào quyết định hoặc lệnh. Khoảng 30–60 giây, vài phần nghìn USD mỗi lần (A85).">
        Hỏi Jev (tham khảo)
      </SectionTitle>
      {status.status === 'loading' ? <Skeleton height={40} aria-busy="true" aria-label="Đang kiểm tra ngân sách Jev" /> : null}
      {status.status === 'error' ? (
        <Notice tone="warn" title="Chưa kiểm tra được ngân sách Jev" actions={<Button label="Thử lại" variant="secondary" size="sm" onClick={status.reload} />}>
          {status.error}
        </Notice>
      ) : null}
      {status.status === 'ready' && !status.data.allowed ? (
        <Notice tone="info" title="Chưa hỏi được Jev">
          {status.data.message}
        </Notice>
      ) : null}
      {status.status === 'ready' && status.data.allowed ? (
        <div {...stylex.props(s.stack)}>
          <div {...stylex.props(s.rowCenter)}>
            <Button label="Hỏi Jev" variant="secondary" isLoading={busy} isDisabled={!persisted} onClick={() => void ask()} />
            <Text color="secondary" hasTabularNumbers>
              Đã dùng {fmtNum(status.data.spent_usd ?? 0, 4)} / {fmtNum(status.data.budget_usd ?? 0, 2)} USD ngân sách Jev.
            </Text>
          </div>
          {!persisted ? <Caption>Chạy khuyến nghị trước để có lần chạy cho Jev tham khảo.</Caption> : null}
        </div>
      ) : null}
      {error ? (
        <Notice tone="bad" title="Không hỏi được Jev">
          {error}
        </Notice>
      ) : null}
      {shown ? <JevView a={shown} rules={rec.decision.portfolio_vi} /> : null}
    </section>
  );
}

function JevView({a, rules}: {a: JevAnswer; rules: string}) {
  if (!a.answered) return <Notice tone="warn" title="Jev không trả lời được">{a.message}</Notice>;
  return (
    <div {...stylex.props(s.stack)}>
      <KpiRow
        items={[
          {label: 'Jev đề xuất', value: a.jev_action},
          {label: 'Jev chọn phương án', value: a.jev_portfolio},
          {label: 'Judge', value: a.judge},
          {label: 'Nếu áp dụng Jev', value: a.if_applied},
        ]}
      />
      <Caption>
        Độ tin cậy Jev tự báo: hành động {a.confidence.action}
        {a.confidence.action_calibrated ? ` (sau hiệu chỉnh ${a.confidence.action_calibrated})` : ''}, phương án {a.confidence.portfolio}; ngưỡng θ_hi {a.confidence.theta_hi}; quyết định nếu áp dụng Jev:{' '}
        {a.applied_source === 'JEV' ? 'theo Jev.' : 'rơi về hệ luật.'}
      </Caption>
      <Text as="p" xstyle={s.prose}>
        Hệ luật (khuyến nghị chính thức ở trên) chọn {rules}.{' '}
        {a.same_as_rules ? 'Nếu cho Jev quyết định, kết quả giống hệt.' : `Nếu cho Jev quyết định, kết quả sẽ là ${a.if_applied}.`}
      </Text>
      <div {...stylex.props(s.grid2)}>
        {Object.entries(a.probabilities).map(([k, rows]) =>
          rows.length ? (
            <div key={k} {...stylex.props(s.stack)}>
              <Caption>Xác suất Jev gán cho từng {k === 'Q_ACTION' ? 'hành động' : 'phương án'}</Caption>
              <NumTable caption={`Xác suất Jev ${k}`} table={{columns: [k === 'Q_ACTION' ? 'Hành động' : 'Phương án', 'Xác suất'], rows: rows.map((r) => [r.label, r.fmt])}} />
            </div>
          ) : null,
        )}
      </div>
      {Object.keys(a.extra).length ? (
        <Caption>
          Jev đánh giá:{' '}
          {Object.entries(a.extra)
            .map(([k, v]) => `${k} ${v}`)
            .join(', ')}
          .
        </Caption>
      ) : null}
      <Caption>
        Lý do của Judge: {a.reasons}. Mô hình {a.model ?? '–'}, {a.n_calls} lần gọi ({a.n_cache} từ cache), {fmtNum(a.seconds, 1)} giây, {fmtNum(a.usd, 4)} USD; mã {a.jev_run_id}. Judge dùng xác suất ĐÃ hiệu chỉnh trên SHADOW 2018–2021
        (A62/A82): xác suất hành động của Jev gần như đều nên thường chưa vượt θ_hi.
      </Caption>
    </div>
  );
}
