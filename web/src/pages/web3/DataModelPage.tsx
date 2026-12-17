import {useCallback, type ReactNode} from 'react';
import * as stylex from '@stylexjs/stylex';
import {Heading, Text} from '@astryxdesign/core/Text';
import {spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {getDataModel, type DataModel} from '../../api/web3';
import {DataState} from '../../components/DataState';
import {DataTable} from '../../components/DataTable';
import {KpiRow} from '../../components/KpiRow';
import {Notice} from '../../components/Notice';
import {PageHeader} from '../../components/PageHeader';
import {useAsync} from '../../hooks/useAsync';
import {useMode} from '../../hooks/useMode';
import {fmtDate, fmtNum} from '../../lib/format';
import {fmtWhen, view, where} from './tables';
import {Wide} from './Wide';

const s = stylex.create({
  stack: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-8'], minWidth: 0},
  section: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-3'], minWidth: 0},
});

const f4 = (v: unknown) => (typeof v === 'number' ? fmtNum(v, 4) : '–');
const MAX_ROWS = 50;

const INGEST_NAMES = {run_id: 'Mã lần tải', mode: 'Kiểu', rows: 'Số dòng', status: 'Kết quả', error: 'Ghi chú', started_at: 'Bắt đầu', finished_at: 'Kết thúc'};
const REG_NAMES = {
  model_id: 'Mã bản', model_name: 'Mô hình', data_cutoff: 'Dữ liệu đến', trained_at: 'Huấn luyện lúc', seed: 'Seed', config_hash: 'Hash cấu hình', hit_rate: 'Hit rate', ic: 'IC',
  mean_skill: 'S_i trung bình', kept_rate: 'Tỷ lệ giữ view', train_vol: 'Biến động lúc huấn luyện', status: 'Trạng thái', reason: 'Lý do', promoted_at: 'Thăng cấp lúc',
};
const SKILL_NAMES = {ticker: 'Mã', q: 'q (log, kỳ H)', omega: 'Ω', skill: 'S_i', kept: 'Giữ'};
const JEV_NAMES = {date: 'Ngày', run_id: 'Lần chạy', model_version: 'Phiên bản Jev', questions_version: 'Bộ câu hỏi', status: 'Trạng thái', latency_ms: 'Độ trễ (ms)', input_tokens: 'Token vào', output_tokens: 'Token ra', usd: 'Chi phí (USD)', cache_hit: 'Từ bộ nhớ đệm'};

const Section = ({title, children}: {title: string; children: ReactNode}) => (
  <section {...stylex.props(s.section)}>
    <Heading level={2}>{title}</Heading>
    {children}
  </section>
);

function Body({d}: {d: DataModel}) {
  const {expert} = useMode();
  const last = d.kpis[2];
  const iso = (v: unknown) => (typeof v === 'string' ? fmtDate(v.slice(0, 10)) : '–');
  const skillModels = d.skill ? [...new Set(d.skill.table.rows.map((r) => String(r[d.skill!.table.columns.indexOf('model')])))] : [];
  return (
    <div {...stylex.props(s.stack)}>
      {d.status.lag >= 2 ? (
        <Notice tone="warn" title="Dữ liệu đã cũ">
          Dữ liệu chậm {d.status.lag} phiên so với hôm nay, khuyến nghị đang bị khoá. Cập nhật dữ liệu rồi tải lại trang.
        </Notice>
      ) : null}
      <KpiRow items={d.kpis.map((k) => ({label: k.label, value: k.value}))} />
      {last?.help ? (
        <Text color="secondary" as="p">
          Lần tải gần nhất ({last.help.replace(/\.$/, '').toLowerCase()}).
        </Text>
      ) : null}

      <Section title="Chất lượng dữ liệu">
        {d.flag_rows.rows.length ? (
          <>
            <DataTable table={view(expert ? d.flag_rows : d.flag_rows_basic, {ticker: 'Mã', date: 'Ngày', quality_flag: 'Cờ'})} caption="Dòng giá bị gắn cờ" />
            {!expert ? <Text color="secondary">Các dòng này không được dùng để tính lợi suất và rủi ro.</Text> : null}
          </>
        ) : (
          <Text>Không có dòng giá nào bị gắn cờ chất lượng.</Text>
        )}
      </Section>

      <Section title="Nhật ký tải dữ liệu">
        {!d.ingestion ? (
          <Text>Chưa có lần tải nào trong nhật ký.</Text>
        ) : expert ? (
          <>
            <Wide min={1100}><DataTable table={{...view(d.ingestion, INGEST_NAMES), rows: view(d.ingestion, INGEST_NAMES).rows.slice(0, MAX_ROWS)}} formatters={{'Bắt đầu': fmtWhen, 'Kết thúc': fmtWhen, 'Số dòng': (v) => fmtNum(Number(v))}} caption="Nhật ký tải dữ liệu" /></Wide>
            {d.ingestion.rows.length > MAX_ROWS ? <Text color="secondary">Hiện {MAX_ROWS} lần tải gần nhất trên tổng {fmtNum(d.ingestion.rows.length)}.</Text> : null}
          </>
        ) : d.ingestion_basic ? (
          <DataTable table={view(d.ingestion_basic)} caption="Nhật ký tải dữ liệu" />
        ) : null}
      </Section>

      <Section title={expert ? 'Nhận định của mô hình (S_i từng mã)' : 'Nhận định của mô hình'}>
        {!d.skill ? (
          <Text>{expert ? 'Chưa có nhận định nào trong model.views. Chạy scripts/prepare_demo.py để huấn luyện B3 và B4 trên toàn bộ dữ liệu (job dài).' : 'Chưa có nhận định của mô hình dự báo; lợi suất kỳ vọng đang lấy theo mức cân bằng thị trường.'}</Text>
        ) : expert ? (
          <>
            <Text color="secondary">
              Bộ {d.skill.run_id}, ngày {d.skill.as_of}. S_i = 1 − MSE mô hình / MSE nền; chỉ giữ nhận định khi S_i &gt; 0.
            </Text>
            {skillModels.map((m) => {
              const g = where(d.skill!.table, 'model', m);
              const ki = g.columns.indexOf('kept');
              return (
                <div key={m} {...stylex.props(s.section)}>
                  <Text weight="medium">
                    {m}: giữ {fmtNum(g.rows.filter((r) => r[ki] === true).length)} trên {fmtNum(g.rows.length)} mã
                  </Text>
                  <DataTable table={view(g, SKILL_NAMES, ['model', 'rebalance_date'])} formatters={{'q (log, kỳ H)': f4, Ω: f4, S_i: f4}} caption={`S_i từng mã, ${m}`} />
                </div>
              );
            })}
          </>
        ) : (
          d.skill.basic.map((b) => (
            <Text key={b.model} as="p">
              {b.label}, ngày {b.as_of}: {fmtNum(b.kept)} trên {fmtNum(b.n)} mã có nhận định đủ tin cậy để dùng (mô hình dự báo tốt hơn mức nền trên dữ liệu kiểm tra).
            </Text>
          ))
        )}
      </Section>

      <Section title="Phiên bản mô hình (huấn luyện lại)">
        {!d.registry ? (
          <Notice tone="info" title="Chưa có lần huấn luyện lại nào" />
        ) : expert ? (
          <Wide min={1500}><DataTable table={view(d.registry, REG_NAMES, ['artifact_sha256', 'eval_as_of'])} formatters={{'Dữ liệu đến': iso, 'Huấn luyện lúc': fmtWhen, 'Thăng cấp lúc': fmtWhen, 'Hit rate': f4, IC: f4, 'S_i trung bình': f4, 'Tỷ lệ giữ view': f4, 'Biến động lúc huấn luyện': f4}} caption="Phiên bản mô hình" /></Wide>
        ) : (
          d.registry_basic.map((r) => (
            <Text key={r.model} as="p">
              Mô hình {r.model} cập nhật lần cuối ngày {r.trained_at}, dùng dữ liệu tới {r.data_cutoff}.
            </Text>
          ))
        )}
      </Section>

      {expert ? (
        <Section title="Lịch sử gọi Jev">
          {!d.jev_calls ? (
            <Text>Chưa có lần gọi Jev nào (Jev mới chỉ chạy smoke, mọi kết quả demo dùng hệ luật).</Text>
          ) : (
            <>
              <Wide min={1000}><DataTable table={{...view(d.jev_calls, JEV_NAMES), rows: view(d.jev_calls, JEV_NAMES).rows.slice(0, MAX_ROWS)}} caption="Lịch sử gọi Jev" /></Wide>
              <Text color="secondary">
                Hiện {fmtNum(Math.min(MAX_ROWS, d.jev_calls.rows.length))} trên {fmtNum(d.jev_calls.rows.length)} lần gọi. Tổng chi phí: {d.jev_total_usd_fmt} USD.
              </Text>
            </>
          )}
        </Section>
      ) : null}
    </div>
  );
}

export function DataModelPage() {
  const load = useCallback((signal: AbortSignal) => getDataModel(signal), []);
  const state = useAsync(load);
  const lead = state.status === 'ready' ? `Dữ liệu cập nhật đến phiên ${fmtDate(state.data.status.latest)}, ${state.data.status.n_latest} mã có giá phiên đó` : 'Dữ liệu cập nhật đến phiên gần nhất, số mã có giá phiên đó và tình trạng mô hình.';
  return (
    <>
      <PageHeader title="Dữ liệu và mô hình" lead={lead} />
      <DataState state={state} empty={{title: 'Chưa có thông tin dữ liệu và mô hình', description: 'Trang hiện nhật ký nạp dữ liệu và mô hình khi máy chủ phân tích kết nối.'}}>
        {(d) => <Body d={d} />}
      </DataState>
    </>
  );
}
