import {useCallback, useMemo, useState} from 'react';
import {Plus, Save, Trash2} from 'lucide-react';
import * as stylex from '@stylexjs/stylex';
import {Badge} from '@astryxdesign/core/Badge';
import {Button} from '@astryxdesign/core/Button';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {Heading, Text} from '@astryxdesign/core/Text';
import {MultiSelector} from '@astryxdesign/core/MultiSelector';
import {NumField} from '../../components/NumField';
import {SegmentedControl, SegmentedControlItem} from '@astryxdesign/core/SegmentedControl';
import {Selector} from '@astryxdesign/core/Selector';
import {Skeleton} from '@astryxdesign/core/Skeleton';
import {Slider} from '@astryxdesign/core/Slider';
import {Switch} from '@astryxdesign/core/Switch';
import {Tab, TabList} from '@astryxdesign/core/TabList';
import {getDefaults, analyzeScenarios, whatIf, type ScenarioParams, type ScenarioResult, type SetupBody, type ShockRow, type WhatIfAlt, type WhatIfResult} from '../../api/web2';
import {HBarChart} from '../../charts/HBarChart';
import {OverlayHistogramChart} from '../../charts/OverlayHistogramChart';
import {WeightCompareChart} from '../../charts/WeightCompareChart';
import {KpiRow, type Kpi} from '../../components/KpiRow';
import {LeverFields} from '../../components/LeverFields';
import {Notice} from '../../components/Notice';
import {OrderTicketList, type Order} from '../../components/OrderTicket';
import {PageHeader} from '../../components/PageHeader';
import {useAsync} from '../../hooks/useAsync';
import {useMode} from '../../hooks/useMode';
import {useSetup} from '../../hooks/useSetup';
import {fmtNum, fmtPct} from '../../lib/format';
import {LEVER_KEYS, effectiveLevers, explicitLevers, leverOrNull, type LeverKey} from '../../lib/levers';
import {Caption, DownloadRow, Glossary, NumTable, pickColumns, s, SectionTitle, SetupNote, transpose, useActiveSetup, useDebounced, useLive} from './common';

const LEAD = 'Kịch bản chỉ mô phỏng, không lưu lại; lợi suất tính cho kỳ giữ theo thiết lập.';
const TABS = [
  {value: 'shock', label: 'Sốc tham số'},
  {value: 'hist', label: 'Stress lịch sử'},
  {value: 'whatif', label: 'What-if tham số'},
  {value: 'mc', label: 'Monte Carlo'},
] as const;
type TabValue = (typeof TABS)[number]['value'];

const INITIAL: ScenarioParams = {
  simulate_at_data_date: true,
  shock_ix_pct: -10,
  sector: null,
  shock_sec_pct: -15,
  combined: [],
  vol_mult: 1,
  corr_pull: 0,
  manual: [],
  hist_periods: null,
  mc: {n: 10000, dist: 'Chuẩn', df: 5, names: null},
};

type CombinedDraft = {id: number; kind: ShockRow['kind'] | ''; target: string; shock: number | null};
type ManualDraft = {id: number; ticker: string; q: number | null};

const signTone = (v: number): Kpi['tone'] => (v > 0 ? 'up' : v < 0 ? 'down' : 'flat');

export function ScenarioPage() {
  const {body, saved, state} = useActiveSetup();
  return (
    <>
      <PageHeader title="Kịch bản" lead={LEAD} />
      <div {...stylex.props(s.stackLg)}>
        <SetupNote saved={saved} />
        {state.status === 'error' ? (
          <Notice tone="bad" title="Không tải được thiết lập mặc định" actions={<Button label="Thử lại" variant="secondary" size="sm" onClick={state.reload} />}>
            {state.error}
          </Notice>
        ) : body ? (
          <Scenarios setup={body} />
        ) : (
          <Skeleton height={320} aria-busy="true" aria-label="Đang tải thiết lập" />
        )}
      </div>
    </>
  );
}

function Scenarios({setup}: {setup: SetupBody}) {
  const {expert} = useMode();
  const [tab, setTab] = useState<TabValue>('shock');
  const [simulate, setSimulate] = useState(true);
  const [ix, setIx] = useState(INITIAL.shock_ix_pct);
  const [sector, setSector] = useState<string | null>(null);
  const [sec, setSec] = useState(INITIAL.shock_sec_pct);
  const [combined, setCombined] = useState<CombinedDraft[]>([]);
  const [volMult, setVolMult] = useState(1);
  const [corrPull, setCorrPull] = useState(0);
  const [manual, setManual] = useState<ManualDraft[]>([]);
  const [hist, setHist] = useState<string[] | null>(null);
  const [mcN, setMcN] = useState(INITIAL.mc.n);
  const [mcDist, setMcDist] = useState<ScenarioParams['mc']['dist']>('Chuẩn');
  const [mcDf, setMcDf] = useState(INITIAL.mc.df);
  const [mcNames, setMcNames] = useState<string[] | null>(null);

  const params = useMemo<ScenarioParams>(
    () => ({
      simulate_at_data_date: simulate,
      shock_ix_pct: ix,
      sector,
      shock_sec_pct: sec,
      combined: expert
        ? combined.filter((r) => r.kind !== '' && (r.kind === 'VN30' || r.target !== '') && r.shock !== null).map((r) => ({kind: r.kind as ShockRow['kind'], target: r.kind === 'VN30' ? '' : r.target, shock_pct: r.shock!}))
        : [],
      vol_mult: expert ? volMult : 1,
      corr_pull: expert ? corrPull : 0,
      manual: expert ? manual.filter((r) => r.ticker !== '' && r.q !== null).map((r) => ({ticker: r.ticker, q_pct: r.q!})) : [],
      hist_periods: hist,
      mc: {n: mcN, dist: expert ? mcDist : 'Chuẩn', df: mcDf, names: mcNames},
    }),
    [simulate, ix, sector, sec, combined, volMult, corrPull, manual, hist, mcN, mcDist, mcDf, mcNames, expert],
  );
  const committed = useDebounced(params, 450);
  const fn = useCallback((signal: AbortSignal) => analyzeScenarios(setup, committed, signal), [setup, committed]);
  const live = useLive(fn);
  const data = live.data;
  const pending = live.loading || committed !== params;

  if (!data) {
    if (live.error) {
      return (
        <Notice tone="bad" title="Không dựng được kịch bản">
          {live.error} Kiểm tra máy chủ API và dữ liệu giá, rồi tải lại trang.
        </Notice>
      );
    }
    return <Skeleton height={420} aria-busy="true" aria-label="Đang dựng kịch bản" />;
  }

  return (
    <div {...stylex.props(s.stackLg)}>
      {data.simulated ? (
        <Notice tone="info" title="Đang mô phỏng tại ngày dữ liệu">
          Dữ liệu dừng ở {data.as_of_fmt} ({data.lag} phiên trước hôm nay): bỏ qua chặn dữ liệu cũ (R01) để mô phỏng. Cập nhật dữ liệu trước khi dùng khuyến nghị thật.
        </Notice>
      ) : null}
      <div {...stylex.props(s.stack)}>
        <Caption>
          Dữ liệu phiên {data.as_of_fmt}, hồ sơ {data.profile}, vốn {fmtNum(data.nav)} đồng. Kịch bản chỉ mô phỏng, không lưu lại; lợi suất tính cho kỳ giữ {data.horizon} phiên.
        </Caption>
        {expert ? <Caption>{data.view_note}</Caption> : null}
        {data.lag > 0 ? (
          <Switch label="Mô phỏng tại ngày dữ liệu" value={simulate} onChange={setSimulate} description="Dữ liệu cũ hơn hôm nay nên luật R01 sẽ chặn mọi kịch bản. Bật để mô phỏng như thể hôm nay là ngày sau ngày dữ liệu (chỉ trang này)." />
        ) : null}
        {live.error ? (
          <Notice tone="bad" title="Chưa cập nhật được kết quả">
            {live.error} Đang hiện kết quả lần tính trước.
          </Notice>
        ) : null}
      </div>

      <div {...stylex.props(s.stack)} aria-busy={pending}>
        <TabList role="tablist" value={tab} onChange={(v) => setTab(v as TabValue)} size="md" hasDivider>
          {TABS.map((t) => (
            <Tab key={t.value} value={t.value} label={t.label} panelId={`panel-${t.value}`} />
          ))}
        </TabList>
        <div id={`panel-${tab}`} role="tabpanel" {...stylex.props(s.tabPanel)}>
          {tab === 'shock' ? (
            <ShockTab
              data={data}
              expert={expert}
              ix={ix}
              setIx={setIx}
              sector={sector ?? data.sector}
              setSector={setSector}
              sec={sec}
              setSec={setSec}
              combined={combined}
              setCombined={setCombined}
              volMult={volMult}
              setVolMult={setVolMult}
              corrPull={corrPull}
              setCorrPull={setCorrPull}
              manual={manual}
              setManual={setManual}
            />
          ) : null}
          {tab === 'hist' ? <HistTab data={data} expert={expert} hist={hist ?? data.periods_available.filter((p) => ['2020', '2022'].includes(p))} setHist={setHist} /> : null}
          {tab === 'whatif' ? <WhatIfTab key={JSON.stringify(setup)} setup={setup} simulate={simulate} expert={expert} /> : null}
          {tab === 'mc' ? <McTab data={data} expert={expert} n={mcN} setN={setMcN} dist={mcDist} setDist={setMcDist} df={mcDf} setDf={setMcDf} names={mcNames ?? data.scenarios.slice(0, 3)} setNames={setMcNames} /> : null}
        </div>
      </div>

      <Summary data={data} expert={expert} />

      <section {...stylex.props(s.stack)} aria-label="Xuất báo cáo kịch bản">
        <SectionTitle>Xuất báo cáo kịch bản</SectionTitle>
        <DownloadRow
          items={[
            {kind: 'xlsx', label: 'Tải Excel', path: '/scenarios/export/xlsx', body: {setup, ...committed}},
            {kind: 'pdf', label: 'Tải PDF', path: '/scenarios/export/pdf', body: {setup, ...committed}},
            {kind: 'csv', label: 'Tải CSV tỷ trọng', path: '/scenarios/export/csv', body: {setup, ...committed}},
          ]}
        />
        {expert ? (
          <Caption>
            Sốc VN30: μ cộng β·ln(1+sốc), β hồi quy 252 phiên. Sốc ngành hoặc mã: μ cộng ln(1+sốc). Sốc kết hợp: cộng dồn theo log, Σ nhân biến động và kéo tương quan. Nhận định tay: Ω = τ·Σ (độ tin cậy trung bình). Giả định A-UI
            (reports/p6-ui.md) và A70.
          </Caption>
        ) : null}
      </section>

      <Glossary terms={['β (beta)', 'VaR', 'λ']} />
    </div>
  );
}


type ShockProps = {
  data: ScenarioResult;
  expert: boolean;
  ix: number;
  setIx: (v: number) => void;
  sector: string;
  setSector: (v: string) => void;
  sec: number;
  setSec: (v: number) => void;
  combined: CombinedDraft[];
  setCombined: (v: CombinedDraft[]) => void;
  volMult: number;
  setVolMult: (v: number) => void;
  corrPull: number;
  setCorrPull: (v: number) => void;
  manual: ManualDraft[];
  setManual: (v: ManualDraft[]) => void;
};

let rowSeq = 0;

function ShockTab(p: ShockProps) {
  const {data, expert} = p;
  const loss = data.shock_loss;
  const targetsFor = (kind: CombinedDraft['kind']) => (kind === 'Mã' ? data.tickers : kind === 'Ngành' ? data.sectors : []);
  return (
    <div {...stylex.props(s.stackLg)}>
      <div {...stylex.props(s.panel)}>
        <Heading level={3}>Sốc thị trường</Heading>
        <div {...stylex.props(s.grid3)}>
          <NumField label="Sốc VN30-Index (%)" value={p.ix} onChange={p.setIx} step={1} description="Ví dụ −10 là chỉ số giảm 10% trong kỳ giữ; mỗi mã chịu theo mức nhạy β." />
          <Selector label="Ngành bị sốc" options={data.sectors} value={p.sector} onChange={p.setSector} />
          <NumField label="Sốc ngành (%)" value={p.sec} onChange={p.setSec} step={1} description="Mọi mã thuộc ngành đã chọn cùng tăng hoặc giảm mức này." />
        </div>
      </div>

      {data.errors.map((e) => (
        <Notice key={e} tone="bad" title="Chưa tính được">
          {e}
        </Notice>
      ))}

      {expert ? (
        <>
          <div {...stylex.props(s.panel)}>
            <Heading level={3}>Sốc kết hợp</Heading>
            <Caption>Nhiều mã hoặc ngành cùng lúc, có thể kèm sốc VN30 và tăng biến động.</Caption>
            {p.combined.map((r, i) => {
              const incomplete = r.kind === '' || (r.kind !== 'VN30' && r.target === '') || r.shock === null;
              return (
                <div key={r.id} {...stylex.props(s.stack)}>
                  <div {...stylex.props(s.row)}>
                    <Selector
                      label={`Loại, dòng ${i + 1}`}
                      options={['Mã', 'Ngành', 'VN30']}
                      value={r.kind}
                      placeholder="Chọn loại"
                      onChange={(v) => p.setCombined(p.combined.map((x) => (x.id === r.id ? {...x, kind: v as CombinedDraft['kind'], target: ''} : x)))}
                      width={140}
                    />
                    {r.kind === 'VN30' ? null : (
                      <Selector
                        label={`Đối tượng, dòng ${i + 1}`}
                        options={targetsFor(r.kind)}
                        value={r.target}
                        placeholder="Chọn đối tượng"
                        hasSearch
                        onChange={(v) => p.setCombined(p.combined.map((x) => (x.id === r.id ? {...x, target: v} : x)))}
                        width={200}
                      />
                    )}
                    <NumField label={`Sốc (%), dòng ${i + 1}`} value={r.shock} onChange={(v) => p.setCombined(p.combined.map((x) => (x.id === r.id ? {...x, shock: v} : x)))} step={1} width={140} />
                    <Button label="Xoá dòng" variant="ghost" icon={<Trash2 size={16} strokeWidth={1.5} aria-hidden="true" />} onClick={() => p.setCombined(p.combined.filter((x) => x.id !== r.id))} />
                  </div>
                  {incomplete ? <Text color="secondary">Chọn loại, đối tượng và nhập sốc (%) hoặc xoá dòng; dòng chưa đủ thông tin chưa được tính.</Text> : null}
                </div>
              );
            })}
            <div>
              <Button label="Thêm dòng sốc" variant="secondary" icon={<Plus size={16} strokeWidth={1.5} aria-hidden="true" />} onClick={() => p.setCombined([...p.combined, {id: ++rowSeq, kind: '', target: '', shock: null}])} />
            </div>
            <div {...stylex.props(s.grid2)}>
              <NumField label="Hệ số nhân biến động" value={p.volMult} onChange={p.setVolMult} min={0.1} max={5} step={0.1} description="1 là giữ nguyên Σ; 1,5 là độ lệch chuẩn mọi mã tăng 50%." />
              <Slider label="Kéo tương quan về 1" value={p.corrPull} onChange={p.setCorrPull} min={0} max={1} step={0.05} valueDisplay="text" formatValue={(v) => fmtNum(v, 2)} description="0 là giữ tương quan; 0,5 là tương quan tiến nửa đường về 1 (đặc trưng khủng hoảng)." />
            </div>
          </div>

          <div {...stylex.props(s.panel)}>
            <Heading level={3}>Nhận định tay</Heading>
            <Caption>Chọn mã và nhập lợi suất log kỳ {data.horizon} phiên (%) thay cho nhận định của mô hình.</Caption>
            {p.manual.map((r, i) => (
              <div key={r.id} {...stylex.props(s.stack)}>
                <div {...stylex.props(s.row)}>
                  <Selector label={`Mã, dòng ${i + 1}`} options={data.tickers} value={r.ticker} placeholder="Chọn mã" hasSearch onChange={(v) => p.setManual(p.manual.map((x) => (x.id === r.id ? {...x, ticker: v} : x)))} width={160} />
                  <NumField label={`Lợi suất kỳ vọng (%), dòng ${i + 1}`} value={r.q} onChange={(v) => p.setManual(p.manual.map((x) => (x.id === r.id ? {...x, q: v} : x)))} step={0.5} width={200} />
                  <Button label="Xoá dòng" variant="ghost" icon={<Trash2 size={16} strokeWidth={1.5} aria-hidden="true" />} onClick={() => p.setManual(p.manual.filter((x) => x.id !== r.id))} />
                </div>
                {r.ticker === '' || r.q === null ? <Text color="secondary">Chọn mã và nhập lợi suất kỳ vọng (%) hoặc xoá dòng; dòng chưa đủ thông tin chưa được tính.</Text> : null}
              </div>
            ))}
            <div>
              <Button label="Thêm dòng nhận định" variant="secondary" icon={<Plus size={16} strokeWidth={1.5} aria-hidden="true" />} onClick={() => p.setManual([...p.manual, {id: ++rowSeq, ticker: '', q: null}])} />
            </div>
            {p.manual.length === 0 ? <Caption>Chưa nhập nhận định tay: kịch bản này chưa được tính.</Caption> : null}
          </div>

          <section {...stylex.props(s.stack)} aria-label="Ước tính bằng tiền theo beta">
            <SectionTitle>Ước tính bằng tiền (theo β)</SectionTitle>
            <Text as="p" xstyle={s.prose}>
              Nếu VN30-Index {loss.index_direction} {loss.shock_abs_fmt}%, danh mục theo khuyến nghị gốc ước {loss.direction} khoảng {loss.loss_fmt} đồng trên vốn {loss.nav_fmt} đồng (ước tính theo β, không phải dự báo; thẻ bên dưới tính theo lợi suất kỳ vọng
              của kịch bản nên có thể khác).
            </Text>
          </section>
        </>
      ) : null}
    </div>
  );
}


function HistTab({data, expert, hist, setHist}: {data: ScenarioResult; expert: boolean; hist: string[]; setHist: (v: string[]) => void}) {
  return (
    <div {...stylex.props(s.stackLg)}>
      {data.periods_available.length === 0 ? (
        <Notice tone="info" title="Chưa đủ dữ liệu VN30-Index">
          Chưa đủ dữ liệu VN30-Index để tìm đợt sụt giảm. Cập nhật dữ liệu ở trang Dữ liệu và mô hình rồi quay lại.
        </Notice>
      ) : (
        <MultiSelector label="Giai đoạn lịch sử tái hiện" description="Đợt sụt giảm lớn nhất của VN30 trong giai đoạn" options={data.periods_available} value={hist} onChange={setHist} width="min(100%, 420px)" />
      )}
      {data.warnings.map((w) => (
        <Notice key={w} tone="warn" title="Chưa tái hiện được giai đoạn">
          {w}
        </Notice>
      ))}
      {data.history_rows ? (
        <>
          <NumTable table={data.history_rows} caption="Các đợt sụt giảm lịch sử được tái hiện" />
          <Caption>
            {expert
              ? 'μ kỳ H = trung bình lợi suất log ngày của đợt sụt giảm × H; Σ = hiệp phương sai ngày (co Ledoit–Wolf) × H. Mã chưa niêm yết hoặc chưa có giá trong giai đoạn được ước theo β. Giả định A70.'
              : 'Mỗi kịch bản giả sử thị trường lặp lại đúng diễn biến của đợt sụt giảm đó; mã chưa niêm yết khi ấy được ước theo mức nhạy β với VN30.'}
          </Caption>
        </>
      ) : data.periods_available.length > 0 && hist.length === 0 ? (
        <Caption>Chọn ít nhất một giai đoạn để tái hiện.</Caption>
      ) : null}
    </div>
  );
}


const r2 = (v: number) => Math.round(v * 100) / 100;

function WhatIfTab({setup, simulate, expert}: {setup: SetupBody; simulate: boolean; expert: boolean}) {
  const defaultsFn = useCallback((signal: AbortSignal) => getDefaults(signal), []);
  const defaults = useAsync(defaultsFn);
  const [alt, setAlt] = useState<WhatIfAlt>({profile: setup.profile, risk_lambda: setup.risk_lambda, w_max: setup.w_max, g_max: setup.g_max});
  const [savedNote, setSavedNote] = useState(false);
  const {save} = useSetup();
  const [lvRaw, setLvRaw] = useState<Partial<Record<LeverKey, number | null>>>({});
  const lvAlt = defaults.status === 'ready' ? defaults.data.levers.defaults_by_profile[alt.profile] : undefined;
  const lvSetup = defaults.status === 'ready' ? effectiveLevers(setup, defaults.data.levers.defaults_by_profile[setup.profile]!) : undefined;
  const lvShown = useMemo<Record<LeverKey, number | null> | null>(
    () => (lvSetup ? (Object.fromEntries(LEVER_KEYS.map((k) => [k, k in lvRaw ? lvRaw[k] ?? null : lvSetup[k]])) as Record<LeverKey, number | null>) : null),
    [lvRaw, lvSetup],
  );
  const altBody = useMemo<WhatIfAlt>(() => {
    const out: WhatIfAlt = {...alt};
    if (!lvAlt) return out;
    for (const k of LEVER_KEYS) {
      const v = lvRaw[k];
      if (v === undefined) continue;
      const d = lvAlt[k];
      if (v === null) {
        if (d === 'auto') out[k] = null;
        continue;
      }
      out[k] = d !== 'auto' && Math.abs(v - d) < 1e-9 ? null : v;
    }
    return out;
  }, [alt, lvRaw, lvAlt]);
  const committed = useDebounced(altBody, 300);
  const fn = useCallback((signal: AbortSignal) => whatIf(setup, committed, simulate, signal), [setup, committed, simulate]);
  const live = useLive(fn);
  const profiles = defaults.status === 'ready' ? defaults.data.profiles : null;

  const setProfile = (name: string) => {
    const prof = profiles?.[name];
    if (!prof) return;
    const same = name === setup.profile;
    setAlt({profile: name, risk_lambda: same ? setup.risk_lambda : prof.risk_lambda, w_max: alt.w_max, g_max: same ? setup.g_max : prof.g_max});
    const d = defaults.status === 'ready' ? defaults.data.levers.defaults_by_profile[name] : undefined;
    setLvRaw((r) => {
      const rest = {...r};
      delete rest.cvar_limit;
      delete rest.dd_limit;
      return same || !d ? rest : {...rest, cvar_limit: leverOrNull(d.cvar_limit), dd_limit: leverOrNull(d.dd_limit)};
    });
  };
  const onSave = () => {
    save({
      capital: setup.capital,
      profile: alt.profile,
      riskLambda: alt.risk_lambda,
      wMax: alt.w_max,
      gMax: alt.g_max,
      holdings: Object.fromEntries(setup.holdings),
      viewModel: setup.view_model,
      levers: lvShown && lvAlt ? explicitLevers(lvShown, lvAlt) : undefined,
    });
    setSavedNote(true);
  };

  const res = live.data;
  return (
    <div {...stylex.props(s.stackLg)}>
      {savedNote ? <Notice tone="ok" title="Đã lưu">Các trang khác sẽ dùng thông số mới.</Notice> : null}
      <Caption>Kéo thông số rủi ro: khuyến nghị tính lại ngay (không đọc lại dữ liệu, không huấn luyện lại mô hình). Thiết lập đã lưu không bị ảnh hưởng trừ khi bấm Lưu làm thiết lập.</Caption>
      <div {...stylex.props(s.panel)}>
        <Heading level={3}>Thông số thử</Heading>
        {profiles ? (
          <>
            <div {...stylex.props(s.grid2)}>
              <Selector label="Hồ sơ" options={Object.keys(profiles)} value={alt.profile} onChange={setProfile} description="Đổi hồ sơ sẽ nạp λ và trần ngành mặc định của hồ sơ đó." />
              <NumField label="λ (ngại rủi ro)" value={alt.risk_lambda} onChange={(v) => setAlt({...alt, risk_lambda: v})} min={0.1} max={50} step={0.5} description="Càng lớn càng ngại rủi ro: danh mục dồn về mã ít biến động." />
            </div>
            <div {...stylex.props(s.grid2)}>
              <Slider label="Tỷ trọng tối đa một mã" value={alt.w_max} onChange={(v: number) => setAlt({...alt, w_max: r2(v)})} min={0.05} max={0.5} step={0.01} valueDisplay="text" formatValue={(v) => fmtPct(v, 0)} />
              <Slider label="Tỷ trọng tối đa một ngành" value={alt.g_max} onChange={(v: number) => setAlt({...alt, g_max: r2(v)})} min={0.1} max={1} step={0.05} valueDisplay="text" formatValue={(v) => fmtPct(v, 0)} />
            </div>
          </>
        ) : defaults.status === 'error' ? (
          <Notice tone="bad" title="Không tải được danh sách hồ sơ" actions={<Button label="Thử lại" variant="secondary" size="sm" onClick={defaults.reload} />}>
            {defaults.error}
          </Notice>
        ) : (
          <Skeleton height={120} aria-busy="true" aria-label="Đang tải hồ sơ" />
        )}
        {defaults.status === 'ready' && lvShown && lvAlt ? (
          <Collapsible trigger={<Text weight="medium">Tham số nâng cao (τ, d, giới hạn rủi ro, phí)</Text>}>
            <LeverFields
              values={lvShown}
              defaults={lvAlt}
              ranges={defaults.data.levers.ranges}
              expert={expert}
              onChange={(k, v) => setLvRaw((r) => ({...r, [k]: v}))}
              onReset={() => setLvRaw(Object.fromEntries(LEVER_KEYS.map((k) => [k, leverOrNull(lvAlt[k])])))}
            />
          </Collapsible>
        ) : null}
        {res && res.changed.length ? (
          <div {...stylex.props(s.rowCenter)}>
            <Text color="secondary">Đã đổi:</Text>
            {res.changed.map((c) => (
              <Badge key={c.label} variant="info" label={`${c.label} ${c.old} sang ${c.new}`} />
            ))}
          </div>
        ) : null}
      </div>

      {live.error ? (
        <Notice tone="bad" title="Không tính được kịch bản what-if">
          {live.error}
        </Notice>
      ) : null}
      {!res && !live.error ? <Skeleton height={240} aria-busy="true" aria-label="Đang tính what-if" /> : null}
      {res ? <WhatIfResultView res={res} expert={expert} setup={setup} alt={committed} simulate={simulate} onSave={onSave} /> : null}
    </div>
  );
}

function WhatIfResultView({res, expert, setup, alt, simulate, onSave}: {res: WhatIfResult; expert: boolean; setup: SetupBody; alt: WhatIfAlt; simulate: boolean; onSave: () => void}) {
  const orders = useMemo<Order[]>(() => {
    if (!res.orders || !res.lot) return [];
    const i = res.orders.columns;
    const rows = [...res.orders.rows].sort((a, b) => (a[i.indexOf('Chiều')] === b[i.indexOf('Chiều')] ? 0 : a[i.indexOf('Chiều')] === 'Bán' ? -1 : 1));
    return rows.map((r) => ({side: r[i.indexOf('Chiều')] as 'Mua' | 'Bán', symbol: String(r[i.indexOf('Mã')]), lots: Number(r[i.indexOf('Số cổ phiếu')]) / res.lot!}));
  }, [res]);
  const weightRows = useMemo(() => (res.weights ? res.weights.rows.map((r) => ({name: String(r[0]), before: Number(r[1]), after: Number(r[2])})).sort((a, b) => b.after - a.after) : []), [res.weights]);
  const emphasize = useCallback((r: unknown[]) => r[1] !== r[2], []);

  if (res.same) {
    return (
      <Notice tone="info" title="Thông số đang trùng thiết lập hiện tại">
        Đổi ít nhất một thông số ở trên để so sánh.
      </Notice>
    );
  }
  const errs = Object.values(res.errors).flat();
  if (errs.length) {
    return (
      <div {...stylex.props(s.stack)}>
        {errs.map((e) => (
          <Notice key={e} tone="bad" title="Thông số chưa hợp lệ">
            {e}
          </Notice>
        ))}
      </div>
    );
  }
  const c = res.cards!;
  const delta = (v: string | null) => (v ? {delta: v, vs: 'thiết lập hiện tại'} : {});
  const kpis: Kpi[] = [
    {label: 'Phương án', value: c.portfolio, ...(c.portfolio_now !== c.portfolio ? {delta: `đổi từ ${c.portfolio_now}`, vs: 'thiết lập hiện tại'} : {})},
    {label: 'Lợi suất kỳ vọng', value: c.ret, ...delta(c.ret_delta), tone: c.ret_delta ? signTone(c.ret_delta.startsWith('+') ? 1 : -1) : 'flat'},
    {label: 'VaR 95% (đồng)', value: c.var, ...delta(c.var_delta), tone: c.var_delta ? signTone(c.var_delta.startsWith('+') ? -1 : 1) : 'flat'},
    {label: 'Số lệnh cần đặt', value: c.n_orders, ...delta(c.n_orders_delta)},
  ];
  const why = (res.why ?? []).filter(Boolean);
  const table = expert ? res.table! : res.table_basic!;
  return (
    <div {...stylex.props(s.stackLg)}>
      <div {...stylex.props(s.rowCenter)}>
        <Heading level={3}>Kết quả so sánh</Heading>
        {res.ms !== undefined ? <Badge variant="success" label={`Tính lại trong ${fmtNum(res.ms, res.ms >= 10 ? 0 : 1)} ms`} /> : null}
      </div>
      {expert && res.ms_ctx !== undefined ? (
        <Caption>
          Từ lúc nhận thông số đến khi có quyết định, không tính thời gian vẽ giao diện. Chi tiết: bối cảnh {fmtNum(res.ms_ctx, 1)} ms, phương án + luật + lệnh {fmtNum(res.ms_eval ?? 0, 1)} ms.
        </Caption>
      ) : null}
      <KpiRow items={kpis} />
      {res.blocked?.length || (expert && why.length) ? (
        <Caption>
          {res.blocked?.length ? `Phương án bị luật cứng loại: ${res.blocked.join(', ')}. ` : ''}
          {expert && why.length ? `Lý do chọn: ${why.join('; ')}.` : ''}
        </Caption>
      ) : null}
      <NumTable table={table} caption="So sánh hiện tại và thử" emphasize={emphasize} />
      <Caption>Dòng in đậm là chỉ số thay đổi khi dùng thông số thử.</Caption>

      {weightRows.length ? (
        <section {...stylex.props(s.stack)} aria-label="Tỷ trọng hiện tại và thử">
          <Heading level={3}>Tỷ trọng từng mã: hiện tại và thử</Heading>
          <WeightCompareChart rows={weightRows} beforeName="Hiện tại" afterName="Thử" label="Tỷ trọng từng mã: hiện tại và theo thông số thử" />
        </section>
      ) : null}

      <section {...stylex.props(s.stack)} aria-label="Lệnh dự kiến">
        <Heading level={3}>Lệnh dự kiến nếu dùng thông số thử</Heading>
        {orders.length ? (
          <>
            <OrderTicketList orders={orders} label="Lệnh dự kiến theo thông số thử" />
            <Caption>
              Lô {res.lot} cổ phiếu, lệnh bán đứng trước lệnh mua. Tiền và cổ phiếu về tài khoản sau T+2.
              {res.cost_note ? ` Phí và thuế bán ước tính khoảng ${res.cost_note} đồng.` : ''}
            </Caption>
          </>
        ) : (
          <Text>Không cần đặt lệnh: giữ nguyên danh mục.</Text>
        )}
      </section>

      <section {...stylex.props(s.stack)} aria-label="Lưu hoặc xuất kết quả">
        <Heading level={3}>Lưu hoặc xuất kết quả</Heading>
        <div {...stylex.props(s.rowCenter)}>
          <Button label="Lưu làm thiết lập" variant="primary" icon={<Save size={16} strokeWidth={1.5} aria-hidden="true" />} onClick={onSave} />
        </div>
        <DownloadRow
          items={[
            {kind: 'xlsx', label: 'Tải Excel what-if', path: '/scenarios/whatif/export/xlsx', body: {setup, alt, simulate_at_data_date: simulate}},
            {kind: 'pdf', label: 'Tải PDF what-if', path: '/scenarios/whatif/export/pdf', body: {setup, alt, simulate_at_data_date: simulate}},
            {kind: 'csv', label: 'Tải CSV so sánh', path: '/scenarios/whatif/export/csv', body: {setup, alt, simulate_at_data_date: simulate}},
          ]}
        />
      </section>
    </div>
  );
}


const MC_STEPS = [1000, 5000, 10000, 20000];

type McProps = {
  data: ScenarioResult;
  expert: boolean;
  n: number;
  setN: (v: number) => void;
  dist: ScenarioParams['mc']['dist'];
  setDist: (v: ScenarioParams['mc']['dist']) => void;
  df: number;
  setDf: (v: number) => void;
  names: string[];
  setNames: (v: string[]) => void;
};

function McTab({data, expert, n, setN, dist, setDist, df, setDf, names, setNames}: McProps) {
  const mc = data.monte_carlo;
  const series = mc ? mc.names.filter((x) => mc.histograms[x]).map((x) => ({name: x, ...mc.histograms[x]!})) : [];
  return (
    <div {...stylex.props(s.stackLg)}>
      <div {...stylex.props(s.panel)}>
        <div {...stylex.props(s.row)}>
          <SegmentedControl label="Số lần mô phỏng" value={String(n)} onChange={(v: string) => setN(Number(v))}>
            {MC_STEPS.map((x) => (
              <SegmentedControlItem key={x} value={String(x)} label={fmtNum(x)} />
            ))}
          </SegmentedControl>
          {expert ? (
            <Selector label="Phân phối" options={['Chuẩn', 'Student-t (đuôi dày)']} value={dist} onChange={(v) => setDist(v as ScenarioParams['mc']['dist'])} width={220} />
          ) : null}
          {expert && dist !== 'Chuẩn' ? <NumField label="Bậc tự do t" value={df} onChange={setDf} min={3} max={30} step={1} width={140} /> : null}
        </div>
        <MultiSelector label="Kịch bản mô phỏng" options={data.scenarios} value={names} onChange={setNames} width="min(100%, 520px)" />
      </div>
      {mc && series.length ? (
        <>
          <section {...stylex.props(s.stack)} aria-label="Phân phối lãi lỗ">
            <Heading level={3}>Phân phối lãi/lỗ kỳ {data.horizon} phiên</Heading>
            <OverlayHistogramChart series={series} label={`Phân phối lãi lỗ kỳ ${data.horizon} phiên của ${series.map((x) => x.name).join(', ')}`} format={(v) => fmtNum(v / 1e6, 0) + ' tr'} />
            <Caption>Trục ngang là lãi/lỗ của danh mục, đơn vị triệu đồng (tr); trục dọc là số lần mô phỏng rơi vào khoảng đó.</Caption>
          </section>
          <NumTable table={expert ? mc.stats_fmt : pickColumns(mc.stats_fmt, ['Xác suất lỗ', 'VaR 95% (đồng)'])} caption="Chỉ số rủi ro Monte Carlo theo kịch bản" />
          <Caption>
            {expert
              ? `Lợi suất log từng mã kỳ H ~ ${mc.df === null ? 'chuẩn' : `Student-t bậc ${fmtNum(mc.df, 0)}`} đa biến (μ, Σ) của kịch bản; danh mục là tỷ trọng hệ luật chọn trong kịch bản đó; hạt giống cố định để tái lập. Giả định A70.`
              : 'Mô phỏng ngẫu nhiên nhiều lần diễn biến giá trong kỳ giữ, với danh mục hệ luật chọn cho từng kịch bản; chạy lại cho cùng kết quả.'}
          </Caption>
        </>
      ) : (
        <Notice tone="info" title="Chưa có kịch bản để mô phỏng">
          Chọn ít nhất một kịch bản có danh mục (không bị chặn) ở ô Kịch bản mô phỏng.
        </Notice>
      )}
    </div>
  );
}


function Summary({data, expert}: {data: ScenarioResult; expert: boolean}) {
  const first = data.pnl_base.slice(0, 4);
  const risk = expert ? data.risk_fmt : pickColumns(data.risk_fmt, ['Lợi suất kỳ vọng', 'VaR 95% (đồng)']);
  return (
    <div {...stylex.props(s.stackLg)}>
      <Caption>Kết quả bên dưới tổng hợp các kịch bản ở tab Sốc tham số và Stress lịch sử. Kết quả What-if tham số nằm trong tab của nó.</Caption>

      {first.length ? (
        <section {...stylex.props(s.stack)} aria-label="Danh mục gốc lãi lỗ bao nhiêu">
          <SectionTitle hint={`Nếu giữ nguyên danh mục khuyến nghị gốc mà kịch bản xảy ra (kỳ ${data.horizon} phiên).`}>Danh mục gốc sẽ lãi/lỗ bao nhiêu</SectionTitle>
          <KpiRow items={first.map((p) => ({label: p.name, value: `${p.value_fmt} đ`, delta: p.pct_fmt, vs: 'vốn', tone: signTone(p.value)}))} />
        </section>
      ) : null}

      <section {...stylex.props(s.stack)} aria-label="Quyết định theo kịch bản">
        <SectionTitle>Quyết định theo kịch bản</SectionTitle>
        <NumTable table={transpose(expert ? data.decision_table : data.decision_table_basic)} caption="Quyết định của hệ luật theo từng kịch bản" />
      </section>

      <section {...stylex.props(s.stack)} aria-label="Rủi ro theo kịch bản">
        <SectionTitle>Rủi ro theo kịch bản</SectionTitle>
        <NumTable table={risk} caption="Rủi ro theo từng kịch bản" />
        <Caption>VaR/CVaR 95% theo phân phối chuẩn của lợi suất kỳ H, số dương là mức lỗ (đồng). Mỗi kịch bản đánh giá danh mục do hệ luật chọn trong chính kịch bản đó.</Caption>
      </section>

      <section {...stylex.props(s.stack)} aria-label="Tỷ trọng quyết định so với gốc">
        <SectionTitle>Tỷ trọng quyết định so với gốc</SectionTitle>
        {data.weights_diff_fmt.rows.length ? <NumTable table={data.weights_diff_fmt} caption="Chênh lệch tỷ trọng so với kịch bản gốc" /> : <Text>Không có mã nào đổi tỷ trọng từ 0,5% trở lên so với gốc.</Text>}
      </section>

      <section {...stylex.props(s.stack)} aria-label="Danh mục gốc chịu từng kịch bản">
        <SectionTitle>Danh mục gốc chịu từng kịch bản</SectionTitle>
        {data.pnl_base.length ? (
          <>
            <HBarChart data={data.pnl_base.map((p) => ({name: p.name, value: p.pct}))} label="Lãi lỗ theo phần trăm vốn của danh mục gốc ở từng kịch bản" format={(v) => fmtPct(v, 2)} />
            <Caption>
              Nếu giữ nguyên danh mục khuyến nghị gốc (không tái cân bằng) mà kịch bản xảy ra: lãi/lỗ theo % vốn{expert ? ', lợi suất từng mã = e^μ − 1.' : '.'}
            </Caption>
          </>
        ) : (
          <Text>Chưa có kịch bản nào ngoài Gốc.</Text>
        )}
      </section>
    </div>
  );
}
