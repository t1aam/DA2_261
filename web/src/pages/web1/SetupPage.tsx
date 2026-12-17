import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import * as stylex from '@stylexjs/stylex';
import {Trash2, Plus, Save} from 'lucide-react';
import {Button} from '@astryxdesign/core/Button';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {NumField} from '../../components/NumField';
import {LeverFields} from '../../components/LeverFields';
import {RadioList, RadioListItem} from '@astryxdesign/core/RadioList';
import {Selector} from '@astryxdesign/core/Selector';
import {Text} from '@astryxdesign/core/Text';
import {spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {PageHeader} from '../../components/PageHeader';
import {KpiRow} from '../../components/KpiRow';
import {Notice} from '../../components/Notice';
import {DataState} from '../../components/DataState';
import {useAsync} from '../../hooks/useAsync';
import {useMode} from '../../hooks/useMode';
import {useSetup} from '../../hooks/useSetup';
import {errorMessage} from '../../api/client';
import {fmtNum, fmtPct} from '../../lib/format';
import {LEVER_KEYS, LEVER_TEXT, effectiveLevers, explicitLevers, leverOrNull, type LeverKey} from '../../lib/levers';
import {checkSetup, getMarketInfo, suggestProfile, type Defaults, type MarketInfo, type SetupCheck, type SetupDto} from '../../api/web1';
import {Glossary, PageSkeleton, Section, Stack, dtoToSetup, useEffectiveSetup} from './shared';

const s = stylex.create({
  grid: {
    display: 'grid',
    gridTemplateColumns: {default: 'minmax(0, 3fr) minmax(0, 2fr)', '@media (max-width: 900px)': 'minmax(0, 1fr)'},
    gap: spacingVars['--spacing-8'],
    alignItems: 'start',
  },
  col: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-4'], minWidth: 0},
  fields: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-4'], paddingBlock: spacingVars['--spacing-3']},
  holdRow: {
    display: 'grid',
    gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr) auto',
    gap: spacingVars['--spacing-3'],
    alignItems: 'end',
    '@media (max-width: 520px)': {gridTemplateColumns: 'minmax(0, 1fr) auto', rowGap: spacingVars['--spacing-2']},
  },
  actions: {display: 'flex', flexWrap: 'wrap', gap: spacingVars['--spacing-3'], alignItems: 'center'},
  q: {paddingBlock: spacingVars['--spacing-3']},
});

type Row = {id: number; ticker: string; shares: number | null};
type Checked = {key: string; result: SetupCheck | null; error: string | null};

const fmtRatio = (v: number) => new Intl.NumberFormat('vi-VN', {minimumFractionDigits: 2, maximumFractionDigits: 3}).format(v);
const blank = (n: number | null) => n === null || Number.isNaN(n);
const errOf = (errs: Record<string, string[]>, f: string) => (errs[f]?.length ? {type: 'error' as const, message: errs[f].join(' ')} : undefined);

const capitalize = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);

function Questions({profiles, questions, onUse}: {profiles: Defaults['profiles']; questions: Defaults['questions']; onUse: (p: string) => void}) {
  const [answers, setAnswers] = useState<(string | null)[]>(() => questions.map(() => null));
  const complete = answers.every((a) => a !== null);
  const fetcher = useCallback(() => (complete ? suggestProfile(answers.map(Number)) : Promise.resolve(null)), [complete, answers]);
  const sug = useAsync(fetcher);
  return (
    <Collapsible defaultIsOpen={false} trigger={<Text weight="medium">Chưa biết chọn hồ sơ nào? Trả lời vài câu hỏi</Text>}>
      <div {...stylex.props(s.col, s.q)}>
        {questions.map((q, i) => (
          <RadioList key={q.question} label={q.question} htmlName={`q${i}`} value={answers[i] ?? ''} onChange={(v) => setAnswers((a) => a.map((x, j) => (j === i ? v : x)))}>
            {q.options.map((o, k) => (
              <RadioListItem key={o} value={String(k)} label={o} />
            ))}
          </RadioList>
        ))}
        {!complete ? (
          <Text color="secondary">Trả lời đủ các câu để nhận gợi ý hồ sơ.</Text>
        ) : sug.status === 'ready' && sug.data ? (
          <>
            <Text>
              Gợi ý: hồ sơ <b>{sug.data.profile}</b> ({profiles[sug.data.profile]?.text ?? sug.data.text}). Đây chỉ là gợi ý, bạn vẫn có thể chọn hồ sơ khác ở ô bên dưới.
            </Text>
            <div {...stylex.props(s.actions)}>
              <Button label="Dùng hồ sơ gợi ý" variant="secondary" size="sm" onClick={() => onUse(sug.data!.profile)} />
            </div>
          </>
        ) : sug.status === 'error' ? (
          <Text color="secondary">{sug.error}</Text>
        ) : null}
      </div>
    </Collapsible>
  );
}

function Form({defaults, info, base, saved}: {defaults: Defaults; info: MarketInfo; base: SetupDto; saved: boolean}) {
  const {expert} = useMode();
  const {setup: savedSetup, save} = useSetup();
  const nextId = useRef(1000);
  const [profile, setProfile] = useState(base.profile);
  const [capital, setCapital] = useState<number | null>(base.capital);
  const [lam, setLam] = useState<number | null>(base.risk_lambda);
  const [wMax, setWMax] = useState<number | null>(base.w_max);
  const [gMax, setGMax] = useState<number | null>(base.g_max);
  const [viewModel, setViewModel] = useState<SetupDto['view_model']>(base.view_model);
  const [lv, setLv] = useState<Record<LeverKey, number | null>>(() => effectiveLevers(base, defaults.levers.defaults_by_profile[base.profile]!));
  const lvDefaults = defaults.levers.defaults_by_profile[profile]!;
  const [rows, setRows] = useState<Row[]>(() => base.holdings.map(([ticker, shares], id) => ({id, ticker, shares})));
  const [justSaved, setJustSaved] = useState(false);
  const [checked, setChecked] = useState<Checked | null>(null);

  const members = useMemo(() => info.tickers.filter((t) => t.member), [info]);
  const options = useMemo(() => {
    const have = new Set(members.map((m) => m.ticker));
    const extra = rows.filter((r) => r.ticker && !have.has(r.ticker)).map((r) => ({value: r.ticker, label: r.ticker}));
    return [...members.map((m) => ({value: m.ticker, label: m.ticker, description: m.sector ?? undefined})), ...extra];
  }, [members, rows]);

  const local = useMemo(() => {
    const e: Record<string, string[]> = {};
    const add = (f: string, m: string) => (e[f] ??= []).push(m);
    if (blank(capital)) add('capital', 'Vốn phải là số dương.');
    if (blank(lam)) add('lam', 'λ phải là một số.');
    if (blank(wMax)) add('w_max', 'w_max phải là một số.');
    if (blank(gMax)) add('g_max', 'g_max phải là một số.');
    LEVER_KEYS.forEach((k) => blank(lv[k]) && add(k, `${LEVER_TEXT[k].plain} phải là một số.`));
    rows.forEach((r, k) => {
      if (!r.ticker && blank(r.shares)) return;
      if (!r.ticker) add('holdings', `Dòng ${k + 1}: thiếu mã cổ phiếu.`);
      else if (blank(r.shares)) add('holdings', `${r.ticker}: số cổ phiếu phải là một số.`);
    });
    return e;
  }, [capital, lam, wMax, gMax, rows, lv]);

  const dto = useMemo<SetupDto | null>(() => {
    if (Object.keys(local).length) return null;
    return {
      capital: capital as number,
      profile,
      risk_lambda: lam as number,
      w_max: wMax as number,
      g_max: gMax as number,
      holdings: rows.filter((r) => r.ticker).map((r) => [r.ticker, r.shares as number]),
      view_model: viewModel,
      ...explicitLevers(lv, lvDefaults),
    };
  }, [local, capital, profile, lam, wMax, gMax, rows, viewModel, lv, lvDefaults]);
  const key = dto ? JSON.stringify(dto) : '';

  useEffect(() => {
    if (!dto) return;
    const ctl = new AbortController();
    const t = setTimeout(() => {
      checkSetup(dto, ctl.signal).then(
        (result) => setChecked({key, result, error: null}),
        (e: unknown) => {
          if (!ctl.signal.aborted) setChecked({key, result: null, error: errorMessage(e)});
        },
      );
    }, 350);
    return () => {
      clearTimeout(t);
      ctl.abort();
    };
  }, [dto, key]);

  const current = checked && checked.key === key ? checked : null;
  const serverErrs = current?.result && !current.result.ok ? current.result.errors : {};
  const errs = {...serverErrs, ...local};
  const hasErr = Object.keys(errs).length > 0;
  const canSave = !!dto && !!current?.result?.ok;
  const result = current?.result?.ok ? current.result : null;

  const onProfile = (p: string) => {
    setProfile(p);
    const same = p === base.profile;
    setLam(same ? base.risk_lambda : defaults.profiles[p]!.risk_lambda);
    setGMax(same ? base.g_max : defaults.profiles[p]!.g_max);
    const d = defaults.levers.defaults_by_profile[p]!;
    const own = effectiveLevers(base, defaults.levers.defaults_by_profile[base.profile]!);
    setLv((v) => ({...v, cvar_limit: same ? own.cvar_limit : leverOrNull(d.cvar_limit), dd_limit: same ? own.dd_limit : leverOrNull(d.dd_limit)}));
    setJustSaved(false);
  };
  const touch = <T,>(set: (v: T) => void) => (v: T) => {
    set(v);
    setJustSaved(false);
  };
  const setRow = (id: number, patch: Partial<Row>) => {
    setRows((rs) => rs.map((r) => (r.id === id ? {...r, ...patch} : r)));
    setJustSaved(false);
  };
  const addRow = () => setRows((rs) => [...rs, {id: nextId.current++, ticker: '', shares: null}]);

  const onSave = () => {
    if (!result?.setup) return;
    save(dtoToSetup(result.setup));
    setJustSaved(true);
  };

  const profText = defaults.profiles[profile]?.text ?? profile;
  const leverFields = (
    <LeverFields
      values={lv}
      defaults={lvDefaults}
      ranges={defaults.levers.ranges}
      expert={expert}
      errors={errs}
      onChange={(k, v) => {
        setLv((x) => ({...x, [k]: v}));
        setJustSaved(false);
      }}
      onReset={() => {
        setLv(effectiveLevers(undefined, lvDefaults));
        setJustSaved(false);
      }}
    />
  );
  const limitFields = (
    <div {...stylex.props(s.fields)}>
      <NumField
        label={expert ? 'λ (hệ số ngại rủi ro)' : 'Mức ngại rủi ro λ (càng lớn càng thận trọng)'}
        value={lam}
        onChange={touch(setLam)}
        hasClear
        step={0.5}
        formatValue={(v) => fmtNum(v, 1)}
        status={errOf(errs, 'lam')}
      />
      <NumField
        label={expert ? 'w_max (tỷ trọng tối đa mỗi mã)' : 'Tỷ trọng tối đa mỗi mã (0,20 = 20%)'}
        value={wMax}
        onChange={touch(setWMax)}
        hasClear
        step={0.01}
        formatValue={fmtRatio}
        status={errOf(errs, 'w_max')}
      />
      <NumField
        label={expert ? 'g_max (tỷ trọng tối đa mỗi ngành)' : 'Tỷ trọng tối đa mỗi ngành (0,40 = 40%)'}
        value={gMax}
        onChange={touch(setGMax)}
        hasClear
        step={0.05}
        formatValue={fmtRatio}
        status={errOf(errs, 'g_max')}
      />
    </div>
  );

  return (
    <Stack>
      {!expert ? <Questions profiles={defaults.profiles} questions={defaults.questions} onUse={onProfile} /> : null}

      <div {...stylex.props(s.grid)}>
        <div {...stylex.props(s.col)}>
          <Selector label="Hồ sơ nhà đầu tư" options={Object.keys(defaults.profiles)} value={profile} onChange={onProfile} status={errOf(errs, 'profile')} />
          <NumField
            label="Vốn"
            units="đồng"
            value={capital}
            onChange={touch(setCapital)}
            hasClear
            step={1e7}
            formatValue={(v) => fmtNum(v)}
            status={errOf(errs, 'capital')}
          />
          {expert ? (
            limitFields
          ) : (
            <Collapsible defaultIsOpen={false} trigger={<Text weight="medium">Tuỳ chỉnh giới hạn (không bắt buộc)</Text>}>{limitFields}</Collapsible>
          )}
          <Collapsible key={String(expert)} defaultIsOpen={expert} trigger={<Text weight="medium">Tham số nâng cao{expert ? '' : ' (không bắt buộc)'}</Text>}>
            <Text as="p" color="secondary">
              Các tham số này chỉ đổi cách tính sau khi có dự báo, không huấn luyện lại mô hình; để mặc định nếu chưa chắc.
            </Text>
            {leverFields}
          </Collapsible>
          {expert ? (
            <RadioList label="Nguồn nhận định cho trang 3 đến 5" htmlName="view_model" orientation="horizontal" value={viewModel} onChange={touch((v: string) => setViewModel(v as SetupDto['view_model']))}>
              {Object.entries(defaults.view_models).map(([k, v]) => (
                <RadioListItem key={k} value={k} label={v} />
              ))}
            </RadioList>
          ) : null}
          {errs.view_model ? (
            <Notice tone="bad" title="Nguồn nhận định chưa hợp lệ">
              {errs.view_model.join(' ')}
            </Notice>
          ) : null}
        </div>

        <div {...stylex.props(s.col)}>
          <Notice tone="info" title={`Hồ sơ ${profile}`}>
            {capitalize(profText)}
            <br />
            Tối đa {blank(wMax) ? '–' : fmtPct(wMax as number, 0)} vốn vào một mã, {blank(gMax) ? '–' : fmtPct(gMax as number, 0)} vào một ngành. Mức ngại rủi ro λ = {blank(lam) ? '–' : fmtNum(lam as number, 1)}
          </Notice>
          {result && result.holdings_value_fmt && dto && dto.holdings.length ? (
            <KpiRow items={[{label: 'Giá trị cổ phiếu đang giữ (đồng)', value: result.holdings_value_fmt}, {label: 'Tiền mặt còn lại (đồng)', value: result.cash_fmt ?? '–'}]} />
          ) : null}
        </div>
      </div>

      <Section title="Cổ phiếu đang giữ">
        <Text as="p" color="secondary">
          Chọn mã thuộc rổ VN30 và nhập số cổ phiếu; để trống nếu chưa giữ gì. Giá trị tính theo giá đóng cửa phiên {info.as_of_fmt}.
        </Text>
        <div {...stylex.props(s.col)}>
          {rows.length === 0 ? (
            <Text color="secondary">Chưa giữ cổ phiếu nào. Chọn Thêm dòng để nhập mã đầu tiên.</Text>
          ) : (
            rows.map((r, k) => (
              <div key={r.id} {...stylex.props(s.holdRow)}>
                <Selector label={k === 0 ? 'Mã' : `Mã (dòng ${k + 1})`} options={options} hasSearch value={r.ticker || undefined} placeholder="Chọn mã" onChange={(v) => setRow(r.id, {ticker: v})} />
                <NumField label={k === 0 ? 'Số cổ phiếu' : `Số cổ phiếu (dòng ${k + 1})`} value={r.shares} onChange={(v) => setRow(r.id, {shares: v})} hasClear isIntegerOnly min={0} step={100} formatValue={(v) => fmtNum(v)} />
                <Button label={`Xoá dòng ${k + 1}`} isIconOnly icon={<Trash2 size={16} strokeWidth={1.5} />} variant="ghost" onClick={() => setRows((rs) => rs.filter((x) => x.id !== r.id))} />
              </div>
            ))
          )}
          <div {...stylex.props(s.actions)}>
            <Button label="Thêm dòng" variant="secondary" size="sm" icon={<Plus size={16} strokeWidth={1.5} />} onClick={addRow} isDisabled={rows.length >= defaults.limits.max_holdings} />
          </div>
          {errs.holdings ? (
            <Notice tone="bad" title="Danh mục đang giữ chưa hợp lệ">
              <ul>
                {errs.holdings.map((m) => (
                  <li key={m}>{m}</li>
                ))}
              </ul>
            </Notice>
          ) : null}
        </div>
      </Section>

      {hasErr ? (
        <Notice tone="warn" title="Chưa lưu được thiết lập">
          Sửa các lỗi ở trên để lưu; các trang 3 đến 5 tiếp tục dùng thiết lập đã lưu trước đó (hoặc mặc định).
        </Notice>
      ) : null}
      {current?.error ? (
        <Notice tone="bad" title="Không kiểm tra được thiết lập">
          {current.error}
        </Notice>
      ) : null}

      <div {...stylex.props(s.actions)}>
        <Button label="Lưu thiết lập" variant="primary" icon={<Save size={16} strokeWidth={1.5} />} isDisabled={!canSave} onClick={onSave} />
        {dto && !current && !hasErr ? <Text color="secondary">Đang kiểm tra…</Text> : null}
      </div>
      {justSaved ? (
        <Notice
          tone="ok"
          title="Đã lưu thiết lập"
          actions={
            <div {...stylex.props(s.actions)}>
              <Button label="Xem Phương án danh mục" variant="secondary" size="sm" href="/phuong-an" />
              <Button label="Chạy Khuyến nghị" variant="secondary" size="sm" href="/khuyen-nghi" />
            </div>
          }>
          Tiếp theo: xem Phương án danh mục hoặc chạy Khuyến nghị.
        </Notice>
      ) : saved && savedSetup ? (
        <Text color="secondary" as="p">
          Thiết lập đã lưu: hồ sơ {savedSetup.profile}, vốn {fmtNum(savedSetup.capital)} đồng, {Object.keys(savedSetup.holdings).length} mã đang giữ.
        </Text>
      ) : null}
    </Stack>
  );
}

export function SetupPage() {
  const eff = useEffectiveSetup();
  const fetchInfo = useCallback((signal: AbortSignal) => getMarketInfo(signal), []);
  const info = useAsync(fetchInfo);
  const failed = eff.state.status === 'error' ? eff.state : info.status === 'error' ? info : null;
  const asOf = info.status === 'ready' ? info.data.as_of_fmt : null;
  return (
    <>
      <PageHeader title="Thiết lập" lead={`${asOf ? `Dữ liệu phiên ${asOf}. ` : ''}Vốn là tổng tài sản gồm tiền mặt và cổ phiếu đang giữ.`} />
      {failed ? (
        <DataState state={failed} empty={{title: '', description: ''}}>
          {() => null}
        </DataState>
      ) : eff.state.status === 'ready' && info.status === 'ready' ? (
        <>
          <Form defaults={eff.state.data.defaults} info={info.data} base={eff.state.data.setup} saved={eff.state.data.saved} />
          <Glossary terms={['λ', 'Luật cứng']} />
        </>
      ) : (
        <PageSkeleton kpis={0} blocks={2} />
      )}
    </>
  );
}
