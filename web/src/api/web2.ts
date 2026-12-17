import {api, ApiError} from './client';
import type {Table} from './types';
import type {LeverDefaults, LeverFields} from '../lib/levers';


export type SetupBody = {
  capital: number;
  profile: string;
  risk_lambda: number;
  w_max: number;
  g_max: number;
  holdings: [string, number][];
  view_model: 'B4' | 'B3' | 'none';
} & LeverFields;

export type SetupDefaults = {
  profiles: Record<string, {risk_lambda: number; g_max: number; text: string}>;
  levers: LeverDefaults;
  default: SetupBody;
  glossary: Record<string, string>;
};
export const getDefaults = (signal?: AbortSignal) => api<SetupDefaults>('/setup/defaults', {signal});


export type ShockRow = {kind: 'Mã' | 'Ngành' | 'VN30'; target: string; shock_pct: number};
export type ScenarioParams = {
  simulate_at_data_date: boolean;
  shock_ix_pct: number;
  sector: string | null;
  shock_sec_pct: number;
  combined: ShockRow[];
  vol_mult: number;
  corr_pull: number;
  manual: {ticker: string; q_pct: number}[];
  hist_periods: string[] | null;
  mc: {n: number; dist: 'Chuẩn' | 'Student-t (đuôi dày)'; df: number; names: string[] | null};
};

export type ScenarioResult = {
  as_of: string;
  as_of_fmt: string;
  latest: string;
  lag: number;
  simulated: boolean;
  horizon: number;
  nav: number;
  profile: string;
  view_note: string;
  tickers: string[];
  sectors: string[];
  sector: string;
  periods_available: string[];
  errors: string[];
  warnings: string[];
  notes: Record<string, string>;
  scenarios: string[];
  shock_loss: {value: number; shock_pct: number; nav_fmt: string; loss_fmt: string; direction: string; index_direction: string; shock_abs_fmt: string};
  pnl_base: {name: string; value: number; pct: number; value_fmt: string; pct_fmt: string}[];
  decision_table: Table;
  decision_table_basic: Table;
  risk: Table;
  risk_fmt: Table;
  weights: Table;
  weights_diff_fmt: Table;
  history_rows: Table | null;
  monte_carlo: null | {
    names: string[];
    n: number;
    dist: string;
    df: number | null;
    stats_fmt: Table;
    histograms: Record<string, {edges: number[]; counts: number[]}>;
  };
};

export const analyzeScenarios = (setup: SetupBody, p: ScenarioParams, signal?: AbortSignal) =>
  api<ScenarioResult>('/scenarios/analyze', {method: 'POST', body: {setup, ...p}, signal});

export type WhatIfAlt = {profile: string; risk_lambda: number; w_max: number; g_max: number} & LeverFields;
export type WhatIfResult = {
  as_of: string;
  horizon: number;
  changed: {label: string; old: string; new: string}[];
  same: boolean;
  errors: Record<string, string[]>;
  ms?: number;
  ms_ctx?: number;
  ms_eval?: number;
  cards?: {
    portfolio: string;
    portfolio_now: string;
    portfolio_try_long: string;
    portfolio_now_long: string;
    ret: string;
    ret_delta: string | null;
    var: string;
    var_delta: string | null;
    n_orders: string;
    n_orders_delta: string | null;
  };
  blocked?: string[];
  why?: string[];
  table?: Table;
  table_basic?: Table;
  weights?: Table;
  orders?: Table;
  lot?: number;
  cost_note?: string | null;
};
export const whatIf = (setup: SetupBody, alt: WhatIfAlt, simulate: boolean, signal?: AbortSignal) =>
  api<WhatIfResult>('/scenarios/whatif', {method: 'POST', body: {setup, alt, simulate_at_data_date: simulate}, signal});


export type RecOrder = {ticker: string; side: 'BUY' | 'SELL'; side_vi: 'Mua' | 'Bán'; shares: number; est_value: number; shares_fmt: string; value_fmt: string};
export type Approval = {decision: 'APPROVE' | 'SKIP'; approved_at: string} | null;
export type RecResult = {
  persisted: boolean;
  run_id: string | null;
  as_of: string;
  as_of_fmt: string;
  seconds: number;
  profile: string;
  nav: number;
  nav_fmt: string;
  view_note: string;
  has_view: boolean;
  levers?: {key: string; label: string; value: number; value_fmt: string; custom: boolean}[];
  lot: number;
  horizon: number;
  decision: {status: string; source: string; action: string; action_vi: string; portfolio: string; portfolio_vi: string; needs_review: boolean};
  blocked: boolean;
  blocked_text: string | null;
  card: {kind: 'ok' | 'info' | 'warn' | 'bad'; key: string; value: string; sub: string} | null;
  kpis: {label: string; value: string; help: string}[] | null;
  explain: string;
  explain_plain: string;
  facts: {hard_ids: string[]; n_warn: number};
  light?: {label: string; text: string; kind: string | null};
  judge_table: {label: string; value: string}[];
  warnings: {rule: string; candidate: string; message: string}[];
  orders: RecOrder[];
  adjust_notes: string[];
  news_alerts: {tickers: string[]; n_news: number; n_labeled: number; error?: string;
    items: {ticker: string; published_at: string; title: string; url: string; link: string | null; p_bad: number | null}[]};
  weights: null | {mode: 'all_cash'} | {mode: 'unchanged'; table_fmt: Table; cash_fmt: string; table: Table; cash: number} | {mode: 'change'; table: Table; table_fmt: Table};
  approval: Approval;
};

export const previewRec = (setup: SetupBody, signal?: AbortSignal) => api<RecResult>('/recommendation/preview', {method: 'POST', body: {setup}, signal});
export const runRec = (setup: SetupBody) => api<RecResult>('/recommendation/run', {method: 'POST', body: {setup}});
export const getRec = (runId: string, signal?: AbortSignal) => api<RecResult>(`/recommendation/${encodeURIComponent(runId)}`, {signal});
export const setApproval = (runId: string, decision: 'APPROVE' | 'SKIP') =>
  api<{run_id: string; approval: Approval}>(`/recommendation/${encodeURIComponent(runId)}/approval`, {method: 'POST', body: {decision}});

export type JevStatus = {allowed: boolean; reason: string | null; spent_usd: number | null; budget_usd: number | null; message: string | null};
export const jevStatus = (signal?: AbortSignal) => api<JevStatus>('/recommendation/jev/status', {signal});

export type JevAnswer =
  | {answered: false; message: string; seconds: number; usd: number}
  | {
      answered: true;
      jev_action: string;
      jev_portfolio: string;
      judge: string;
      if_applied: string;
      applied_source: string;
      rules_portfolio: string;
      same_as_rules: boolean;
      confidence: {action: string; action_calibrated: string | null; portfolio: string; theta_hi: string};
      probabilities: Record<string, {choice: string; label: string; p: number; fmt: string}[]>;
      extra: Record<string, string>;
      reasons: string;
      seconds: number;
      usd: number;
      n_calls: number;
      n_cache: number;
      model: string | null;
      jev_run_id: string;
    };
export const askJev = (setup: SetupBody, runId: string) => api<JevAnswer>('/recommendation/jev/ask', {method: 'POST', body: {setup, run_id: runId}});


export type BacktestRuns = {runs: Table | null; default: number | null; message: string | null};
export const getBacktestRuns = (signal?: AbortSignal) => api<BacktestRuns>('/backtest/runs', {signal});

export type MetricKey = 'ann_return' | 'sharpe' | 'mdd' | 'final_nav';
export type BacktestRun = {
  run_id: string;
  created_at: string;
  git_commit: string;
  seed: number | null;
  end: string | null;
  end_fmt: string | null;
  jev_mode: string | null;
  historical: boolean;
  strategies: {code: string; label: string}[];
  performance: Record<string, Record<MetricKey, {value: number | null; fmt: string}>>;
  nav: Table | null;
  drawdown: Table | null;
  universe_note: string;
  basic_table: Table;
  expert_tables: Record<string, Table>;
  has_metrics_xlsx: boolean;
};
export const getBacktestRun = (id: string, signal?: AbortSignal) => api<BacktestRun>(`/backtest/runs/${encodeURIComponent(id)}`, {signal});


export async function downloadFile(path: string, body?: unknown): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? undefined : {'Content-Type': 'application/json'},
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError('Không kết nối được máy chủ phân tích. Hãy chạy máy chủ API rồi thử lại.', 0);
  }
  if (!res.ok) {
    let message = `Không tạo được file (máy chủ trả lỗi ${res.status}). Thử lại sau ít phút.`;
    try {
      const d = (await res.json()) as {detail?: unknown};
      if (typeof d.detail === 'string') message = d.detail;
    } catch {
      // thân phản hồi không phải JSON: giữ thông điệp mặc định
    }
    throw new ApiError(message, res.status);
  }
  const name = /filename="([^"]+)"/.exec(res.headers.get('Content-Disposition') ?? '')?.[1] ?? 'tai-ve';
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
