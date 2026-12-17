import type {Setup} from '../hooks/useSetup';
import {ApiError, api} from './client';
import type {Table} from './types';
import {pickLevers, type LeverFields} from '../lib/levers';

export type SetupIn = {
  capital: number;
  profile: string;
  risk_lambda: number;
  w_max: number;
  g_max: number;
  holdings: [string, number][];
  view_model: 'B4' | 'B3' | 'none';
} & LeverFields;

export const toSetupIn = (s: Setup): SetupIn => ({
  capital: s.capital,
  profile: s.profile,
  risk_lambda: s.riskLambda,
  w_max: s.wMax,
  g_max: s.gMax,
  holdings: Object.entries(s.holdings).filter(([, n]) => n > 0),
  view_model: s.viewModel,
  ...pickLevers(s.levers),
});

export const getDefaultSetup = (signal: AbortSignal) => api<{default: SetupIn}>('/setup/defaults', {signal}).then((r) => r.default);

export type DataModel = {
  status: {latest: string; lag: number; n_latest: number};
  kpis: {label: string; value: string; help: string | null}[];
  flag_rows: Table;
  flag_rows_basic: Table;
  ingestion: Table | null;
  ingestion_basic: Table | null;
  skill: {run_id: string; table: Table; as_of: string; basic: {model: string; label: string; as_of: string; kept: number; n: number}[]} | null;
  registry: Table | null;
  registry_basic: {model: string; trained_at: string; data_cutoff: string}[];
  jev_calls: Table | null;
  jev_total_usd_fmt: string;
};

export const getDataModel = (signal: AbortSignal) => api<DataModel>('/data-model', {signal});

export type HistPoint = {time: string; nav: number; pnl: number};

export type MonitorBody = {
  setup: SetupIn;
  cost: Record<string, number>;
  loss_pct: number;
  gain_pct: number;
  run_id: string | null;
  history: HistPoint[];
  live: boolean;
};

export type IntradayRec = {
  error?: string;
  note: string;
  portfolio?: string | null;
  status?: string;
  source?: string;
  ms?: number;
  jev_mode?: 'OFF' | 'SHADOW' | 'ENFORCE';
  jev_status?: 'OFF' | 'CALLED' | 'REUSED' | 'UNAVAILABLE' | 'IDLE';
  jev_ms?: number | null;
  rule_portfolio?: string | null;
  weights?: {ticker: string; current: number; target: number}[];
  orders?: {ticker: string; side: 'BUY' | 'SELL'; shares: number; value: number}[];
};

export type MonitorSnapshot = {
  as_of: string;
  target_ok: boolean;
  is_live: boolean;
  when_fmt: string;
  source: string;
  warning: string | null;
  vn30_text: string;
  nav: number;
  cash: number;
  pnl: number;
  delta: number | null;
  positions: Table;
  curve60: Table | null;
  drift: Table | null;
  alerts: {level: string; message: string}[];
  light: 'Xanh' | 'Vàng' | 'Đỏ';
  light_text: string;
  drift_threshold: number;
  w_max: number;
  g_max: number;
  history: HistPoint[];
  history_chart: Table | null;
  history_status: 'chart' | 'flat' | 'wait' | 'none';
  history_note: string;
  intraday: IntradayRec | null;
};

export const postMonitor = (body: MonitorBody, signal: AbortSignal) => api<MonitorSnapshot>('/monitor', {method: 'POST', body, signal});

export async function downloadMonitor(kind: 'xlsx' | 'csv', body: MonitorBody): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`/api/monitor/export/${kind}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  } catch {
    throw new ApiError('Không kết nối được máy chủ phân tích để xuất file.', 0);
  }
  if (!res.ok) throw new ApiError(`Không xuất được file (lỗi ${res.status}). Thử lại sau ít phút.`, res.status);
  const name = /filename="([^"]+)"/.exec(res.headers.get('Content-Disposition') ?? '')?.[1] ?? `theo_doi.${kind}`;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

export type AssistantStatus = {
  live: boolean;
  reason: string | null;
  spent_fmt: string;
  budget_fmt: string;
  model: string | null;
  quick: Record<string, string>;
};

export const getAssistantStatus = (signal: AbortSignal) => api<AssistantStatus>('/assistant/status', {signal});

export type ChatMsg = {role: 'user' | 'assistant'; content: string};

export type AssistantReply = {
  role: 'assistant';
  content: string;
  tools: string[];
  unverified: string[];
  usd?: number;
  rounds?: number;
  offline: boolean;
  jev_kind?: string;
  jev_p?: number;
  live: boolean;
  conversation_id: string;
};

export const askAssistant = (body: {setup: SetupIn; question?: string; quick?: string; history: ChatMsg[]; conversation_id?: string}) => api<AssistantReply>('/assistant/ask', {method: 'POST', body});
