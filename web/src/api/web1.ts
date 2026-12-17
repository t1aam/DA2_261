import {api} from './client';
import type {Table} from './types';
import type {LeverDefaults, LeverFields} from '../lib/levers';

export type Period = 'W' | 'M' | 'Q';
export const PERIODS: Record<Period, string> = {W: 'Tuần', M: 'Tháng', Q: 'Quý'};

export type NamedValue = {name: string; value: number | null; fmt: string};

export type Overview = {
  period: Period;
  period_label: string;
  period_start_fmt: string;
  period_end_fmt: string;
  status: {latest_fmt: string; lag: number; locked: boolean; n_latest: number; flag_counts: Table};
  kpis: {label: string; value: string; help: string | null}[];
  expert_table: Table;
  index_chart: Table;
  sector_return: NamedValue[];
  top_gain: NamedValue[];
  top_loss: NamedValue[];
};

export const getOverview = (period: Period, signal: AbortSignal) => api<Overview>(`/market/overview?period=${period}`, {signal});

export type MarketInfo = {
  as_of_fmt: string;
  tickers: {ticker: string; sector: string | null; last_price: number | null; member: boolean; tradable: boolean}[];
};
export const getMarketInfo = (signal: AbortSignal) => api<MarketInfo>('/market/info', {signal});

export type SetupDto = {
  capital: number;
  profile: string;
  risk_lambda: number;
  w_max: number;
  g_max: number;
  holdings: [string, number][];
  view_model: 'B4' | 'B3' | 'none';
} & LeverFields;

export type Defaults = {
  profiles: Record<string, {risk_lambda: number; g_max: number; text: string}>;
  default: SetupDto;
  defaults_by_profile: Record<string, SetupDto>;
  questions: {question: string; options: string[]}[];
  limits: {max_capital: number; lambda_max: number; max_holdings: number};
  levers: LeverDefaults;
  view_models: Record<string, string>;
  glossary: Record<string, string>;
};
export const getDefaults = (signal: AbortSignal) => api<Defaults>('/setup/defaults', {signal});

export const suggestProfile = (answers: number[]) => api<{profile: string; text: string}>('/setup/suggest-profile', {method: 'POST', body: {answers}});

export type SetupCheck = {
  ok: boolean;
  errors: Record<string, string[]>;
  setup: SetupDto | null;
  holdings_value_fmt?: string;
  cash_fmt?: string;
  capital_fmt?: string;
};
export const checkSetup = (setup: SetupDto, signal: AbortSignal) => api<SetupCheck>('/setup/check', {method: 'POST', body: setup, signal});

export type Candidates = {
  as_of_fmt: string;
  profile: string;
  w_max: number;
  g_max: number;
  view_note: string;
  has_view: boolean;
  horizon: number;
  labels: Record<string, string>;
  candidates: {name: string; label: string; passed_hard_rules: boolean; metrics: {exp_ret_h: number; vol_h: number}}[];
  table_expert: Table;
  table_basic: Table;
  violating: string[];
  violations: {rule: string; candidate: string; message: string}[];
  weights: Table;
  frontier: {curve: Table; corners: Table; points: Record<string, {vol: number; ret: number}>} | null;
  frontier_error: string | null;
};
export const getCandidates = (setup: SetupDto, withFrontier: boolean, signal: AbortSignal) =>
  api<Candidates>(`/portfolio/candidates?with_frontier=${withFrontier}`, {method: 'POST', body: {setup}, signal});
