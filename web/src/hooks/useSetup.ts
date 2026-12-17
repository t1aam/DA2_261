import {useCallback, useSyncExternalStore} from 'react';
import type {LeverFields} from '../lib/levers';

export type Setup = {
  capital: number;
  profile: string;
  riskLambda: number;
  wMax: number;
  gMax: number;
  holdings: Record<string, number>;
  viewModel: 'B4' | 'B3' | 'none';
  levers?: LeverFields;
};

const KEY = 'dss.setup';
const listeners = new Set<() => void>();
let cache: {raw: string | null; value: Setup | null} = {raw: null, value: null};

function asSetup(v: unknown): Setup | null {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  const nums = ['capital', 'riskLambda', 'wMax', 'gMax'].every((k) => typeof o[k] === 'number' && Number.isFinite(o[k]));
  const h = o.holdings;
  const okHoldings = typeof h === 'object' && h !== null && !Array.isArray(h);
  return nums && okHoldings && typeof o.profile === 'string' && typeof o.viewModel === 'string' ? (o as Setup) : null;
}

function read(): Setup | null {
  let raw: string | null;
  try {
    raw = localStorage.getItem(KEY);
  } catch {
    return null;
  }
  if (raw === cache.raw) return cache.value;
  let value: Setup | null;
  try {
    value = raw ? asSetup(JSON.parse(raw)) : null;
  } catch {
    value = null;
  }
  cache = {raw, value};
  return value;
}

function subscribe(cb: () => void) {
  listeners.add(cb);
  window.addEventListener('storage', cb);
  return () => {
    listeners.delete(cb);
    window.removeEventListener('storage', cb);
  };
}

function write(setup: Setup | null) {
  try {
    if (setup) localStorage.setItem(KEY, JSON.stringify(setup));
    else localStorage.removeItem(KEY);
  } catch {
    // bộ nhớ trình duyệt bị chặn: không lưu được thiết lập
  }
  listeners.forEach((l) => l());
}

export function useSetup() {
  const setup = useSyncExternalStore(subscribe, read, () => null);
  const save = useCallback((s: Setup) => write(s), []);
  const reset = useCallback(() => write(null), []);
  return {setup, save, reset};
}
