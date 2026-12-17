export const LEVER_KEYS = ['tau', 'reject_cost', 'cvar_limit', 'dd_limit', 'turnover_warn', 'fee_rate'] as const;
export type LeverKey = (typeof LEVER_KEYS)[number];
export type LeverFields = {[K in LeverKey]?: number | null};
export type LeverValues = Record<LeverKey, number | 'auto'>;
export type LeverState = Record<LeverKey, number | null>;
export type LeverRanges = Record<LeverKey, {label: string; min: number; max: number}>;
export type LeverDefaults = {ranges: LeverRanges; defaults_by_profile: Record<string, LeverValues>};

export const LEVER_TEXT: Record<LeverKey, {expert: string; plain: string; help: string; step: number}> = {
  tau: {
    expert: 'τ (mức tin vào dự báo Black–Litterman)',
    plain: 'Mức tin vào dự báo',
    help: 'Thấp: bám danh mục thị trường. Cao: nghiêng theo dự báo của mô hình.',
    step: 0.005,
  },
  reject_cost: {
    expert: 'd (chi phí từ chối, quy tắc Chow)',
    plain: 'Mức tự động hoá của trợ lý Jev',
    help: 'd nhỏ thì hệ thống hay gắn "cần xem xét" hơn; chỉ ảnh hưởng khi hỏi Jev.',
    step: 0.05,
  },
  cvar_limit: {
    expert: 'Giới hạn CVaR95 (luật R12)',
    plain: 'Mức lỗ tối đa chấp nhận trong một kỳ',
    help: 'Trung bình của 5% kỳ xấu nhất; vượt mức này thì có cảnh báo.',
    step: 0.01,
  },
  dd_limit: {
    expert: 'Giới hạn drawdown (luật R14)',
    plain: 'Mức sụt giảm tối đa chấp nhận từ đỉnh',
    help: 'Vượt mức này thì có cảnh báo.',
    step: 0.01,
  },
  turnover_warn: {
    expert: 'Ngưỡng cảnh báo turnover (luật R10)',
    plain: 'Mức thay đổi danh mục thì cảnh báo',
    help: 'Tỷ lệ danh mục phải đổi trong một lần cân bằng; vượt mức này thì cảnh báo chi phí.',
    step: 0.05,
  },
  fee_rate: {
    expert: 'Phí giao dịch một chiều',
    plain: 'Phí mỗi lần mua hoặc bán',
    help: 'Thuế bán giữ nguyên theo quy định.',
    step: 0.0005,
  },
};

export function pickLevers(o: LeverFields | undefined): LeverFields {
  const out: LeverFields = {};
  if (!o) return out;
  for (const k of LEVER_KEYS) {
    const v = o[k];
    if (typeof v === 'number' && Number.isFinite(v)) out[k] = v;
  }
  return out;
}

const SAME = 1e-9;

export function explicitLevers(values: LeverState, defaults: LeverValues): LeverFields {
  const out: LeverFields = {};
  for (const k of LEVER_KEYS) {
    const v = values[k];
    const d = defaults[k];
    if (typeof v === 'number' && (d === 'auto' || Math.abs(v - d) > SAME)) out[k] = v;
  }
  return out;
}

export function effectiveLevers(o: LeverFields | undefined, defaults: LeverValues): LeverState {
  const out = {} as LeverState;
  for (const k of LEVER_KEYS) out[k] = typeof o?.[k] === 'number' ? (o[k] as number) : leverOrNull(defaults[k]);
  return out;
}

export const leverOrNull = (d: number | 'auto'): number | null => (d === 'auto' ? null : d);
