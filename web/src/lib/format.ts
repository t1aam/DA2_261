const LOCALE = 'vi-VN';

const nf = (digits: number) => new Intl.NumberFormat(LOCALE, {minimumFractionDigits: digits, maximumFractionDigits: digits});

export const fmtNum = (v: number, digits = 0) => nf(digits).format(v);

export const fmtNumMax = (v: number) => new Intl.NumberFormat(LOCALE, {maximumFractionDigits: 6}).format(v);

export const fmtPct = (v: number, digits = 1) => `${nf(digits).format(v * 100)}%`;

export const fmtDate = (iso: string) => {
  const d = new Date(`${iso}T00:00:00`);
  return Number.isNaN(d.getTime()) ? iso : new Intl.DateTimeFormat(LOCALE, {day: '2-digit', month: '2-digit', year: 'numeric'}).format(d);
};

export const fmtCell = (v: unknown) => {
  if (v === null || v === undefined || v === '') return '–';
  if (typeof v === 'number') return Number.isFinite(v) ? fmtNum(v, Number.isInteger(v) ? 0 : 2) : '–';
  if (typeof v === 'boolean') return v ? 'Có' : 'Không';
  return String(v);
};
