import type {CSSProperties} from 'react';

export const ACCENT = 'var(--color-data-categorical-blue)';
export const NEUTRAL_LINE = 'var(--color-text-secondary)';
export const GRID = 'var(--color-border)';
export const TICK = {fill: 'var(--color-text-secondary)', fontSize: 12};
export const MARGIN = {top: 8, right: 8, bottom: 0, left: 0};

export const tooltipProps = {
  contentStyle: {background: 'var(--color-background-popover)', border: `1px solid ${GRID}`, borderRadius: 8, boxShadow: 'none', fontSize: 12} as CSSProperties,
  labelStyle: {color: 'var(--color-text-secondary)'} as CSSProperties,
  itemStyle: {color: 'var(--color-text-primary)'} as CSSProperties,
};

export const tooltipFormatter = (format?: (v: number) => string) => (v: unknown) => (typeof v === 'number' && format ? format(v) : String(v));
