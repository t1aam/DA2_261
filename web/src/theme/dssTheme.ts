import {defineTheme} from '@astryxdesign/core/theme';
import {neutralTheme} from '@astryxdesign/theme-neutral';
import {accent, accentMuted, hairline, ink, semantic as s} from './tokens';

export const colorModes = ['light'] as const;

export const dssTheme = defineTheme({
  name: 'dss',
  extends: neutralTheme,
  typography: {
    scale: {base: 14, ratio: 1.2},
    body: {
      family: 'Be Vietnam Pro',
      fallbacks: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
    },
    heading: {
      family: 'Be Vietnam Pro',
      fallbacks: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
      weights: {1: 'semibold', 2: 'semibold', 3: 'semibold', 4: 'semibold'},
    },
    code: {
      family: 'ui-monospace',
      fallbacks: '"SF Mono", Monaco, Consolas, "Liberation Mono", "Courier New", monospace',
    },
  },
  tokens: {
    '--color-background-body': ink[0],
    '--color-background-surface': ink[0],
    '--color-background-card': ink[0],
    '--color-background-popover': ink[0],
    '--color-background-muted': ink[100],

    '--color-accent': accent,
    '--color-accent-muted': accentMuted,
    '--color-on-accent': ink[0],
    '--color-text-accent': accent,
    '--color-icon-accent': accent,
    '--color-neutral': ink[100],

    '--color-text-primary': ink[900],
    '--color-text-secondary': ink[700],
    '--color-text-disabled': ink[400],
    '--color-icon-primary': ink[900],
    '--color-icon-secondary': ink[600],
    '--color-icon-disabled': ink[400],

    '--color-border': hairline,
    '--color-border-emphasized': ink[200],
    '--color-border-control': ink[500],
    '--color-skeleton': ink[100],
    '--color-track': ink[200],
    '--color-overlay': `${ink[900]}66`,
    '--color-overlay-hover': `${ink[900]}0A`,
    '--color-overlay-pressed': `${ink[900]}14`,
    '--color-shadow': hairline,
    '--color-tint-hover': ink[900],

    '--color-info': accent,
    '--color-info-muted': accentMuted,
    '--color-on-info': ink[0],
    '--color-text-info': accent,
    '--color-on-info-muted': accent,
    '--color-success': s.up,
    '--color-success-muted': s.upMuted,
    '--color-on-success': ink[900],
    '--color-text-success': s.upText,
    '--color-on-success-muted': s.upText,
    '--color-error': s.down,
    '--color-error-muted': s.downMuted,
    '--color-on-error': ink[900],
    '--color-text-error': s.downText,
    '--color-on-error-muted': s.downText,
    '--color-warning': s.warn,
    '--color-warning-muted': s.warnMuted,
    '--color-on-warning': ink[900],
    '--color-text-warning': s.warnText,
    '--color-on-warning-muted': s.warnText,

    '--color-data-categorical-blue': accent,
    '--color-data-categorical-green': s.up,
    '--color-data-categorical-orange': s.down,
    '--color-data-neutral': ink[600],

    '--radius-inner': '0.25rem',
    '--radius-element': '0.5rem',
    '--radius-container': '0.75rem',

    '--shadow-low': 'none',
    '--shadow-med': `0 0 0 1px ${hairline}`,
    '--shadow-high': `0 0 0 1px ${hairline}`,
  },
});
