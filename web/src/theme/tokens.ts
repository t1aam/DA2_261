export const ink = {
  900: '#11151A',
  700: '#4A525C',
  600: '#5B6470',
  500: '#7A828C',
  400: '#9AA1AA',
  200: '#D5D9DE',
  100: '#EEF0F2',
  50: '#F6F7F8',
  0: '#FFFFFF',
} as const;

export const accent = '#0B5394';
export const accentMuted = '#E6EEF6';

export const hairline = `${ink[900]}14`;

export const semantic = {
  up: '#009E73',
  upText: '#00704F',
  upMuted: '#E5F5EF',
  down: '#D55E00',
  downText: '#B04A00',
  downMuted: '#FBECE0',
  warn: '#E69F00',
  warnText: '#8A5A00',
  warnMuted: '#FDF3DC',
} as const;
