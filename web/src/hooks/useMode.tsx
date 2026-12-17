import {createContext, useCallback, useContext, useMemo, useState, type ReactNode} from 'react';

export const MODES = ['Cơ bản', 'Chuyên gia'] as const;
export type Mode = (typeof MODES)[number];

export const MODE_HELP =
  'Cơ bản: số liệu bằng tiền, giải thích ngắn. Chuyên gia: đầy đủ bảng kỹ thuật. Khuyến nghị giống nhau ở cả hai chế độ.';

const KEY = 'dss.mode';

function load(): Mode {
  try {
    const v = localStorage.getItem(KEY);
    return MODES.find((m) => m === v) ?? MODES[0];
  } catch {
    return MODES[0];
  }
}

type Ctx = {mode: Mode; expert: boolean; setMode: (m: Mode) => void};
const ModeContext = createContext<Ctx | null>(null);

export function ModeProvider({children}: {children: ReactNode}) {
  const [mode, setModeState] = useState<Mode>(load);
  const setMode = useCallback((m: Mode) => {
    setModeState(m);
    try {
      localStorage.setItem(KEY, m);
    } catch {
      // bộ nhớ trình duyệt bị chặn: vẫn đổi chế độ cho phiên này
    }
  }, []);
  const value = useMemo(() => ({mode, expert: mode === MODES[1], setMode}), [mode, setMode]);
  return <ModeContext value={value}>{children}</ModeContext>;
}

export function useMode(): Ctx {
  const ctx = useContext(ModeContext);
  if (!ctx) throw new Error('useMode phải nằm trong ModeProvider');
  return ctx;
}
