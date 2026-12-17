import {useCallback, useEffect, useState} from 'react';
import {errorMessage} from '../api/client';

export type AsyncState<T> =
  | {status: 'loading'; reload: () => void}
  | {status: 'error'; error: string; reload: () => void}
  | {status: 'empty'; reload: () => void}
  | {status: 'ready'; data: T; reload: () => void};

type Result<T> = {fn: unknown; tick: number; data?: T; error?: string};

export function useAsync<T>(fn: (signal: AbortSignal) => Promise<T>, isEmpty?: (data: T) => boolean): AsyncState<T> {
  const [tick, setTick] = useState(0);
  const [res, setRes] = useState<Result<T> | null>(null);
  const reload = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    const ctl = new AbortController();
    fn(ctl.signal).then(
      (data) => setRes({fn, tick, data}),
      (e: unknown) => {
        if (!ctl.signal.aborted) setRes({fn, tick, error: errorMessage(e)});
      },
    );
    return () => ctl.abort();
  }, [fn, tick]);

  if (!res || res.fn !== fn || res.tick !== tick) return {status: 'loading', reload};
  if (res.error !== undefined) return {status: 'error', error: res.error, reload};
  const data = res.data as T;
  return isEmpty?.(data) ? {status: 'empty', reload} : {status: 'ready', data, reload};
}
