import {useCallback} from 'react';
import {getDefaultSetup, toSetupIn, type SetupIn} from '../../api/web3';
import {useAsync, type AsyncState} from '../../hooks/useAsync';
import {useSetup} from '../../hooks/useSetup';

export function useSetupIn(): {state: AsyncState<SetupIn>; saved: boolean} {
  const {setup} = useSetup();
  const load = useCallback((signal: AbortSignal) => getDefaultSetup(signal), []);
  const fallback = useAsync(load);
  if (setup) return {state: {status: 'ready', data: toSetupIn(setup), reload: fallback.reload}, saved: true};
  return {state: fallback, saved: false};
}
