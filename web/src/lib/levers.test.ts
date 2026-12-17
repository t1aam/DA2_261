import {describe, expect, it} from 'vitest';
import {toSetupIn} from '../api/web3';
import type {Setup} from '../hooks/useSetup';
import {LEVER_KEYS, effectiveLevers, explicitLevers, pickLevers, type LeverKey, type LeverValues} from './levers';

const D: Record<LeverKey, number> = {tau: 0.025, reject_cost: 0.5, cvar_limit: 0.08, dd_limit: 0.15, turnover_warn: 0.3, fee_rate: 0.0025};
const OLD: Setup = {capital: 5e8, profile: 'Cân bằng', riskLambda: 3, wMax: 0.2, gMax: 0.4, holdings: {AAA: 100}, viewModel: 'B4'};

describe('tham số điều chỉnh', () => {
  it('thiết lập cũ thiếu trường: thân yêu cầu không có khoá tham số (máy chủ dùng mặc định)', () => {
    const body = toSetupIn(OLD);
    for (const k of LEVER_KEYS) expect(k in body).toBe(false);
  });
  it('thiết lập có levers: chỉ gửi khoá có số hữu hạn', () => {
    const body = toSetupIn({...OLD, levers: {tau: 0.05, fee_rate: null, dd_limit: Number.NaN}});
    expect(body.tau).toBe(0.05);
    expect('fee_rate' in body || 'dd_limit' in body).toBe(false);
  });
  it('explicitLevers bỏ giá trị bằng mặc định, effectiveLevers điền mặc định cho khoá thiếu', () => {
    expect(explicitLevers({...D, tau: 0.05, fee_rate: 0.0025 + 1e-12}, D)).toEqual({tau: 0.05});
    expect(effectiveLevers({tau: 0.1}, D)).toEqual({...D, tau: 0.1});
    expect(effectiveLevers(undefined, D)).toEqual(D);
    expect(pickLevers(undefined)).toEqual({});
  });
  it('mặc định auto: ô trống, số nhập là đặt tay', () => {
    const A: LeverValues = {...D, tau: 'auto', cvar_limit: 'auto'};
    expect(effectiveLevers(undefined, A)).toEqual({...D, tau: null, cvar_limit: null});
    expect(effectiveLevers({tau: 0.025}, A).tau).toBe(0.025);
    expect(explicitLevers({...effectiveLevers(undefined, A), tau: 0.025}, A)).toEqual({tau: 0.025});
  });
});
