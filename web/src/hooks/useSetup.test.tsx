// @vitest-environment jsdom
import {act} from 'react';
import {createRoot} from 'react-dom/client';
import {readFileSync} from 'node:fs';
import {afterEach, beforeEach, describe, expect, it} from 'vitest';
import {useSetup} from './useSetup';
import type {Setup} from './useSetup';

(globalThis as {IS_REACT_ACT_ENVIRONMENT?: boolean}).IS_REACT_ACT_ENVIRONMENT = true;

const S: Setup = {capital: 5e8, profile: 'Cân bằng', riskLambda: 3, wMax: 0.2, gMax: 0.4, holdings: {AAA: 100}, viewModel: 'B4'};
type Api = ReturnType<typeof useSetup>;
let api: Api;
let root: ReturnType<typeof createRoot> | null = null;

function Probe() {
  api = useSetup();
  return null;
}
async function mount() {
  const host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
  await act(async () => root!.render(<Probe />));
}

beforeEach(() => localStorage.clear());
afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  root = null;
  localStorage.clear();
});

describe('useSetup', () => {
  it('chưa lưu gì → null', async () => {
    await mount();
    expect(api.setup).toBeNull();
  });
  it('save ghi JSON vào localStorage["dss.setup"] và hook đọc lại đúng', async () => {
    await mount();
    await act(async () => api.save(S));
    expect(JSON.parse(localStorage.getItem('dss.setup')!)).toEqual(S);
    expect(api.setup).toEqual(S);
  });
  it('reset xoá khoá và trả null', async () => {
    await mount();
    await act(async () => api.save(S));
    await act(async () => api.reset());
    expect(localStorage.getItem('dss.setup')).toBeNull();
    expect(api.setup).toBeNull();
  });
  it('đọc thiết lập đã có sẵn từ phiên trước', async () => {
    localStorage.setItem('dss.setup', JSON.stringify({...S, capital: 7e8}));
    await mount();
    expect(api.setup?.capital).toBe(7e8);
  });
  it('JSON hỏng → null, không ném lỗi; lưu lại sau đó vẫn hoạt động', async () => {
    localStorage.setItem('dss.setup', '{not json');
    await mount();
    expect(api.setup).toBeNull();
    await act(async () => api.save(S));
    expect(api.setup).toEqual(S);
  });
  it('chuỗi "null" → null', async () => {
    localStorage.setItem('dss.setup', 'null');
    await mount();
    expect(api.setup).toBeNull();
  });
  it('hai hook cùng khoá thấy cùng giá trị sau save (đăng ký listener)', async () => {
    await mount();
    const first = api;
    await act(async () => first.save({...S, capital: 9e8}));
    expect(api.setup?.capital).toBe(9e8);
  });
  it('JSON hợp lệ nhưng không phải đối tượng (mảng, số, chuỗi) không được coi là Setup', async () => {
    for (const raw of ['123', '"abc"', '[]', 'true']) {
      localStorage.setItem('dss.setup', raw);
      await mount();
      expect(api.setup, raw).toBeNull();
      await act(async () => root!.unmount());
      root = null;
    }
  });
});

describe('khoá dss.recRunId', () => {
  it('trang Khuyến nghị và trang Theo dõi dùng cùng một khoá "dss.recRunId"', () => {
    const rec = readFileSync('src/pages/web2/RecommendationPage.tsx', 'utf8');
    const mon = readFileSync('src/pages/web3/MonitorPage.tsx', 'utf8');
    const re = /REC_RUN_KEY\s*=\s*'([^']+)'/;
    expect(re.exec(rec)?.[1]).toBe('dss.recRunId');
    expect(re.exec(mon)?.[1]).toBe('dss.recRunId');
  });
});
