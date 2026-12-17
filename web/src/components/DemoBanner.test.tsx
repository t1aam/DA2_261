// @vitest-environment jsdom
import {act} from 'react';
import {createRoot} from 'react-dom/client';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {DemoBanner} from './DemoBanner';

vi.mock('./Notice', () => ({
  Notice: ({title, children}: {title?: string; children?: unknown}) => (
    <div>
      {title}
      {children as never}
    </div>
  ),
}));

(globalThis as {IS_REACT_ACT_ENVIRONMENT?: boolean}).IS_REACT_ACT_ENVIRONMENT = true;

let root: ReturnType<typeof createRoot> | null = null;
let host: HTMLDivElement;

async function render(status: unknown) {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(status), {status: 200, headers: {'Content-Type': 'application/json'}})));
  host = document.createElement('div');
  document.body.appendChild(host);
  root = createRoot(host);
  await act(async () => root!.render(<DemoBanner />));
  await act(async () => {});
}

afterEach(async () => {
  if (root) await act(async () => root!.unmount());
  root = null;
  host?.remove();
  vi.unstubAllGlobals();
});

describe('DemoBanner', () => {
  it('hiện cảnh báo khi máy chủ ở chế độ demo', async () => {
    await render({demo: true, latest_fmt: '16/12/2026'});
    expect(host.textContent).toContain('Chế độ demo');
    expect(host.textContent).toContain('16/12/2026');
  });

  it('không hiện gì khi chạy bình thường', async () => {
    await render({demo: false, latest_fmt: '16/12/2026'});
    expect(host.textContent).toBe('');
  });
});
