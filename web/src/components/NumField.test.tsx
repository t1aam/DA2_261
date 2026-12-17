// @vitest-environment jsdom
import {act, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {describe, expect, it} from 'vitest';
import {NumField} from './NumField';
import {fmtNumMax} from '../lib/format';

(globalThis as {IS_REACT_ACT_ENVIRONMENT?: boolean}).IS_REACT_ACT_ENVIRONMENT = true;

let last: number | undefined;
function Harness() {
  const [v, setV] = useState(1);
  return <NumField label="Hệ số" value={v} onChange={(x) => { last = x; setV(x); }} />;
}

async function typeAndBlur(text: string) {
  const host = document.createElement('div');
  document.body.appendChild(host);
  const root = createRoot(host);
  await act(async () => root.render(<Harness />));
  const input = host.querySelector('input')!;
  await act(async () => input.focus());
  const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!;
  await act(async () => {
    set.call(input, text);
    input.dispatchEvent(new Event('input', {bubbles: true}));
  });
  await act(async () => input.blur());
  const shown = input.value;
  await act(async () => root.unmount());
  host.remove();
  return shown;
}

describe('NumField (vi-VN)', () => {
  it('đọc "1,5" là 1.5 và hiện lại "1,5"', async () => {
    last = undefined;
    expect(await typeAndBlur('1,5')).toBe('1,5');
    expect(last).toBe(1.5);
  });
  it('đọc "1.234" là 1234 (dấu chấm là phân cách nghìn)', async () => {
    last = undefined;
    expect(await typeAndBlur('1.234')).toBe('1.234');
    expect(last).toBe(1234);
  });
  it('fmtNumMax dùng dấu phẩy thập phân', () => {
    expect(fmtNumMax(1234.5)).toBe('1.234,5');
  });
});
