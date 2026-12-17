// @vitest-environment jsdom
import {afterEach, describe, expect, it, vi} from 'vitest';
import {ApiError, api, errorMessage} from './client';
import {downloadFile} from './web2';
import {downloadMonitor, toSetupIn} from './web3';
import type {MonitorBody} from './web3';

const json = (body: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(body), {status, headers: {'Content-Type': 'application/json', ...headers}});

afterEach(() => vi.unstubAllGlobals());

describe('api(): thông điệp lỗi tiếng Việt', () => {
  it('detail dạng chuỗi được giữ nguyên, mang status', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json({detail: 'Không tìm thấy khuyến nghị này.'}, 404)));
    await expect(api('/x')).rejects.toMatchObject({message: 'Không tìm thấy khuyến nghị này.', status: 404, name: 'ApiError'});
  });
  it('detail dạng danh sách 422 nối các msg bằng "; "', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json({detail: [{msg: 'a'}, {msg: 'b'}, {nomsg: 1}]}, 422)));
    await expect(api('/x')).rejects.toMatchObject({message: 'a; b', status: 422});
  });
  it('detail là danh sách rỗng hoặc không có msg → thông điệp mặc định có mã lỗi', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => json({detail: []}, 500)));
    await expect(api('/x')).rejects.toMatchObject({message: expect.stringContaining('500')});
  });
  it('thân không phải JSON → thông điệp mặc định, không ném SyntaxError', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<html>boom</html>', {status: 502})));
    const e = await api('/x').catch((x: unknown) => x);
    expect(e).toBeInstanceOf(ApiError);
    expect((e as ApiError).message).toContain('502');
    expect((e as ApiError).message).not.toContain('<html>');
  });
  it('lỗi mạng → ApiError status 0 nói rõ cổng API', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    const e = (await api('/x').catch((x: unknown) => x)) as ApiError;
    expect(e.status).toBe(0);
    expect(e.message).toContain('8600');
  });
  it('AbortError được ném lại nguyên (không biến thành lỗi mạng)', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new DOMException('aborted', 'AbortError'); }));
    await expect(api('/x')).rejects.toMatchObject({name: 'AbortError'});
  });
  it('POST gửi JSON + Content-Type; GET không gửi header/thân', async () => {
    const f = vi.fn(async () => json({ok: 1}));
    vi.stubGlobal('fetch', f);
    await api('/p', {method: 'POST', body: {a: 1}});
    await api('/g');
    const [, post] = f.mock.calls[0] as unknown as [string, RequestInit];
    const [url2, get] = f.mock.calls[1] as unknown as [string, RequestInit];
    expect(post.method).toBe('POST');
    expect(post.body).toBe('{"a":1}');
    expect(post.headers).toEqual({'Content-Type': 'application/json'});
    expect(url2).toBe('/api/g');
    expect(get.body).toBeUndefined();
    expect(get.headers).toBeUndefined();
  });
});

describe('errorMessage', () => {
  it('ApiError → thông điệp riêng; lỗi khác → thông điệp chung, không lộ nội dung lỗi', () => {
    expect(errorMessage(new ApiError('xin chào', 400))).toBe('xin chào');
    const m = errorMessage(new Error('secret path C:\\x'));
    expect(m).not.toContain('secret');
    expect(m.length).toBeGreaterThan(5);
    expect(errorMessage(null)).toBe(m);
  });
});

describe('toSetupIn', () => {
  const base = {capital: 1e9, profile: 'Cân bằng', riskLambda: 3, wMax: 0.2, gMax: 0.4, viewModel: 'B4' as const};
  it('đổi tên trường sang snake_case và bỏ mã có số lượng 0 hoặc âm', () => {
    const out = toSetupIn({...base, holdings: {AAA: 100, BBB: 0, CCC: -5, DDD: 1.5}});
    expect(out).toEqual({capital: 1e9, profile: 'Cân bằng', risk_lambda: 3, w_max: 0.2, g_max: 0.4, view_model: 'B4',
      holdings: [['AAA', 100], ['DDD', 1.5]]});
  });
  it('danh mục rỗng → mảng rỗng', () => {
    expect(toSetupIn({...base, holdings: {}}).holdings).toEqual([]);
  });
});

describe('downloadFile / downloadMonitor', () => {
  function stubDom() {
    const clicks: string[] = [];
    vi.stubGlobal('URL', Object.assign(URL, {createObjectURL: vi.fn(() => 'blob:x'), revokeObjectURL: vi.fn()}));
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) { clicks.push(this.download); });
    return clicks;
  }
  const file = (name: string | null) =>
    new Response(new Blob(['abc']), {status: 200, headers: name ? {'Content-Disposition': `attachment; filename="${name}"`} : {}});

  it('lấy tên file từ Content-Disposition do máy chủ đặt', async () => {
    const clicks = stubDom();
    vi.stubGlobal('fetch', vi.fn(async () => file('khuyen_nghi_rec_1.xlsx')));
    await downloadFile('/recommendation/rec_1/export/xlsx');
    expect(clicks).toEqual(['khuyen_nghi_rec_1.xlsx']);
  });
  it('thiếu header → tên mặc định "tai-ve"', async () => {
    const clicks = stubDom();
    vi.stubGlobal('fetch', vi.fn(async () => file(null)));
    await downloadFile('/x');
    expect(clicks).toEqual(['tai-ve']);
  });
  it('có body thì dùng POST, không có thì GET', async () => {
    stubDom();
    const f = vi.fn(async () => file('a.csv'));
    vi.stubGlobal('fetch', f);
    await downloadFile('/a');
    await downloadFile('/b', {k: 1});
    expect((f.mock.calls[0] as unknown as [string, RequestInit])[1].method).toBe('GET');
    expect((f.mock.calls[1] as unknown as [string, RequestInit])[1].method).toBe('POST');
  });
  it('lỗi 404 JSON → thông điệp detail của máy chủ, không tải file', async () => {
    const clicks = stubDom();
    vi.stubGlobal('fetch', vi.fn(async () => json({detail: 'hết hạn'}, 404)));
    await expect(downloadFile('/x')).rejects.toMatchObject({message: 'hết hạn', status: 404});
    expect(clicks).toEqual([]);
  });
  it('lỗi mạng → ApiError status 0', async () => {
    stubDom();
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('x'); }));
    await expect(downloadFile('/x')).rejects.toMatchObject({status: 0});
  });
  it('downloadMonitor: tên mặc định theo loại file, lỗi HTTP → ApiError', async () => {
    const clicks = stubDom();
    const body = {} as MonitorBody;
    vi.stubGlobal('fetch', vi.fn(async () => file(null)));
    await downloadMonitor('csv', body);
    expect(clicks).toEqual(['theo_doi.csv']);
    vi.stubGlobal('fetch', vi.fn(async () => json({detail: 'x'}, 422)));
    await expect(downloadMonitor('xlsx', body)).rejects.toMatchObject({status: 422});
  });
});
