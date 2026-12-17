const BASE = '/api';

export class ApiError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function detailText(detail: unknown): string | null {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const msgs = detail.map((d) => (d && typeof d === 'object' && 'msg' in d ? String((d as {msg: unknown}).msg) : '')).filter(Boolean);
    return msgs.length ? msgs.join('; ') : null;
  }
  return null;
}

export async function api<T>(path: string, options: {method?: 'GET' | 'POST'; body?: unknown; signal?: AbortSignal} = {}): Promise<T> {
  const {method = 'GET', body, signal} = options;
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      method,
      signal,
      headers: body === undefined ? undefined : {'Content-Type': 'application/json'},
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    throw new ApiError('Không kết nối được máy chủ phân tích. Hãy chạy máy chủ API (cổng 8600) rồi tải lại trang.', 0);
  }
  if (!res.ok) {
    let message = `Máy chủ trả lỗi ${res.status}. Thử lại sau ít phút.`;
    try {
      const data: unknown = await res.json();
      const text = data && typeof data === 'object' ? detailText((data as {detail?: unknown}).detail) : null;
      if (text) message = text;
    } catch {
      // thân phản hồi không phải JSON: giữ thông điệp mặc định
    }
    throw new ApiError(message, res.status);
  }
  return (await res.json()) as T;
}

export const errorMessage = (e: unknown) => (e instanceof ApiError ? e.message : 'Có lỗi không xác định. Tải lại trang và thử lại.');
