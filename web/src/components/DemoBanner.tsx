import {useCallback} from 'react';
import {api} from '../api/client';
import {useAsync} from '../hooks/useAsync';
import {Notice} from './Notice';

type Status = {demo?: boolean; latest_fmt?: string};

export function DemoBanner() {
  const load = useCallback((signal: AbortSignal) => api<Status>('/status', {signal}), []);
  const st = useAsync(load);
  if (st.status !== 'ready' || !st.data.demo) return null;
  return (
    <Notice tone="warn" title="Chế độ demo">
      Chưa cập nhật được dữ liệu mới nên ngày quyết định được giả lập là ngày sau phiên cuối có dữ liệu ({st.data.latest_fmt}). Chỉ để
      kiểm thử, không dùng cho giao dịch thật.
    </Notice>
  );
}
