import {useCallback, useEffect, useRef, useState, type KeyboardEvent} from 'react';
import {Send, Trash2} from 'lucide-react';
import * as stylex from '@stylexjs/stylex';
import {Button} from '@astryxdesign/core/Button';
import {Markdown} from '@astryxdesign/core/Markdown';
import {TextArea} from '@astryxdesign/core/TextArea';
import {Text} from '@astryxdesign/core/Text';
import {colorVars, radiusVars, spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {ApiError, errorMessage} from '../../api/client';
import {askAssistant, getAssistantStatus, type AssistantReply, type AssistantStatus, type ChatMsg, type SetupIn} from '../../api/web3';
import {DataState} from '../../components/DataState';
import {Notice} from '../../components/Notice';
import {PageHeader} from '../../components/PageHeader';
import {useAsync} from '../../hooks/useAsync';
import {useMode} from '../../hooks/useMode';
import {fmtNum} from '../../lib/format';
import {useSetupIn} from './useSetupIn';

const s = stylex.create({
  stack: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-4'], minWidth: 0, maxWidth: 880},
  log: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-4'], margin: 0, padding: 0, listStyle: 'none'},
  msg: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-1'], minWidth: 0, overflowWrap: 'anywhere'},
  user: {
    alignSelf: 'flex-end',
    maxWidth: '85%',
    padding: spacingVars['--spacing-3'],
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colorVars['--color-border'],
    borderRadius: 12,
    backgroundColor: colorVars['--color-background-muted'],
  },
  row: {display: 'flex', flexWrap: 'wrap', gap: spacingVars['--spacing-2'], alignItems: 'center'},
  quick: {
    maxWidth: '100%',
    minHeight: 32,
    paddingBlock: spacingVars['--spacing-2'],
    paddingInline: spacingVars['--spacing-3'],
    borderWidth: 0,
    borderRadius: radiusVars['--radius-element'],
    backgroundColor: colorVars['--color-background-muted'],
    color: colorVars['--color-text-primary'],
    font: 'inherit',
    fontWeight: 500,
    textAlign: 'start',
    overflowWrap: 'anywhere',
    cursor: {default: 'pointer', ':disabled': 'not-allowed'},
    opacity: {default: 1, ':disabled': 0.5},
    ':focus-visible': {outlineWidth: 2, outlineStyle: 'solid', outlineColor: colorVars['--color-accent']},
  },
  compose: {display: 'flex', flexDirection: 'column', gap: spacingVars['--spacing-2']},
});

const NO_MODEL_HINT = 'Hãy thử lại hoặc chọn một câu hỏi nhanh (có câu trả lời mẫu).';

type Entry = ChatMsg & {meta?: AssistantReply};

function Message({m, expert}: {m: Entry; expert: boolean}) {
  const meta = m.meta;
  return (
    <li {...stylex.props(s.msg, m.role === 'user' && s.user)}>
      <Text color="secondary" size="sm">
        {m.role === 'user' ? 'Bạn' : 'Trợ lý'}
      </Text>
      {m.role === 'assistant' ? <Markdown>{m.content}</Markdown> : <Text as="p">{m.content}</Text>}
      {meta?.tools.length ? (
        <Text color="secondary" size="sm">
          Đã tra cứu: {meta.tools.join(', ')}
          {expert ? `. Dùng ${meta.rounds ?? 0} lượt gọi mô hình, ${fmtNum(meta.usd ?? 0, 5)} USD.` : ''}
        </Text>
      ) : meta?.jev_kind ? (
        <Text color="secondary" size="sm">
          Jev xếp câu hỏi vào loại “{meta.jev_kind}” (xác suất {fmtNum(meta.jev_p ?? 0, 2)}); câu trả lời mẫu sinh từ dữ liệu hệ thống.
        </Text>
      ) : meta?.offline ? (
        <Text color="secondary" size="sm">
          Câu trả lời mẫu sinh từ dữ liệu hệ thống (không dùng mô hình ngôn ngữ).
        </Text>
      ) : null}
      {meta?.unverified.length ? (
        <Notice tone="warn" title="Có số chưa kiểm được">
          Các số {meta.unverified.join(', ')} không có trong dữ liệu hệ thống đã tra cứu; hãy kiểm tra lại ở các trang tương ứng.
        </Notice>
      ) : null}
    </li>
  );
}

function Chat({status, setup, saved}: {status: AssistantStatus; setup: SetupIn; saved: boolean}) {
  const {expert} = useMode();
  const [chat, setChat] = useState<Entry[]>([]);
  const [conversationId, setConversationId] = useState<string | undefined>(undefined);
  const [text, setText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const live = status.live;

  useEffect(() => {
    if (chat.length) endRef.current?.scrollIntoView({block: 'nearest'});
  }, [chat.length, busy]);

  const send = async (question: string | null, quick: string | null) => {
    const q = question ?? status.quick[quick ?? ''] ?? '';
    if (!q.trim() || busy) return;
    const history = chat.slice(-20).map((m) => ({role: m.role, content: m.content.slice(0, 4000)}));
    setChat((c) => [...c, {role: 'user', content: q}]);
    setText('');
    setError(null);
    setBusy(true);
    try {
      const rep = await askAssistant({setup, history, ...(conversationId ? {conversation_id: conversationId} : {}), ...(quick ? {quick} : {question: q})});
      setConversationId(rep.conversation_id);
      setChat((c) => [...c, {role: 'assistant', content: rep.content, meta: rep}]);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void send(text, null);
    }
  };

  return (
    <div {...stylex.props(s.stack)}>
      {live ? (
        <Text color="secondary" as="p">
          Trợ lý dùng mô hình ngôn ngữ và tra cứu dữ liệu hệ thống trước khi trả lời; số liệu lấy từ hệ thống, không do mô hình tự đặt.
          {expert ? ` Mô hình ${status.model}; đã dùng ${status.spent_fmt} / ${status.budget_fmt} USD.` : ''}
        </Text>
      ) : (
        <Notice tone="info" title={`Đang ở chế độ trả lời mẫu (${status.reason})`}>
          Chọn một câu hỏi nhanh bên dưới, câu trả lời sinh trực tiếp từ dữ liệu hệ thống.
        </Notice>
      )}
      {!saved ? (
        <Notice tone="info" title="Đang dùng thiết lập mặc định">
          Bạn chưa lưu thiết lập nên trợ lý trả lời theo thiết lập mặc định. Lưu thiết lập ở trang Thiết lập để câu trả lời theo danh mục của bạn.
        </Notice>
      ) : null}

      {chat.length ? (
        <ul {...stylex.props(s.log)} role="log" aria-live="polite" aria-label="Hội thoại với trợ lý">
          {chat.map((m, i) => (
            <Message key={i} m={m} expert={expert} />
          ))}
        </ul>
      ) : null}
      <div ref={endRef} />
      {busy ? (
        <Text color="secondary" role="status">
          Đang tra cứu dữ liệu và soạn câu trả lời
        </Text>
      ) : null}
      {error ? (
        <Notice tone="bad" title="Chưa trả lời được">
          {error} {NO_MODEL_HINT}
        </Notice>
      ) : null}

      <div {...stylex.props(s.row)} role="group" aria-label="Câu hỏi nhanh">
        {Object.entries(status.quick).map(([k, label]) => (
          <button key={k} type="button" disabled={busy} onClick={() => void send(null, k)} {...stylex.props(s.quick)}>
            {label}
          </button>
        ))}
      </div>

      <div {...stylex.props(s.compose)} onKeyDown={onKeyDown}>
        <TextArea
          label="Câu hỏi"
          isLabelHidden
          rows={2}
          value={text}
          onChange={setText}
          isDisabled={!live}
          disabledMessage="Nhập câu hỏi tự do cần mô hình ngôn ngữ; hiện chỉ dùng được câu hỏi nhanh."
          maxLength={1000}
          placeholder="Nhập câu hỏi, ví dụ: Vì sao hệ thống khuyên giữ nguyên danh mục?"
          description={live ? 'Enter để gửi, Shift+Enter xuống dòng.' : undefined}
        />
        <div {...stylex.props(s.row)}>
          <Button label="Gửi" variant="primary" icon={<Send size={16} strokeWidth={1.5} aria-hidden="true" />} isDisabled={!live || busy || !text.trim()} onClick={() => void send(text, null)} />
          {chat.length ? (
            <Button
              label="Xoá hội thoại"
              variant="ghost"
              icon={<Trash2 size={16} strokeWidth={1.5} aria-hidden="true" />}
              isDisabled={busy}
              onClick={() => {
                setChat([]);
                setConversationId(undefined);
                setError(null);
              }}
            />
          ) : null}
        </div>
      </div>
      <Text color="secondary" size="sm">
        Trợ lý không đưa ra lời khuyên đầu tư ngoài khuyến nghị của hệ thống; mọi phương án đều đã qua 9 luật cứng.
        {expert ? ' Câu hỏi, câu trả lời và chi phí được ghi vào dss.assistant_calls (giả định A83).' : ''}
      </Text>
    </div>
  );
}

export function AssistantPage() {
  const load = useCallback((signal: AbortSignal) => getAssistantStatus(signal), []);
  const status = useAsync(load);
  const {state: setupState, saved} = useSetupIn();
  return (
    <>
      <PageHeader title="Trợ lý" lead="Hỏi về khuyến nghị, rủi ro, thị trường hay một mã cổ phiếu. Trợ lý chỉ đọc dữ liệu của hệ thống, không thay đổi danh mục và không đặt lệnh." />
      <DataState state={status} empty={{title: 'Chưa có thông tin trợ lý', description: 'Trang hiện khi máy chủ phân tích kết nối.'}}>
        {(st) => (
          <DataState state={setupState} empty={{title: 'Chưa có thiết lập', description: 'Lưu thiết lập ở trang Thiết lập để hỏi trợ lý.'}}>
            {(setup) => <Chat status={st} setup={setup} saved={saved} />}
          </DataState>
        )}
      </DataState>
    </>
  );
}
