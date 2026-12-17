import * as stylex from '@stylexjs/stylex';
import {Text} from '@astryxdesign/core/Text';
import {colorVars, radiusVars, spacingVars} from '@astryxdesign/core/theme/tokens.stylex';
import {fmtDate, fmtNum} from '../lib/format';

export const LOT_SIZE = 100;

export type Order = {
  side: 'Mua' | 'Bán';
  symbol: string;
  lots: number;
  settleDate?: string;
};

const s = stylex.create({
  list: {
    margin: 0,
    padding: 0,
    listStyle: 'none',
    borderWidth: 1,
    borderStyle: 'solid',
    borderColor: colorVars['--color-border'],
    borderRadius: radiusVars['--radius-container'],
    overflow: 'hidden',
  },
  row: {
    display: 'grid',
    gridTemplateColumns: '64px 72px 1fr auto',
    gap: spacingVars['--spacing-3'],
    alignItems: 'baseline',
    padding: spacingVars['--spacing-3'],
    borderTopWidth: 1,
    borderTopStyle: 'solid',
    borderTopColor: colorVars['--color-border'],
    ':first-child': {borderTopWidth: 0},
    '@media (max-width: 520px)': {gridTemplateColumns: '56px 64px 1fr', rowGap: 0},
  },
  settle: {gridColumn: {default: 'auto', '@media (max-width: 520px)': '1 / -1'}},
  mua: {color: colorVars['--color-text-success'], fontWeight: 600},
  ban: {color: colorVars['--color-text-error'], fontWeight: 600},
  symbol: {fontWeight: 600},
  note: {paddingBlock: spacingVars['--spacing-2']},
});

export function OrderTicket({order}: {order: Order}) {
  const {side, symbol, lots, settleDate} = order;
  return (
    <li {...stylex.props(s.row)}>
      <Text xstyle={side === 'Mua' ? s.mua : s.ban}>{side}</Text>
      <Text xstyle={s.symbol}>{symbol}</Text>
      <Text hasTabularNumbers>
        {fmtNum(lots)} lô ({fmtNum(lots * LOT_SIZE)} cổ phiếu)
      </Text>
      <Text color="secondary" hasTabularNumbers xstyle={s.settle}>
        {settleDate ? `Về tài khoản: ${fmtDate(settleDate)}` : 'Tiền/cổ phiếu về sau T+2'}
      </Text>
    </li>
  );
}

export function OrderTicketList({orders, label, isExample = false}: {orders: Order[]; label: string; isExample?: boolean}) {
  return (
    <section aria-label={label}>
      {isExample ? (
        <Text color="secondary" display="block" xstyle={s.note}>
          Ví dụ minh hoạ định dạng phiếu lệnh, không phải khuyến nghị thật.
        </Text>
      ) : null}
      <ul {...stylex.props(s.list)}>
        {orders.map((o) => (
          <OrderTicket key={`${o.side}-${o.symbol}`} order={o} />
        ))}
      </ul>
    </section>
  );
}
