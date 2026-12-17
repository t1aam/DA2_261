import type {ComponentProps} from 'react';
import {NumberInput} from '@astryxdesign/core/NumberInput';
import {InternationalizationProvider} from '@astryxdesign/core/i18n';
import viVN from '@astryxdesign/core/locales/vi-VN.generated.js';
import {fmtNumMax} from '../lib/format';

export function NumField(props: ComponentProps<typeof NumberInput>) {
  return (
    <InternationalizationProvider locale="vi-VN" messages={{'vi-VN': viVN}}>
      <NumberInput formatValue={fmtNumMax} {...props} />
    </InternationalizationProvider>
  );
}
