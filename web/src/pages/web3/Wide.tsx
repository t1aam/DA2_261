import type {ReactNode} from 'react';
import {ScrollTable} from '../../components/ScrollTable';

export const Wide = ({min, children}: {min: number; children: ReactNode}) => (
  <ScrollTable>
    <div style={{minWidth: min}}>{children}</div>
  </ScrollTable>
);
