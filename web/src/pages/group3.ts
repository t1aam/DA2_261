import {lazy, type ComponentType} from 'react';

const AssistantPage = lazy(() => import('./web3/AssistantPage').then((m) => ({default: m.AssistantPage})));
const DataModelPage = lazy(() => import('./web3/DataModelPage').then((m) => ({default: m.DataModelPage})));
const MonitorPage = lazy(() => import('./web3/MonitorPage').then((m) => ({default: m.MonitorPage})));

export const GROUP3: Partial<Record<string, ComponentType>> = {
  '/du-lieu-mo-hinh': DataModelPage,
  '/theo-doi': MonitorPage,
  '/tro-ly': AssistantPage,
};
