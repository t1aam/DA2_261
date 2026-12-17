import {lazy, type ComponentType} from 'react';

const OverviewPage = lazy(() => import('./web1/Overview').then((m) => ({default: m.OverviewPage})));
const SetupPage = lazy(() => import('./web1/SetupPage').then((m) => ({default: m.SetupPage})));
const PortfolioPage = lazy(() => import('./web1/Portfolio').then((m) => ({default: m.PortfolioPage})));

export const GROUP1: Partial<Record<string, ComponentType>> = {'/': OverviewPage, '/thiet-lap': SetupPage, '/phuong-an': PortfolioPage};
