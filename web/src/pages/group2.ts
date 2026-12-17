import {lazy, type ComponentType} from 'react';

const BacktestPage = lazy(() => import('./web2/BacktestPage').then((m) => ({default: m.BacktestPage})));
const RecommendationPage = lazy(() => import('./web2/RecommendationPage').then((m) => ({default: m.RecommendationPage})));
const ScenarioPage = lazy(() => import('./web2/ScenarioPage').then((m) => ({default: m.ScenarioPage})));

export const GROUP2: Partial<Record<string, ComponentType>> = {
  '/kich-ban': ScenarioPage,
  '/khuyen-nghi': RecommendationPage,
  '/backtest': BacktestPage,
};
