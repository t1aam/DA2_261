import type {ComponentType} from 'react';
import {GROUP1} from './group1';
import {GROUP2} from './group2';
import {GROUP3} from './group3';

export const PAGES: Partial<Record<string, ComponentType>> = {...GROUP1, ...GROUP2, ...GROUP3};
