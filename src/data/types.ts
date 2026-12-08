import type { Task } from '../core/trainer';

/** A raw (unnormalised) tabular dataset. For classification y holds class indices. */
export interface Dataset {
  name: string;
  task: Task;
  featureNames: string[];
  targetName: string;
  classNames: string[];
  x: number[][];
  y: number[];
}
export type NormKind = 'none' | 'standard' | 'minmax';
export interface PrepConfig {
  normalize: NormKind;
  normalizeTarget: boolean;
  valFraction: number;
  testFraction: number;
  seed: number;
}
export const DEFAULT_PREP: PrepConfig = { normalize: 'standard', normalizeTarget: true, valFraction: 0.2, testFraction: 0.1, seed: 42 };
