export type Activation = 'relu' | 'leaky_relu' | 'sigmoid' | 'tanh' | 'softmax' | 'linear';
export type LossName = 'mse' | 'bce' | 'cce';
export type OptimizerName = 'sgd' | 'momentum' | 'rmsprop' | 'adam';
export type InitName = 'auto' | 'xavier' | 'he' | 'uniform' | 'zeros';
export type Schedule = 'constant' | 'step' | 'exponential' | 'cosine';

export const ACTIVATIONS: Activation[] = ['relu', 'leaky_relu', 'sigmoid', 'tanh', 'softmax', 'linear'];
export const LOSSES: LossName[] = ['mse', 'bce', 'cce'];
export const OPTIMIZERS: OptimizerName[] = ['sgd', 'momentum', 'rmsprop', 'adam'];

export const LABELS: Record<string, string> = {
  relu: 'ReLU', leaky_relu: 'Leaky ReLU', sigmoid: 'Sigmoid', tanh: 'Tanh', softmax: 'Softmax', linear: 'Linear',
  mse: 'Mean Squared Error', bce: 'Binary Cross Entropy', cce: 'Categorical Cross Entropy',
  sgd: 'SGD', momentum: 'Momentum', rmsprop: 'RMSProp', adam: 'Adam',
};

export interface LayerSpec { units: number; activation: Activation; }
export interface NetworkSpec { inputSize: number; layers: LayerSpec[]; init: InitName; }

/** Serialisable parameters. weights[l][o*nIn + i] connects input i of layer l to unit o. */
export interface NetworkState {
  spec: NetworkSpec;
  weights: number[][];
  biases: number[][];
  /** 1 = connection exists, 0 = removed by the user. */
  masks: number[][];
}

export interface TrainConfig {
  learningRate: number;
  batchSize: number;
  epochs: number;
  optimizer: OptimizerName;
  loss: LossName;
  seed: number;
  l1: number;
  l2: number;
  dropout: number;
  clipNorm: number;
  schedule: Schedule;
  momentum: number;
  beta1: number;
  beta2: number;
}

export const DEFAULT_CONFIG: TrainConfig = {
  learningRate: 0.03, batchSize: 16, epochs: 150, optimizer: 'adam', loss: 'bce', seed: 42,
  l1: 0, l2: 0, dropout: 0, clipNorm: 0, schedule: 'constant', momentum: 0.9, beta1: 0.9, beta2: 0.999,
};

export const LIMITS = { maxLayers: 12, maxUnits: 256, maxInputs: 64, maxOutputs: 32, maxParams: 200_000, maxRows: 20_000, maxEpochs: 20_000 };
