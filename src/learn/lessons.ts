/**
 * Lessons run on the real engine. Every claim a task depends on is checked by tests/lessons.test.ts.
 */
import type { AdvConfig } from '../adv/session';
import type { ArchName } from '../adv/models';
import { Network } from '../core/network';
import { evaluate, type EpochRecord } from '../core/trainer';
import { DEFAULT_CONFIG, type LayerSpec, type NetworkSpec, type NetworkState, type TrainConfig } from '../core/types';
import { generate, type GenOptions, type GeneratorId } from '../data/generators';
import { prepare } from '../data/prepare';
import { DEFAULT_PREP, type Dataset, type PrepConfig } from '../data/types';
import type { Run } from '../storage/schema';

export interface Setup {
  data: [GeneratorId, GenOptions];
  hidden: LayerSpec[];
  output: LayerSpec;
  config?: Partial<TrainConfig>;
  prep?: Partial<PrepConfig>;
  /** Fixed starting parameters (used where the learner edits weights by hand). */
  weights?: { weights: number[][]; biases: number[][] };
}

export function buildSetup(s: Setup): { dataset: Dataset; network: NetworkState; config: TrainConfig; prep: PrepConfig } {
  const dataset = generate(...s.data);
  const spec: NetworkSpec = { inputSize: dataset.featureNames.length, init: 'auto', layers: [...s.hidden, s.output] };
  const config: TrainConfig = { ...DEFAULT_CONFIG, loss: s.output.activation === 'softmax' ? 'cce' : s.output.activation === 'sigmoid' ? 'bce' : 'mse', ...s.config };
  const network = new Network(spec, config.seed).toState();
  if (s.weights) { network.weights = s.weights.weights.map(a => a.slice()); network.biases = s.weights.biases.map(a => a.slice()); }
  return { dataset, network, config, prep: { ...DEFAULT_PREP, ...s.prep } };
}

export interface Ctx {
  dataset: Dataset; network: NetworkState; config: TrainConfig; prep: PrepConfig;
  history: EpochRecord[]; runs: Run[];
  adv: { arch: ArchName; config: AdvConfig; step: number; valAcc: number | null };
  flag: (f: string) => boolean;
}

/** Accuracy (or R²) of the current network on every row of the current data. */
export function score(c: Pick<Ctx, 'dataset' | 'network' | 'prep' | 'config'>): number {
  try {
    const net = Network.fromState(c.network);
    const p = prepare(c.dataset, { ...c.prep, valFraction: 0, testFraction: 0 }, net.outputSize);
    if (p.train.x.cols !== net.spec.inputSize || p.train.y.cols !== net.outputSize) return 0;
    const m = evaluate(net, p.train, c.config.loss, c.dataset.task);
    return m.accuracy ?? m.r2 ?? 0;
  } catch { return 0; }
}

const last = (c: Ctx) => c.history[c.history.length - 1];
const hiddenLayers = (c: Ctx) => c.network.spec.layers.length - 1;

export interface Task { text: string; check: (c: Ctx) => boolean; }
export interface LessonStep {
  title: string;
  body: string[];
  /** Replaces the workspace with a prepared experiment. */
  setup?: Setup;
  goto?: string;
  task?: Task;
}
export interface Question { q: string; options: string[]; answer: number; why: string; }
export interface Lesson { id: string; title: string; minutes: number; goal: string; steps: LessonStep[]; quiz: Question[]; }

const tanh = (units: number): LayerSpec => ({ units, activation: 'tanh' });
const relu = (units: number): LayerSpec => ({ units, activation: 'relu' });
const SIG: LayerSpec = { units: 1, activation: 'sigmoid' };
const LIN: LayerSpec = { units: 1, activation: 'linear' };

const linearData: Setup['data'] = ['linear', { samples: 200, noise: 0, seed: 3 }];
const xorData: Setup['data'] = ['xor', { samples: 200, noise: 0.05, seed: 3 }];

export const LESSONS: Lesson[] = [
  {
    id: 'neuron', title: '1. One neuron', minutes: 8, goal: 'Understand weights, bias and activation by tuning them yourself.',
    steps: [
      { title: 'A neuron is a weighted vote', body: [
        'A neuron multiplies each input by a weight, adds the results and a bias, then passes the sum through an activation function.',
        'For two inputs: z = w1·x1 + w2·x2 + b, and output = sigmoid(z). Sigmoid squeezes any number into the range 0 to 1, which we read as “how likely is class 1”.',
        'The weights say how much each input matters, and in which direction. The bias shifts the threshold.'] },
      { title: 'Tune it by hand', body: [
        'The data has two classes split by a diagonal line. The neuron starts with bad weights.',
        'In the Builder, choose Layer 1 in the neuron picker and change the two weights and the bias. Watch for the score on this card to climb.',
        'Hint: class 1 is where x1 + x2 is positive. What should the weights be so that z is positive exactly there?'],
        setup: { data: linearData, hidden: [], output: SIG, prep: { normalize: 'none' }, weights: { weights: [[-1, 0.5]], biases: [[0]] } }, goto: 'builder',
        task: { text: 'Reach at least 95% accuracy by editing weights (no training).', check: c => c.history.length === 0 && c.network.spec.layers.length === 1 && c.dataset.name === 'Linear' && score(c) >= 0.95 } },
      { title: 'Now let it learn', body: [
        'Training does what you just did, automatically: it measures how wrong the neuron is and nudges each weight to be less wrong.',
        'Press Reset to forget your weights, then Train. Afterwards, compare the learned weights with yours: both should be positive and similar to each other.'],
        goto: 'train', task: { text: 'Train until accuracy is at least 95%.', check: c => c.dataset.name === 'Linear' && c.history.length > 0 && (last(c).trainAcc ?? 0) >= 0.95 } },
    ],
    quiz: [
      { q: 'What does a negative weight mean?', options: ['The input is ignored', 'A larger input pushes the output down', 'The neuron is broken'], answer: 1, why: 'The input is multiplied by a negative number, so increasing it lowers z and therefore the output.' },
      { q: 'What does the bias do?', options: ['Shifts where the neuron switches on', 'Rescales the data', 'Counts the training epochs'], answer: 0, why: 'Adding b to the sum moves the threshold without depending on any input.' },
    ],
  },
  {
    id: 'loss', title: '2. Loss and gradient descent', minutes: 8, goal: 'See how a single number drives all learning.',
    steps: [
      { title: 'Measuring mistakes', body: [
        'The loss is one number saying how wrong the predictions are. For two classes we use binary cross-entropy: confident wrong answers are punished heavily.',
        'Training means finding weights that make the loss small.'] },
      { title: 'Walking downhill', body: [
        'The gradient tells, for every weight, which direction increases the loss. So we step the other way: w ← w − learning rate × gradient.',
        'Set up the experiment, then press “Step epoch” a few times and watch the loss fall a little each time.'],
        setup: { data: linearData, hidden: [], output: SIG, config: { optimizer: 'sgd', learningRate: 0.2, epochs: 100 }, weights: { weights: [[-1, 0.5]], biases: [[0]] } }, goto: 'train',
        task: { text: 'Run at least 5 epochs and see the loss go down.', check: c => c.history.length >= 5 && last(c).trainLoss < c.history[0].trainLoss } },
      { title: 'The learning rate', body: [
        'Open Hyperparameters and set the learning rate to 0.001, press Reset, then Train. The loss barely moves: the steps are tiny.',
        'Then try 1. It learns far faster. Very large values can make training jump around or diverge, especially in deeper networks.'],
        goto: 'train', task: { text: 'Finish a run with learning rate 0.005 or lower, and another with 0.5 or higher.', check: c => c.runs.some(r => r.config.learningRate <= 0.005) && c.runs.some(r => r.config.learningRate >= 0.5) } },
    ],
    quiz: [
      { q: 'Why do we subtract the gradient?', options: ['To move weights toward lower loss', 'To make weights smaller', 'To remove noise from data'], answer: 0, why: 'The gradient points uphill on the loss, so the opposite direction goes down.' },
      { q: 'The loss falls extremely slowly. What is a sensible first change?', options: ['Remove the training data', 'Increase the learning rate', 'Set every weight to zero'], answer: 1, why: 'Slow steady progress usually means the steps are too small.' },
    ],
  },
  {
    id: 'hidden', title: '3. Why hidden layers', minutes: 10, goal: 'Find a problem one neuron cannot solve, then solve it.',
    steps: [
      { title: 'The XOR problem', body: [
        'XOR data has class 1 in two opposite corners. No single straight line can separate it.',
        'Train this single neuron and look at the decision boundary: it is always a straight line.'],
        setup: { data: xorData, hidden: [], output: SIG, config: { epochs: 100 } }, goto: 'train',
        task: { text: 'Train the single neuron and watch it fail (accuracy below 75%).', check: c => c.dataset.name === 'XOR' && hiddenLayers(c) === 0 && c.history.length >= 20 && (last(c).trainAcc ?? 1) < 0.75 } },
      { title: 'Add a hidden layer', body: [
        'In the Builder press “+ Add hidden layer”. The new layer has 8 ReLU neurons. Each draws its own line, and the output neuron combines them into a bent boundary.',
        'Go back to Training and train again.'],
        goto: 'builder', task: { text: 'With at least one hidden layer, reach 90% accuracy on XOR.', check: c => c.dataset.name === 'XOR' && hiddenLayers(c) >= 1 && c.history.length > 0 && (last(c).trainAcc ?? 0) >= 0.9 } },
    ],
    quiz: [
      { q: 'What can a single sigmoid neuron separate?', options: ['Any shape', 'Only classes divided by a straight line (or flat plane)', 'Only circles'], answer: 1, why: 'Its output crosses 0.5 where w·x + b = 0, which is a line.' },
      { q: 'What do hidden layers add?', options: ['More data', 'New intermediate features that can be combined', 'A guarantee of 100% accuracy'], answer: 1, why: 'Each hidden neuron computes a feature; later layers combine them.' },
    ],
  },
  {
    id: 'activation', title: '4. Activation functions', minutes: 8, goal: 'Learn why non-linearity is essential.',
    steps: [
      { title: 'Linear layers collapse', body: [
        'Here the hidden layer uses the Linear activation. Stacking linear functions gives another linear function, so depth adds nothing.',
        'Train it on circles and see the straight boundary.'],
        setup: { data: ['circles', { samples: 300, noise: 0.05, seed: 3 }], hidden: [{ units: 8, activation: 'linear' }], output: SIG, config: { epochs: 80 } }, goto: 'train',
        task: { text: 'Train with the linear hidden layer (it stays below 75%).', check: c => c.dataset.name === 'Circles' && c.network.spec.layers[0].activation === 'linear' && c.history.length >= 20 && (last(c).trainAcc ?? 1) < 0.75 } },
      { title: 'Switch it on', body: [
        'In the Builder change the hidden activation to ReLU or Tanh, then train again.',
        'ReLU passes positive values and blocks negative ones. Tanh squeezes into −1 to 1. Both bend the space, which lets the boundary curve.'],
        goto: 'builder', task: { text: 'With a non-linear hidden activation, reach 95% on circles.', check: c => c.dataset.name === 'Circles' && !['linear', 'softmax'].includes(c.network.spec.layers[0].activation) && hiddenLayers(c) >= 1 && c.history.length > 0 && (last(c).trainAcc ?? 0) >= 0.95 } },
    ],
    quiz: [
      { q: 'Ten linear layers in a row can represent…', options: ['any curve', 'only a linear function', 'only XOR'], answer: 1, why: 'A composition of linear functions is linear.' },
      { q: 'Which output activation suits choosing one of five classes?', options: ['Softmax', 'ReLU', 'Tanh'], answer: 0, why: 'Softmax turns five scores into probabilities that add up to 1.' },
    ],
  },
  {
    id: 'backprop', title: '5. Forward and backward pass', minutes: 10, goal: 'Follow the actual numbers through a network.',
    steps: [
      { title: 'Two directions', body: [
        'Forward: inputs flow through each layer to produce a prediction, and the loss compares it with the answer.',
        'Backward (backpropagation): the error flows back. The chain rule gives each layer its error signal δ, and from δ the gradient of every weight.'] },
      { title: 'Step through one example', body: [
        'Set up a tiny network, then open the Inspector. Press “Next operation” until you reach Δ at the end.',
        'At F steps, check neuron 1 by hand with a calculator. At B steps, notice that the gradient of a weight is δ times the input on that line.'],
        setup: { data: xorData, hidden: [tanh(3)], output: SIG }, goto: 'inspect',
        task: { text: 'Step through to the final Δ (update) operation.', check: c => c.flag('inspected-update') } },
    ],
    quiz: [
      { q: 'What is the gradient of a weight made of?', options: ['The error signal of its neuron times the input on that connection', 'The weight times the learning rate', 'The number of layers'], answer: 0, why: '∂L/∂w = δ · a.' },
      { q: 'If the input on a connection is 0 for an example, that weight’s gradient for the example is…', options: ['very large', '0', 'equal to the bias'], answer: 1, why: 'δ × 0 = 0: the weight had no influence on this prediction.' },
    ],
  },
  {
    id: 'optimizers', title: '6. Batches, epochs, optimizers', minutes: 10, goal: 'Compare update rules fairly.',
    steps: [
      { title: 'Words', body: [
        'A batch is the group of examples used for one update. An epoch is one pass over all training data.',
        'SGD follows the current gradient. Momentum keeps some of the previous direction. RMSProp and Adam adapt the step size for each weight; Adam also uses momentum.'] },
      { title: 'Run a fair race', body: [
        'Set up the experiment, open Experiments and press “Run sweep” with Vary = Optimizer. All four start from the same weights.',
        'Then tick the four runs and compare the curves. The winner depends on the problem and learning rate, so do not generalise from one race.'],
        setup: { data: ['moons', { samples: 300, noise: 0.1, seed: 3 }], hidden: [tanh(8), tanh(8)], output: SIG, config: { epochs: 40, learningRate: 0.02 } }, goto: 'experiments',
        task: { text: 'Complete runs with at least three different optimizers.', check: c => new Set(c.runs.map(r => r.config.optimizer)).size >= 3 } },
    ],
    quiz: [
      { q: '200 training rows with batch size 20 gives how many updates per epoch?', options: ['20', '10', '200'], answer: 1, why: '200 ÷ 20 = 10.' },
      { q: 'Why start every optimizer from the same seed?', options: ['So the only difference is the optimizer', 'It makes training faster', 'It is required by Adam'], answer: 0, why: 'A fair comparison changes one thing at a time.' },
    ],
  },
  {
    id: 'overfit', title: '7. Overfitting', minutes: 12, goal: 'Recognise memorising, and reduce it.',
    steps: [
      { title: 'Memorising is not learning', body: [
        'Held-out data shows whether the network learned a pattern or just memorised the training rows.',
        'The warning sign: training loss keeps falling while validation loss rises.'] },
      { title: 'Cause it on purpose', body: [
        'This setup has little, noisy data and a large network. Train it and watch the two loss curves separate.'],
        setup: { data: ['moons', { samples: 80, noise: 0.6, seed: 5 }], hidden: [tanh(32), tanh(32)], output: SIG, config: { epochs: 300 }, prep: { valFraction: 0.4, testFraction: 0 } }, goto: 'train',
        task: { text: 'Train until validation loss is at least double the training loss.', check: c => c.history.length >= 50 && c.dataset.x.length === 80 && (last(c).valLoss ?? 0) > 2 * last(c).trainLoss } },
      { title: 'Fight back', body: [
        'Set L2 to 0.01 in Hyperparameters, press Reset and train again. The boundary becomes smoother and the gap shrinks.',
        'Other cures: more data, a smaller network, dropout, or stopping earlier.'],
        goto: 'train', task: { text: 'With L2 or dropout, finish with validation loss less than double the training loss.', check: c => c.dataset.x.length === 80 && (c.config.l2 > 0 || c.config.dropout > 0) && c.history.length >= 100 && (last(c).valLoss ?? 9) < 2 * last(c).trainLoss } },
    ],
    quiz: [
      { q: 'Which pattern shows overfitting?', options: ['Both losses falling', 'Training loss low, validation loss rising', 'Both losses high'], answer: 1, why: 'The network is fitting details that do not carry over to new data.' },
      { q: 'Why keep a separate test set?', options: ['To train longer', 'For a score that did not influence any choice you made', 'To normalise data'], answer: 1, why: 'Validation data guides your choices, so it slowly stops being unseen.' },
    ],
  },
  {
    id: 'data', title: '8. Preparing data', minutes: 8, goal: 'Split and normalise correctly.',
    steps: [
      { title: 'Three groups', body: [
        'Training data adjusts weights. Validation data helps you choose settings. Test data is scored at the end.',
        'Normalisation puts features on similar scales so no feature dominates the gradients. The scaling numbers must come from training rows only, or information leaks from the held-out data. This lab does that for you.'] },
      { title: 'Try it', body: [
        'Open the Data lab. Under “Split and preprocessing” set validation to 30 and choose Min–max. Then tick “Show after normalisation” under Distributions and see the ranges change.'],
        setup: { data: ['moons', { samples: 200, noise: 0.15, seed: 3 }], hidden: [tanh(8)], output: SIG }, goto: 'data',
        task: { text: 'Set validation to 30% and normalisation to Min–max.', check: c => Math.abs(c.prep.valFraction - 0.3) < 1e-9 && c.prep.normalize === 'minmax' } },
    ],
    quiz: [
      { q: 'Where should the mean and spread for normalisation come from?', options: ['All rows', 'Training rows only', 'Test rows only'], answer: 1, why: 'Using held-out rows would leak information about them into training.' },
      { q: 'Which set should you look at least often?', options: ['Training', 'Validation', 'Test'], answer: 2, why: 'Every look that changes a decision makes the test score less honest.' },
    ],
  },
  {
    id: 'regression', title: '9. Predicting numbers', minutes: 8, goal: 'Use a network to fit a curve.',
    steps: [
      { title: 'Regression', body: [
        'When the answer is a number, the output neuron is Linear and the loss is mean squared error.',
        'R² says how much of the variation is explained: 1 is perfect, 0 is no better than guessing the average.'] },
      { title: 'Fit a wave', body: [
        'Train on the sine data and watch the curve bend into place. Then try the Builder with only 2 hidden neurons and see what it cannot follow.'],
        setup: { data: ['sine', { samples: 300, noise: 0.05, seed: 3 }], hidden: [tanh(16), tanh(16)], output: LIN, config: { learningRate: 0.01, epochs: 300 } }, goto: 'train',
        task: { text: 'Reach R² of at least 0.95.', check: c => c.dataset.name === 'Sine curve' && c.history.length > 0 && score(c) >= 0.95 } },
    ],
    quiz: [
      { q: 'Why a linear output for regression?', options: ['It can produce any number', 'It is always faster', 'Softmax only works on images'], answer: 0, why: 'Sigmoid or tanh would limit the range of predictions.' },
      { q: 'Squaring errors in MSE means…', options: ['large mistakes count much more', 'negative errors are ignored', 'all mistakes count equally'], answer: 0, why: 'An error twice as large costs four times as much.' },
    ],
  },
  {
    id: 'multiclass', title: '10. Many classes', minutes: 8, goal: 'Use softmax and categorical cross-entropy.',
    steps: [
      { title: 'One output per class', body: [
        'With several classes the output layer has one neuron per class. Softmax turns their scores into probabilities that sum to 1, and categorical cross-entropy punishes giving the true class a low probability.'] },
      { title: 'Four clusters', body: [
        'Train, then read the confusion matrix: rows are the truth, columns are the prediction. Counts off the diagonal are mistakes.'],
        setup: { data: ['clusters', { samples: 320, noise: 0.1, seed: 3, classes: 4 }], hidden: [relu(8)], output: { units: 4, activation: 'softmax' }, config: { epochs: 60 } }, goto: 'train',
        task: { text: 'Reach 90% accuracy on the four classes.', check: c => c.dataset.classNames.length === 4 && c.history.length > 0 && score(c) >= 0.9 } },
    ],
    quiz: [
      { q: 'Softmax outputs for one example always…', options: ['add up to 1', 'are 0 or 1', 'are negative'], answer: 0, why: 'Each exponentiated score is divided by their total.' },
      { q: 'A large number off the diagonal of a confusion matrix shows…', options: ['a frequent specific mix-up', 'perfect accuracy', 'too few epochs, always'], answer: 0, why: 'It counts how often one true class is predicted as another.' },
    ],
  },
  {
    id: 'cnn', title: '11. Convolutional networks', minutes: 8, goal: 'See how filters find patterns anywhere in an image.',
    steps: [
      { title: 'Sharing weights', body: [
        'A convolution slides a small filter (here 3×3) over the image and reports where its pattern appears. The same weights are reused at every position, so a bar is a bar wherever it is.',
        'Pooling then shrinks the map, keeping the strongest responses.'] },
      { title: 'Train and look inside', body: [
        'Open the architectures page, select CNN and press Train. Then study the learned kernels and the feature maps, and press “Next example”.'],
        goto: 'architectures', task: { text: 'Train the CNN to 90% held-out accuracy.', check: c => c.adv.arch === 'cnn' && (c.adv.valAcc ?? 0) >= 0.9 } },
    ],
    quiz: [
      { q: 'Why does a CNN need fewer weights than a dense network on images?', options: ['The same filter is reused at every position', 'It skips pixels at random', 'It uses no activation'], answer: 0, why: 'Weight sharing.' },
      { q: 'A feature map shows…', options: ['where a filter’s pattern was found', 'the training loss', 'the original labels'], answer: 0, why: 'Each value is the filter’s response at one position.' },
    ],
  },
  {
    id: 'memory', title: '12. Memory: RNN, LSTM, GRU', minutes: 10, goal: 'Understand networks that read sequences.',
    steps: [
      { title: 'A state that carries over', body: [
        'A recurrent network reads one step at a time and keeps a hidden state. The same weights are used at every step.',
        'Gradients shrink or grow as they travel back through many steps, which makes long memory hard. LSTM and GRU add gates that decide what to keep and forget.'] },
      { title: 'Remember the first symbol', body: [
        'Choose LSTM or GRU with the task “Remember first symbol” and train. Watch the hidden state heatmap: some units hold the signal from the first step to the end.',
        'Afterwards, try a longer sequence and compare with the vanilla RNN. Results vary with seed and settings.'],
        goto: 'architectures', task: { text: 'Train an LSTM or GRU to 90% on remembering the first symbol.', check: c => (c.adv.arch === 'lstm' || c.adv.arch === 'gru') && c.adv.config.task === 'recall' && (c.adv.valAcc ?? 0) >= 0.9 } },
    ],
    quiz: [
      { q: 'What do the gates in an LSTM control?', options: ['What to forget, add and output', 'The learning rate', 'The dataset split'], answer: 0, why: 'Each gate is a learned value between 0 and 1.' },
      { q: 'Why is long-range memory hard for a plain RNN?', options: ['Gradients tend to vanish or explode over many steps', 'It has no weights', 'It reads backwards'], answer: 0, why: 'The same transformation is applied repeatedly.' },
    ],
  },
  {
    id: 'attention', title: '13. Attention and Transformers', minutes: 10, goal: 'Read an attention map.',
    steps: [
      { title: 'Looking where it matters', body: [
        'Self-attention lets each position look at every other position. Each makes a query, a key and a value; matching query to key decides how much of each value to take.',
        'A Transformer has no built-in sense of order, so position information is added to each token.'] },
      { title: 'Reverse a sequence', body: [
        'Select Transformer with the task “Reverse a sequence” and train. In the attention map, rows attend to columns: look for strong cells running from top-right to bottom-left. With two heads and an extra layer after attention, the picture may be messier than that.'],
        goto: 'architectures', task: { text: 'Train the Transformer to 90% token accuracy.', check: c => c.adv.arch === 'transformer' && (c.adv.valAcc ?? 0) >= 0.9 } },
    ],
    quiz: [
      { q: 'Why add position embeddings?', options: ['Attention alone does not know the order of tokens', 'To reduce parameters', 'To normalise the loss'], answer: 0, why: 'Without them, shuffling the input would just shuffle the output.' },
      { q: 'A row of an attention map adds up to…', options: ['1', '0', 'the sequence length'], answer: 0, why: 'It is a softmax over the positions.' },
    ],
  },
];

export const GLOSSARY: [string, string][] = [
  ['Accuracy', 'Share of examples classified correctly.'],
  ['Activation function', 'Non-linear function applied to a neuron’s weighted sum.'],
  ['Backpropagation', 'Computing all gradients by applying the chain rule from the output backwards.'],
  ['Batch', 'The examples used for a single weight update.'],
  ['Bias (parameter)', 'A learned constant added to a neuron’s sum.'],
  ['Decision boundary', 'Where the predicted class changes.'],
  ['Dropout', 'Randomly silencing neurons during training.'],
  ['Epoch', 'One full pass over the training data.'],
  ['Gradient', 'How the loss changes when each parameter changes.'],
  ['Hyperparameter', 'A setting you choose, such as learning rate. It is not learned.'],
  ['Layer', 'A group of neurons computed together.'],
  ['Learning rate', 'Step size of each update.'],
  ['Loss', 'A number measuring how wrong the predictions are.'],
  ['Normalisation', 'Rescaling features to comparable ranges.'],
  ['Optimizer', 'The rule that turns gradients into updates.'],
  ['Overfitting', 'Doing well on training data but poorly on new data.'],
  ['Parameter', 'A learned weight or bias.'],
  ['Regularisation', 'Techniques that discourage overfitting.'],
  ['Seed', 'Starting number for randomness; the same seed repeats a run.'],
  ['Weight', 'A learned multiplier on a connection.'],
];
