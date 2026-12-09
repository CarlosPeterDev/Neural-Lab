# Neural Network Laboratory

Build, train and inspect neural networks in the browser. No account, API key, server or paid service.
All maths is written from scratch in TypeScript; the only runtime dependency is React.

## Run

```bash
npm install
npm run dev        # development server
npm test           # unit and learning tests (Vitest)
npm run build      # type check + production build in dist/
npm run preview    # serve the build
```

## Deploy to Vercel (free tier)

Import the repository in Vercel. `vercel.json` already sets the build command, output directory,
cache headers and Content-Security-Policy. No environment variables are needed.

## Learning and tutorials

The lab is meant for learning, not only for trying things.

- **Welcome dialog** on the first visit (stored only in this browser). Everything is reopenable from the **? Help** button at the top of every page.
- **Guided tour** ("Tour this page" or "Full tour"): spotlights each control on every page, says what it does, and moves between pages for you. Controls that only exist in some states (for example the Momentum field) are listed with a note saying when they appear.
- **Explain mode**: tap any button, field or chart to read what it does, without pressing it.
- **Learn page** (`#/learn`): a how-to guide, a glossary and 13 lessons from one neuron to Transformers. Each lesson has reading, a hands-on task that is checked against the real app state, and a quiz. A lesson panel stays docked while you work on other pages. Progress is stored locally.

Lesson claims are tested in `tests/lessons.test.ts` on the real engine: tasks that say "watch it fail" (one neuron on XOR, linear hidden layer on circles, overfitting) do fail, and the fixes do work. Explanations live in `src/learn/help.ts`. They are English only.

## Features

- **Builder:** add, remove and reorder layers; units, activations, initialisation; edit any weight or bias;
  remove or restore single connections; zoom, pan, tap to inspect; model export/import.
- **Training:** SGD, Momentum, RMSProp, Adam; MSE, binary and categorical cross-entropy; ReLU, Leaky ReLU,
  Sigmoid, Tanh, Softmax, Linear; mini-batches, L1, L2, dropout, gradient clipping, LR schedules, seeds;
  pause, resume, stop, reset, step by batch or epoch. Runs in a Web Worker.
- **Visualisation:** loss, accuracy, learning rate, per-layer gradient norm, parameter change, weight and bias
  histograms, decision boundary / fitted curve, confusion matrix, predicted vs actual.
- **Inspector:** step through each forward and backward operation for any sample.
- **Data lab:** 11 generators, tap-to-add points, editable rows, CSV import, normalisation, train/val/test
  split, histograms, 2-D and 3-D views, CSV/JSON export.
- **Experiments:** save, duplicate, import/export, run history, side-by-side comparison, sweeps.
- **Advanced architectures:** CNN, RNN, LSTM, GRU, Transformer (see below).
- **PWA:** installable, works offline after the first visit. Light and dark themes.

## Layout

| Folder | Responsibility |
|---|---|
| `src/core` | dense network maths, optimisers, training session, tracing |
| `src/adv` | autograd, CNN / recurrent / Transformer models and tasks |
| `src/data` | generators, CSV, preprocessing, boundary evaluation |
| `src/worker` | worker entry points and message protocol |
| `src/storage` | IndexedDB, import validation |
| `src/state` | application state and worker control |
| `src/viz`, `src/ui`, `src/pages` | canvas visualisations and interface |

## Known limitations

- CNN, RNN, LSTM, GRU and Transformer are real, gradient-checked implementations, but they run on small
  **built-in synthetic tasks only**. They cannot use your own datasets, are not editable in the visual
  builder, have no LR schedule or regularisation settings, and their saved weights can be exported but not
  re-imported. The Transformer is a small encoder-style model for sequence tasks, not a language model.
- The visual builder covers sequential dense networks only (no skip connections or arbitrary wiring).
- **No WebGPU.** It was considered, not benchmarked: for models this small, transfer overhead is expected to
  outweigh any gain, and 32-bit GPU maths would break exact reproducibility. Training is CPU only.
- Reproducibility holds for the same seeds, settings and JavaScript engine.
- "Train more" continues from the current weights but starts fresh optimiser state.
- A live training session does not survive a page reload; weights are kept as of the last pause or finish.
- Data lives in the browser. Clearing site data erases it, so export what matters. The last 20 runs are kept.
- Large networks draw only some neurons and connections, and use a coarser decision boundary.
- Tested in headless Chromium (desktop and emulated Pixel 7), not on physical devices, Firefox or Safari.
