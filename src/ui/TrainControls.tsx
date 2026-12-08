import { compatibility } from '../state/model';
import { fitToDataset, pauseTraining, resetTraining, startTraining, stepTraining, stopTraining, useApp } from '../state/store';

export function TrainControls({ compact = false }: { compact?: boolean }) {
  const s = useApp();
  const running = s.status === 'running' || s.status === 'starting';
  const live = running || s.status === 'paused' || s.status === 'ready';
  const problem = compatibility(s.network, s.dataset, s.config.loss);
  const epoch = s.history.length ? s.history[s.history.length - 1].epoch : 0;
  return (
    <div className="controls">
      {problem && <div className="warn">{problem} <button onClick={fitToDataset}>Fit network to dataset</button></div>}
      <div className="row">
        {running
          ? <button className="primary" onClick={pauseTraining}>❚❚ Pause</button>
          : <button className="primary" onClick={startTraining} disabled={!!problem}>▶ {s.status === 'paused' ? 'Resume' : s.status === 'done' || s.status === 'stopped' ? 'Train more' : 'Train'}</button>}
        <button onClick={stopTraining} disabled={!live}>■ Stop</button>
        <button onClick={resetTraining}>↺ Reset</button>
        {!compact && <>
          <button onClick={() => stepTraining('batch')} disabled={running || !!problem}>Step batch</button>
          <button onClick={() => stepTraining('epoch')} disabled={running || !!problem}>Step epoch</button>
        </>}
      </div>
      <progress max={s.config.epochs} value={live || s.status === 'done' || s.status === 'stopped' ? epoch : 0} aria-label="training progress" />
      <small className="muted" data-testid="status">
        {s.status} · epoch {epoch}/{s.config.epochs}
        {s.snapshot && live && ` · batch ${s.snapshot.batch}/${s.snapshot.batchesPerEpoch}`}
        {s.snapshot && ` · ${(s.snapshot.elapsedMs / 1000).toFixed(1)} s compute`}
      </small>
    </div>
  );
}
