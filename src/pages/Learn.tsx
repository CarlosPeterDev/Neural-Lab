import { GLOSSARY, LESSONS } from '../learn/lessons';
import { openLesson, progressOf, restartLesson, setExplain, startTour, useLearn } from '../learn/store';
import { fullTour } from '../learn/Tour';
import { Card } from '../ui/components';

export function Learn() {
  const l = useLearn();
  const done = LESSONS.filter(x => progressOf(x.id).completed).length;
  const resume = LESSONS.find(x => !progressOf(x.id).completed);
  return (
    <div className="grid two">
      <div className="stack">
        <Card title="How to use this lab">
          <ol className="steps">
            <li><b>Data:</b> pick or create examples in the <a href="#/data">Data lab</a>.</li>
            <li><b>Network:</b> choose layers and neurons in the <a href="#/builder">Builder</a>.</li>
            <li><b>Train:</b> press Train on the <a href="#/train">Training</a> page and watch the loss fall.</li>
            <li><b>Understand:</b> follow one example in the <a href="#/inspect">Inspector</a>.</li>
            <li><b>Compare:</b> save and compare runs in <a href="#/experiments">Experiments</a>.</li>
          </ol>
          <div className="row">
            <button className="primary" onClick={() => startTour(fullTour())}>Take the full tour</button>
            <button onClick={() => setExplain(true)}>Explain mode</button>
          </div>
          <p className="muted">The “? Help” button at the top of every page reopens these at any time.</p>
        </Card>
        <Card title="Glossary" collapsible defaultOpen={false}>
          <dl className="glossary">{GLOSSARY.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
        </Card>
      </div>
      <Card title="Lessons" actions={<span className="badge">{done} / {LESSONS.length} complete</span>}>
        <progress max={LESSONS.length} value={done} aria-label="lessons completed" />
        {resume && <button className="primary" onClick={() => openLesson(resume.id)}>{done ? 'Continue learning' : 'Start with lesson 1'}</button>}
        <ul className="list lesson-list">
          {LESSONS.map(x => {
            const p = progressOf(x.id);
            const started = p.step > 0 || Object.keys(p.done).length > 0;
            return (
              <li key={x.id}>
                <span><b>{x.title}{p.completed ? ' ✓' : ''}</b><small className="muted">{x.goal} · about {x.minutes} min</small></span>
                <span className="actions">
                  <button aria-pressed={l.lesson === x.id} onClick={() => openLesson(x.id)}>{p.completed ? 'Review' : started ? 'Continue' : 'Start'}</button>
                  {(started || p.completed) && <button onClick={() => { restartLesson(x.id); openLesson(x.id); }}>Restart</button>}
                </span>
              </li>
            );
          })}
        </ul>
      </Card>
    </div>
  );
}
