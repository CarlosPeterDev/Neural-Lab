import { useEffect, useState } from 'react';
import { loadWorkspace, useApp } from '../state/store';
import { useAdv } from '../state/adv';
import { buildSetup, LESSONS, score, type Ctx, type Lesson } from './lessons';
import { clearFlags, closeLesson, complete, hasFlag, markDone, minimise, openLesson, progressOf, setStep, useLearn } from './store';

function Quiz({ lesson }: { lesson: Lesson }) {
  const [picked, setPicked] = useState<(number | null)[]>(() => lesson.quiz.map(() => null));
  const allRight = lesson.quiz.every((q, i) => picked[i] === q.answer);
  useEffect(() => { if (allRight) complete(lesson.id); }, [allRight, lesson.id]);
  return (
    <>
      <h3>Check yourself</h3>
      {lesson.quiz.map((q, i) => (
        <fieldset key={q.q} className="quiz">
          <legend>{q.q}</legend>
          {/* rotate so the correct answer is not always in the same place */}
          {q.options.map((_, i0) => (i0 + q.q.length) % q.options.length).map(k => { const o = q.options[k]; return (
            <button key={o} aria-pressed={picked[i] === k} className={picked[i] === k ? (k === q.answer ? 'right' : 'wrong') : ''}
              onClick={() => setPicked(p => p.map((v, j) => (j === i ? k : v)))}>{o}</button>
          ); })}
          {picked[i] !== null && <p role="status">{picked[i] === q.answer ? `✓ ${q.why}` : 'Not quite. Try another answer.'}</p>}
        </fieldset>
      ))}
      {allRight && <p className="success">Lesson complete.</p>}
    </>
  );
}

/** The current lesson stays docked while you work on other pages. */
export function LessonDock() {
  const l = useLearn();
  const app = useApp();
  const adv = useAdv();
  const lesson = LESSONS.find(x => x.id === l.lesson);
  const progress = lesson ? progressOf(lesson.id) : null;
  const onQuiz = !!lesson && progress!.step >= lesson.steps.length;
  const index = lesson ? Math.min(progress!.step, lesson.steps.length - 1) : 0;
  const step = lesson?.steps[index];
  const key = String(index);
  const lastVal = [...adv.history].reverse().find(h => h.valAcc !== null)?.valAcc ?? null;
  const ctx: Ctx = {
    dataset: app.dataset, network: app.network, config: app.config, prep: app.prep, history: app.history, runs: app.runs,
    adv: { arch: adv.config.arch, config: adv.config, step: adv.step, valAcc: lastVal }, flag: hasFlag,
  };
  // a task only counts once its own setup has been loaded
  const needsSetup = !!lesson && !onQuiz && lesson.steps.slice(0, index + 1).some(s => s.setup) && !app.name.startsWith(`Lesson: ${lesson.title}`);
  const met = !!step?.task && !onQuiz && !needsSetup && step.task.check(ctx);
  useEffect(() => { if (lesson && met) markDone(lesson.id, key); }, [lesson, met, key]);

  if (!lesson || !step || !progress || l.tour || l.explain) return null;
  const passed = !!progress.done[key];
  const showScore = index === progress.step && lesson.id === 'neuron' && index === 1 && !needsSetup;

  const setup = () => {
    const s = step.setup ?? [...lesson.steps.slice(0, index)].reverse().find(x => x.setup)?.setup;
    if (!s) return;
    if (loadWorkspace(`Lesson: ${lesson.title}`, buildSetup(s))) {
      clearFlags();
      if (step.goto) location.hash = `#/${step.goto}`;
    }
  };

  if (l.minimised) {
    return <button className="lesson-pill" onClick={() => minimise(false)}>📘 {lesson.title}{passed ? ' ✓' : ''}</button>;
  }
  const next = LESSONS[LESSONS.indexOf(lesson) + 1];
  return (
    <section className="lesson-dock" aria-label="Current lesson">
      <header>
        <b>{lesson.title}</b>
        <span>
          <button onClick={() => minimise(true)} aria-label="Minimise lesson">▁</button>
          <button onClick={closeLesson} aria-label="Close lesson">✕</button>
        </span>
      </header>
      <div className="lesson-body" key={`${lesson.id}-${onQuiz ? 'q' : index}`}>
        {onQuiz ? <Quiz lesson={lesson} /> : <>
          <h3>{step.title}</h3>
          {step.body.map(p => <p key={p}>{p}</p>)}
          {(step.setup || (needsSetup && step.task)) && <button className={needsSetup ? 'primary' : ''} onClick={setup}>Set up the experiment</button>}
          {!needsSetup && step.goto && <button onClick={() => { location.hash = `#/${step.goto}`; }}>Take me there</button>}
          {step.task && (
            <div className={`task ${passed ? 'passed' : ''}`} role="status">
              <b>{passed ? '✓ Done' : 'Your task'}</b> {step.task.text}
              {showScore && <div>Current accuracy: <b>{(score(ctx) * 100).toFixed(1)}%</b></div>}
            </div>
          )}
        </>}
      </div>
      <footer>
        <button disabled={progress.step === 0} onClick={() => setStep(lesson.id, onQuiz ? lesson.steps.length - 1 : index - 1)}>‹ Back</button>
        <span className="muted">{onQuiz ? 'Quiz' : `Step ${index + 1} of ${lesson.steps.length}`}</span>
        {onQuiz
          ? <button className={progress.completed ? 'primary' : ''} onClick={() => (next ? openLesson(next.id) : closeLesson())}>{next ? 'Next lesson ›' : 'Finish'}</button>
          : <button className={!step.task || passed ? 'primary' : ''} onClick={() => setStep(lesson.id, index + 1)}>{step.task && !passed ? 'Skip ›' : 'Next ›'}</button>}
      </footer>
    </section>
  );
}
