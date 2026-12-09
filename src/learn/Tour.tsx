import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { GLOBAL, PAGES_HELP, type HelpEntry } from './help';
import { findAll, findTarget, openCard } from './find';
import { endTour, setExplain, startTour, tourGo, useLearn, type TourStep } from './store';

const intro = (route: string, name: string, text: string): TourStep => ({ route, pageName: name, entry: { find: 'css:header.top h1', title: name, text } });
export function stepsForPage(route: string): TourStep[] {
  const p = PAGES_HELP.find(x => x.route === route) ?? PAGES_HELP[0];
  return [intro(p.route, p.name, p.intro), ...p.entries.map(entry => ({ route: p.route, pageName: p.name, entry }))];
}
export function fullTour(): TourStep[] {
  return [...GLOBAL.map(entry => ({ route: '', pageName: 'Basics', entry })), ...PAGES_HELP.flatMap(p => stepsForPage(p.route))];
}

interface Rect { top: number; left: number; width: number; height: number; }

function TourRunner({ steps, index }: { steps: TourStep[]; index: number }) {
  const step = steps[index];
  const [rect, setRect] = useState<Rect | null>(null);
  const [missing, setMissing] = useState(false);
  const target = useRef<HTMLElement | null>(null);
  const box = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    let cancelled = false, tries = 0;
    let timer: ReturnType<typeof setTimeout>;
    setRect(null); setMissing(false); target.current = null;
    if (location.hash.replace(/^#\/?/, '') !== step.route) location.hash = `#/${step.route}`;
    const look = () => {
      if (cancelled) return;
      if (step.entry.card) openCard(step.entry.card);
      const el = findTarget(step.entry);
      if (el) {
        target.current = el;
        // keep the target clear of the explanation box
        el.scrollIntoView({ block: el.offsetHeight > window.innerHeight * 0.4 ? 'start' : 'center', behavior: 'instant' });
        measure();
      } else if (++tries < 12) timer = setTimeout(look, 60);
      else setMissing(true);
    };
    const measure = () => {
      const el = target.current;
      if (!el || !el.isConnected) return;
      const r = el.getBoundingClientRect();
      setRect({ top: r.top - 4, left: r.left - 4, width: r.width + 8, height: r.height + 8 });
    };
    timer = setTimeout(look, 30);
    window.addEventListener('resize', measure);
    window.addEventListener('scroll', measure, true);
    const tick = setInterval(measure, 300);
    return () => { cancelled = true; clearTimeout(timer); clearInterval(tick); window.removeEventListener('resize', measure); window.removeEventListener('scroll', measure, true); };
  }, [step]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') endTour();
      else if (e.key === 'ArrowRight') tourGo(index + 1);
      else if (e.key === 'ArrowLeft') tourGo(index - 1);
    };
    window.addEventListener('keydown', key);
    box.current?.querySelector<HTMLButtonElement>('.primary')?.focus({ preventScroll: true });
    return () => window.removeEventListener('keydown', key);
  }, [index]);

  // dock the explanation on the half of the screen the target does not occupy
  const atTop = rect !== null && rect.top + Math.min(rect.height, window.innerHeight * 0.5) / 2 > window.innerHeight / 2;
  const pages = [...new Set(steps.map(s => s.pageName))];
  const last = index === steps.length - 1;
  return (
    <div className="tour" role="dialog" aria-modal="true" aria-label="Guided tour">
      <div className="tour-block" />
      {rect ? <div className="spot" style={rect} /> : <div className="tour-dim" />}
      <div ref={box} className={`tour-box ${atTop ? 'top' : ''}`}>
        <div className="tour-head">
          <span className="muted">{step.pageName} · {index + 1} of {steps.length}</span>
          <button className="link" onClick={endTour}>Close tour</button>
        </div>
        <h2>{step.entry.title}</h2>
        <p>{step.entry.text}</p>
        {missing && <p className="muted">{step.entry.when ?? 'This control is not on screen right now.'}</p>}
        <div className="row">
          <button disabled={index === 0} onClick={() => tourGo(index - 1)}>‹ Back</button>
          <button className="primary" onClick={() => (last ? endTour() : tourGo(index + 1))}>{last ? 'Finish' : 'Next ›'}</button>
          {pages.length > 1 && (
            <select aria-label="Jump to section" value={step.pageName} onChange={e => tourGo(steps.findIndex(s => s.pageName === e.target.value))}>
              {pages.map(p => <option key={p}>{p}</option>)}
            </select>
          )}
        </div>
      </div>
    </div>
  );
}

/** A transparent layer: tapping it explains whatever is underneath instead of pressing it. */
function ExplainLayer({ route }: { route: string }) {
  const [found, setFound] = useState<{ entry: HelpEntry; rect: Rect } | { entry: null; rect: null } | null>(null);
  useEffect(() => setFound(null), [route]);
  useEffect(() => {
    const clear = () => setFound(null);
    window.addEventListener('scroll', clear, true);
    return () => window.removeEventListener('scroll', clear, true);
  }, []);
  const explain = (x: number, y: number) => {
    const under = document.elementsFromPoint(x, y).find(el => !el.closest('.explain'));
    if (!under) return;
    // navigation stays usable so other pages can be explored
    const nav = under.closest<HTMLElement>('aside nav a, nav.tabbar a, nav.tabbar button, .sheet a, .sheet-back');
    if (nav) { nav.click(); return; }
    const collapse = under.closest<HTMLButtonElement>('button.collapse');
    if (collapse) { collapse.click(); return; }
    const page = PAGES_HELP.find(p => p.route === route) ?? PAGES_HELP[0];
    let best: { entry: HelpEntry; el: HTMLElement; area: number } | null = null;
    for (const entry of [...GLOBAL, ...page.entries]) {
      const el = findAll(entry).find(c => c === under || c.contains(under));
      if (!el) continue;
      const area = el.offsetWidth * el.offsetHeight;
      if (!best || area < best.area) best = { entry, el, area };
    }
    if (!best) { setFound({ entry: null, rect: null }); return; }
    const r = best.el.getBoundingClientRect();
    setFound({ entry: best.entry, rect: { top: r.top - 3, left: r.left - 3, width: r.width + 6, height: r.height + 6 } });
  };
  return (
    <div className="explain">
      <div className="explain-layer" data-testid="explain-layer" onClick={e => explain(e.clientX, e.clientY)} />
      {found?.rect && <div className="spot soft" style={found.rect} />}
      <div className={`tour-box ${found?.rect && found.rect.top > window.innerHeight / 2 ? 'top' : ''}`} role="status">
        <div className="tour-head"><span className="muted">Explain mode</span><button className="primary" onClick={() => setExplain(false)}>Done</button></div>
        {!found && <p>Tap any button, field or chart to learn what it does. Nothing will be pressed.</p>}
        {found?.entry && <><h2>{found.entry.title}</h2><p>{found.entry.text}</p></>}
        {found && !found.entry && <p className="muted">No explanation for that spot. Try a button, field or chart.</p>}
      </div>
    </div>
  );
}

export function TourLayer({ route }: { route: string }) {
  const l = useLearn();
  if (l.tour) return <TourRunner steps={l.tour.steps} index={l.tour.index} />;
  if (l.explain) return <ExplainLayer route={route} />;
  return null;
}

export function HelpMenu({ route }: { route: string }) {
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [route]);
  const act = (f: () => void) => () => { setOpen(false); f(); };
  return (
    <div className="help">
      <button aria-label="Help and tutorials" aria-expanded={open} onClick={() => setOpen(!open)}>? Help</button>
      {open && (
        <>
          <div className="help-back" onClick={() => setOpen(false)} />
          <div className="help-menu" role="menu">
            <button role="menuitem" onClick={act(() => startTour(stepsForPage(route)))}>Tour this page</button>
            <button role="menuitem" onClick={act(() => startTour(fullTour()))}>Full tour of the lab</button>
            <button role="menuitem" onClick={act(() => setExplain(true))}>Explain mode: tap to learn</button>
            <button role="menuitem" onClick={act(() => { location.hash = '#/learn'; })}>Lessons and guide</button>
          </div>
        </>
      )}
    </div>
  );
}
