import { Component, useEffect, useState, type ReactNode } from 'react';
import { Architectures } from './pages/Architectures';
import { Builder } from './pages/Builder';
import { Dashboard } from './pages/Dashboard';
import { DataLab } from './pages/Data';
import { Experiments } from './pages/Experiments';
import { Inspect } from './pages/Inspect';
import { SettingsPage } from './pages/Settings';
import { Train } from './pages/Train';
import { deleteAdvRun, loadAdvRuns, useAdv } from './state/adv';
import { clearError, init, notify, useApp } from './state/store';

const PAGES = [
  ['', 'Dashboard', '◧'], ['builder', 'Builder', '⬡'], ['data', 'Data lab', '∴'], ['train', 'Training', '▶'],
  ['inspect', 'Inspector', '⌕'], ['experiments', 'Experiments', '⇄'], ['architectures', 'CNN · RNN · Transformer', '▦'], ['settings', 'Settings', '⚙'],
] as const;
const PRIMARY = ['', 'builder', 'data', 'train'];

const route = () => location.hash.replace(/^#\/?/, '');

class Boundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  render() {
    if (!this.state.error) return this.props.children;
    return <div className="card"><div className="body"><h2>This page failed to render</h2><p><code>{this.state.error.message}</code></p><button onClick={() => this.setState({ error: null })}>Try again</button></div></div>;
  }
}

export function App() {
  const s = useApp();
  const adv = useAdv();
  const [page, setPage] = useState(route);
  const [more, setMore] = useState(false);
  useEffect(() => {
    init(); loadAdvRuns();
    const on = () => { setPage(route()); setMore(false); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  useEffect(() => {
    if (!s.notice) return;
    const t = setTimeout(() => notify(null), 5000);
    return () => clearTimeout(t);
  }, [s.notice]);

  const current = PAGES.find(p => p[0] === page) ?? PAGES[0];
  const link = ([id, label, icon]: (typeof PAGES)[number]) => (
    <a key={id} href={`#/${id}`} aria-current={current[0] === id ? 'page' : undefined}><span aria-hidden>{icon}</span>{label}</a>
  );
  return (
    <div className="app">
      <aside>
        <div className="brand">Neural Network<br /><b>Laboratory</b></div>
        <nav aria-label="Main">{PAGES.map(link)}</nav>
      </aside>
      <main>
        <header className="top">
          <h1>{current[1]}</h1>
          <span className="muted ellipsis">{s.name}{s.dirty ? ' · unsaved' : ''}</span>
          {s.status === 'running' && current[0] !== 'train' && <a className="badge live" href="#/train">training…</a>}
        </header>
        {s.error && <div className="alert" role="alert"><span>{s.error}</span><button onClick={clearError} aria-label="Dismiss error">✕</button></div>}
        {s.notice && <div className="toast" role="status">{s.notice}</div>}
        {!s.loaded ? <p>Loading…</p> : (
          <Boundary key={current[0]}>
            {current[0] === '' && <Dashboard />}
            {current[0] === 'builder' && <Builder />}
            {current[0] === 'data' && <DataLab />}
            {current[0] === 'train' && <Train />}
            {current[0] === 'inspect' && <Inspect />}
            {current[0] === 'experiments' && <Experiments advRuns={adv.runs} onDeleteAdv={deleteAdvRun} />}
            {current[0] === 'architectures' && <Architectures />}
            {current[0] === 'settings' && <SettingsPage />}
          </Boundary>
        )}
      </main>
      <nav className="tabbar" aria-label="Mobile">
        {PAGES.filter(p => PRIMARY.includes(p[0])).map(link)}
        <button aria-expanded={more} className={!PRIMARY.includes(current[0]) ? 'active' : ''} onClick={() => setMore(!more)}><span aria-hidden>⋯</span>More</button>
      </nav>
      {more && <div className="sheet-back" onClick={() => setMore(false)}><nav className="sheet" aria-label="More pages" onClick={e => e.stopPropagation()}>{PAGES.filter(p => !PRIMARY.includes(p[0])).map(link)}</nav></div>}
    </div>
  );
}
