import { useEffect, useState } from 'react';
import { LIMITS } from '../core/types';
import { profileFor, type Quality, type Theme } from '../state/settings';
import { eraseEverything, updateSettings, useApp } from '../state/store';
import * as db from '../storage/db';
import { Card, Field, Select } from '../ui/components';

interface InstallEvent extends Event { prompt(): Promise<void>; }
let installEvent: InstallEvent | null = null;
window.addEventListener('beforeinstallprompt', e => { e.preventDefault(); installEvent = e as InstallEvent; });

export function SettingsPage() {
  const { settings } = useApp();
  const q = profileFor(settings.quality);
  const [gpu, setGpu] = useState('checking…');
  useEffect(() => {
    const g = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    if (!g) { setGpu('not exposed by this browser'); return; }
    g.requestAdapter().then(a => setGpu(a ? 'an adapter is available' : 'present, but no usable adapter'), () => setGpu('present, but initialisation failed'));
  }, []);
  return (
    <div className="grid two">
      <Card title="Appearance and performance">
        <Field label="Theme"><Select<Theme> label="Theme" value={settings.theme} options={['system', 'light', 'dark']} labels={{ system: 'Follow system', light: 'Light', dark: 'Dark' }} onChange={theme => updateSettings({ theme })} /></Field>
        <Field label="Visualisation quality"><Select<Quality> label="Quality" value={settings.quality} options={['auto', 'low', 'medium', 'high']} labels={{ auto: 'Automatic', low: 'Low (battery saver)', medium: 'Medium', high: 'High' }} onChange={quality => updateSettings({ quality })} /></Field>
        <p className="muted">Active profile: {q.tier}. Boundary {q.boundaryRes}×{q.boundaryRes}, redraw at most every {q.snapshotMs} ms, up to {q.maxNodes} neurons per layer and {q.maxEdges} connections drawn. Quality never changes the training results.</p>
      </Card>
      <Card title="Compute">
        <p>Training runs on the CPU in a Web Worker, in double precision.</p>
        <p>WebGPU: <b>{gpu}</b>. It is not used for training. For networks of this size the cost of moving data to the GPU is expected to outweigh the gain, and GPU 32-bit arithmetic would break exact reproducibility across devices.</p>
        <p className="muted">Limits: {LIMITS.maxLayers} layers, {LIMITS.maxUnits} units per layer, {LIMITS.maxParams.toLocaleString()} parameters, {LIMITS.maxRows.toLocaleString()} data rows.</p>
      </Card>
      <Card title="Install">
        <p>This app can be installed and works offline after the first visit.</p>
        <button onClick={() => { if (installEvent) installEvent.prompt(); else alert('Use your browser menu → “Install app” or “Add to Home screen”.'); }}>Install app</button>
      </Card>
      <Card title="Data and privacy">
        <p>Everything stays in this browser. No account, no server, no analytics.</p>
        <p className="muted">Storage: {db.persistent ? 'IndexedDB' : 'unavailable (memory only)'}</p>
        <button className="danger" onClick={() => { if (confirm('Delete all experiments, runs and the current workspace?')) eraseEverything(); }}>Erase all local data</button>
      </Card>
    </div>
  );
}
