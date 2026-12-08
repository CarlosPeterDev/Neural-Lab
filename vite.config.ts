import react from '@vitejs/plugin-react';
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

/** Writes dist/sw.js with a precache list of every built file, so the app works offline. */
function serviceWorker(): Plugin {
  let out = 'dist';
  return {
    name: 'nnlab-sw',
    apply: 'build',
    configResolved(c) { out = c.build.outDir; },
    closeBundle() {
      const files: string[] = [];
      const walk = (d: string) => { for (const f of readdirSync(d)) { const p = join(d, f); if (statSync(p).isDirectory()) walk(p); else if (f !== 'sw.js') files.push(p); } };
      walk(out);
      const urls = files.map(f => '/' + relative(out, f).replace(/\\/g, '/')).sort();
      const hash = createHash('sha256');
      for (const f of files.sort()) hash.update(readFileSync(f));
      const template = readFileSync('sw.template.js', 'utf8');
      writeFileSync(join(out, 'sw.js'), template.replace('__VERSION__', hash.digest('hex').slice(0, 12)).replace('__FILES__', JSON.stringify(['/', ...urls])));
    },
  };
}

export default defineConfig({ plugins: [react(), serviceWorker()], worker: { format: 'es' }, test: { testTimeout: 30_000 } } as Parameters<typeof defineConfig>[0]);
