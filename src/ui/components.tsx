import { useEffect, useState, type ReactNode } from 'react';

export function Card({ title, actions, children, collapsible = false, defaultOpen = true, className = '' }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; collapsible?: boolean; defaultOpen?: boolean; className?: string }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className={`card ${className}`}>
      {title && (
        <header>
          {collapsible
            ? <button className="collapse" aria-expanded={open} onClick={() => setOpen(!open)}><span>{open ? '▾' : '▸'}</span><h2>{title}</h2></button>
            : <h2>{title}</h2>}
          {actions && <div className="actions">{actions}</div>}
        </header>
      )}
      {(!collapsible || open) && <div className="body">{children}</div>}
    </section>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return <label className="field"><span>{label}</span>{children}{hint && <small>{hint}</small>}</label>;
}

/** Numeric input that commits on blur/Enter, so partial typing does not trigger updates. */
export function Num({ value, onCommit, min, max, step, disabled, label }: { value: number; onCommit: (v: number) => void; min?: number; max?: number; step?: number; disabled?: boolean; label?: string }) {
  const show = (v: number) => String(Number(v.toPrecision(7)));
  const [text, setText] = useState(show(value));
  useEffect(() => setText(show(value)), [value]);
  const commit = () => {
    let v = Number(text);
    if (text.trim() === '' || !Number.isFinite(v)) { setText(show(value)); return; }
    if (min !== undefined) v = Math.max(min, v);
    if (max !== undefined) v = Math.min(max, v);
    setText(show(v));
    if (show(v) !== show(value)) onCommit(v);
  };
  return <input type="number" inputMode="decimal" aria-label={label} value={text} min={min} max={max} step={step ?? 'any'} disabled={disabled} onChange={e => setText(e.target.value)} onBlur={commit} onKeyDown={e => { if (e.key === 'Enter') commit(); }} />;
}

export function Select<T extends string>({ value, options, onChange, labels, label }: { value: T; options: readonly T[]; onChange: (v: T) => void; labels?: Record<string, string>; label?: string }) {
  return <select aria-label={label} value={value} onChange={e => onChange(e.target.value as T)}>{options.map(o => <option key={o} value={o}>{labels?.[o] ?? o}</option>)}</select>;
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return <div className="stat"><span>{label}</span><b>{value}</b>{sub && <small>{sub}</small>}</div>;
}

export function download(filename: string, text: string, type = 'application/json') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url; a.download = filename.replace(/[^\p{L}\p{N} ._-]+/gu, '_');
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function FileButton({ accept, onText, onError, children }: { accept: string; onText: (text: string, name: string) => void; onError: (e: unknown) => void; children: ReactNode }) {
  return (
    <label className="button">
      {children}
      <input type="file" accept={accept} hidden onChange={async e => {
        const input = e.currentTarget, f = input.files?.[0];
        if (!f) return;
        try {
          if (f.size > 30_000_000) throw new Error('File is too large (limit 30 MB).');
          onText(await f.text(), f.name);
        } catch (err) { onError(err); }
        input.value = '';
      }} />
    </label>
  );
}
