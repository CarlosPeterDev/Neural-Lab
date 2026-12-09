import type { HelpEntry } from './help';

const visible = (el: Element) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };

export function findCard(title: string): HTMLElement | null {
  const wanted = title.split('|');
  for (const h of document.querySelectorAll('main .card > header h2')) {
    const t = h.textContent ?? '';
    if (wanted.some(w => t.startsWith(w))) return h.closest<HTMLElement>('.card');
  }
  return null;
}

/** Opens a collapsed card so its controls exist in the page. */
export function openCard(title: string): void {
  findCard(title)?.querySelector<HTMLButtonElement>(':scope > header button.collapse[aria-expanded="false"]')?.click();
}

export function findAll(entry: HelpEntry): HTMLElement[] {
  const root: ParentNode | null = entry.card ? findCard(entry.card) : document;
  if (!root) return [];
  const [kind, ...rest] = entry.find.split(':');
  const arg = rest.join(':');
  if (kind === 'card') return root instanceof HTMLElement ? [root] : [];
  const list = (sel: string) => [...root.querySelectorAll<HTMLElement>(sel)];
  const matches = kind === 'btn' ? list('button:not(.collapse), .button').filter(b => (b.textContent ?? '').trim().startsWith(arg))
    : kind === 'aria' ? list('[aria-label]').filter(el => { const l = el.getAttribute('aria-label')!; return l === arg || (arg === 'Gradient clip' && l.startsWith(arg)); })
    : list(arg);
  return matches.filter(visible);
}

export const findTarget = (entry: HelpEntry): HTMLElement | null => findAll(entry)[0] ?? null;
