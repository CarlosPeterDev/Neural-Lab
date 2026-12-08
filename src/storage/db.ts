/** IndexedDB persistence; falls back to memory (and says so) when storage is unavailable. */
type Store = 'experiments' | 'advRuns' | 'kv';
let dbp: Promise<IDBDatabase | null> | null = null;
const memory: Record<Store, Map<string, unknown>> = { experiments: new Map(), advRuns: new Map(), kv: new Map() };
export let persistent = true;

function open(): Promise<IDBDatabase | null> {
  dbp ??= new Promise(resolve => {
    const off = () => { persistent = false; resolve(null); };
    try {
      const req = indexedDB.open('nn-lab', 1);
      req.onupgradeneeded = () => { for (const s of ['experiments', 'advRuns', 'kv']) if (!req.result.objectStoreNames.contains(s)) req.result.createObjectStore(s); };
      req.onsuccess = () => resolve(req.result);
      req.onerror = off;
    } catch { off(); }
  });
  return dbp;
}

function wrap<T>(db: IDBDatabase, store: Store, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest): Promise<T> {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, mode);
    const req = fn(tx.objectStore(store));
    tx.oncomplete = () => resolve(req.result as T);
    tx.onerror = tx.onabort = () => reject(tx.error ?? new Error('Storage error'));
  });
}

export async function put(store: Store, key: string, value: unknown): Promise<void> {
  const db = await open();
  if (!db) { memory[store].set(key, value); return; }
  await wrap(db, store, 'readwrite', s => s.put(value, key));
}
export async function get<T>(store: Store, key: string): Promise<T | undefined> {
  const db = await open();
  return db ? wrap<T>(db, store, 'readonly', s => s.get(key)) : (memory[store].get(key) as T | undefined);
}
export async function all<T>(store: Store): Promise<T[]> {
  const db = await open();
  return db ? wrap<T[]>(db, store, 'readonly', s => s.getAll()) : ([...memory[store].values()] as T[]);
}
export async function remove(store: Store, key: string): Promise<void> {
  const db = await open();
  if (!db) { memory[store].delete(key); return; }
  await wrap(db, store, 'readwrite', s => s.delete(key));
}
export async function clearAll(): Promise<void> {
  const db = await open();
  for (const s of ['experiments', 'advRuns', 'kv'] as Store[]) {
    if (db) await wrap(db, s, 'readwrite', o => o.clear());
    memory[s].clear();
  }
}
