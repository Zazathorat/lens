"use client";

/**
 * Minimal IndexedDB cache for embeddings + thumbnails.
 * Everything stays in the visitor's browser; nothing is uploaded.
 */
const DB_NAME = "lens";
const STORE = "items";
const VERSION = 1;

export type StoredItem = {
  key: string; // `${model}:${source}:${id}`
  id: string;
  source: "demo" | "user";
  name: string;
  vec: Float32Array;
  thumb?: Blob | null;
  width?: number;
  height?: number;
  addedAt: number;
};

let dbp: Promise<IDBDatabase> | null = null;

function open(): Promise<IDBDatabase> {
  if (dbp) return dbp;
  dbp = new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) db.createObjectStore(STORE, { keyPath: "key" });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbp;
}

function tx<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T> | void): Promise<T | undefined> {
  return open().then(
    (db) =>
      new Promise<T | undefined>((resolve, reject) => {
        const t = db.transaction(STORE, mode);
        const req = fn(t.objectStore(STORE));
        t.oncomplete = () => resolve(req ? (req as IDBRequest<T>).result : undefined);
        t.onerror = () => reject(t.error);
      }),
  );
}

export const cache = {
  async all(): Promise<StoredItem[]> {
    try {
      return ((await tx<StoredItem[]>("readonly", (s) => s.getAll())) ?? []) as StoredItem[];
    } catch {
      return [];
    }
  },
  async putMany(items: StoredItem[]): Promise<void> {
    if (!items.length) return;
    await tx("readwrite", (s) => {
      for (const it of items) s.put(it);
    });
  },
  async clear(source?: "demo" | "user"): Promise<void> {
    if (!source) {
      await tx("readwrite", (s) => s.clear());
      return;
    }
    const all = await cache.all();
    await tx("readwrite", (s) => {
      for (const it of all) if (it.source === source) s.delete(it.key);
    });
  },
};
