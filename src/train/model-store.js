// Persistent "default model" storage for the browser trainer.
//
// IndexedDB is the primary store (models are a few megabytes); localStorage is
// a fallback for browsers or contexts where IndexedDB is unavailable. The
// stored record is { model: <trainer JSON>, meta: {...} }.

const DB_NAME = "ttr-trainer";
const DB_VERSION = 1;
const STORE = "models";
const KEY = "default";
const LS_KEY = "ttr.trainer.default.v1";

function openDB() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB is not available"));
      return;
    }
    let request;
    try {
      request = indexedDB.open(DB_NAME, DB_VERSION);
    } catch (err) {
      reject(err);
      return;
    }
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE)) db.createObjectStore(STORE);
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("IndexedDB open failed"));
    request.onblocked = () => reject(new Error("IndexedDB is blocked by another tab"));
  });
}

async function withStore(mode, fn) {
  const db = await openDB();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const store = tx.objectStore(STORE);
      let result;
      const req = fn(store);
      if (req) {
        req.onsuccess = () => { result = req.result; };
        req.onerror = () => reject(req.error ?? new Error("IndexedDB request failed"));
      }
      tx.oncomplete = () => resolve(result);
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction failed"));
      tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction aborted"));
    });
  } finally {
    db.close();
  }
}

export async function loadDefaultModel() {
  try {
    const rec = await withStore("readonly", (store) => store.get(KEY));
    if (rec?.model) return { model: rec.model, meta: rec.meta ?? {}, storage: "indexeddb" };
  } catch {
    // fall through to localStorage
  }
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (raw) {
      const rec = JSON.parse(raw);
      if (rec?.model) return { model: rec.model, meta: rec.meta ?? {}, storage: "localstorage" };
    }
  } catch {
    // ignore
  }
  return null;
}

export async function saveDefaultModel(model, meta) {
  const record = { model, meta, savedAt: new Date().toISOString() };
  try {
    await withStore("readwrite", (store) => store.put(record, KEY));
    return "indexeddb";
  } catch {
    // fall through to localStorage
  }
  try {
    localStorage.setItem(LS_KEY, JSON.stringify(record));
    return "localstorage";
  } catch {
    throw new Error("Browser storage is full or unavailable — use Download model.json instead");
  }
}

export async function clearDefaultModel() {
  try {
    await withStore("readwrite", (store) => store.delete(KEY));
  } catch {
    // ignore
  }
  try {
    localStorage.removeItem(LS_KEY);
  } catch {
    // ignore
  }
}
