// Web Worker: loads mme2_web.wasm, switches models, embeds text / images. Messages: {id, op, ...} -> {id, ok, ...}
// Multi-thread build when the page is cross-origin isolated (needs COOP/COEP headers: web/serve.py), else single thread.
const MT = self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined';
const BASE = MT ? '../mme2_web_mt.js' : '../mme2_web.js';
importScripts(BASE);
// Emscripten starts its pthread workers from this very script (name 'em-pthread'): the engine script alone handles them.
const IS_PTHREAD = self.name === 'em-pthread';
let M = null, api = null, threads = 1, towers = 0;
const current = { image: null, text: null };   // model key loaded per kind: the two towers load independently

async function init() {
  if (M) return;
  const opt = { locateFile: (f) => '../' + f };
  if (MT) opt.mainScriptUrlOrBlob = new URL(BASE, self.location.href).href;   // pthread workers start from this script
  M = await Mme2Module(opt);
  if (MT) threads = M.cwrap('mme2w_set_threads', 'number', ['number'])(Math.max(1, Math.min(12, self.navigator.hardwareConcurrency || 4)));
  api = {
    load: M.cwrap('mme2w_load', 'number', ['number', 'number']),
    loadTok: M.cwrap('mme2w_load_tokenizer', 'number', ['number', 'number']),
    text: M.cwrap('mme2w_embed_text', 'number', ['string', 'number']),
    rgba: M.cwrap('mme2w_embed_rgba', 'number', ['number', 'number', 'number', 'number', 'number']),
  };
}

// Downloads url straight into a malloc'd WASM buffer (cached in the Cache API), reporting progress.
async function fetchInto(url, label) {
  let cache = null, res = null;
  try { cache = await caches.open('mme2-models'); res = await cache.match(url); } catch (e) {}
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error(url + ': HTTP ' + res.status);
    if (cache) { try { await cache.put(url, res.clone()); } catch (e) {} }
  }
  const total = +res.headers.get('content-length') || 0;
  if (!total) { const b = new Uint8Array(await res.arrayBuffer()); const p = M._malloc(b.length); M.HEAPU8.set(b, p); return [p, b.length]; }
  const ptr = M._malloc(total);
  if (!ptr) throw new Error('out of memory');
  const rd = res.body.getReader();
  let got = 0, last = 0;
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    M.HEAPU8.set(value, ptr + got);      // re-read HEAPU8 each time: memory growth replaces the view
    got += value.length;
    if (got - last > (4 << 20)) { last = got; postMessage({ progress: got / total, label }); }
  }
  return [ptr, got];
}

const ops = {
  // kind 'image' (image-only or combined file) or 'text' (text-only file + tokenizer)
  async load({ model, tokenizer, key, kind }) {
    await init();
    kind = kind === 'text' ? 'text' : 'image';
    if (current[kind] === key) return { reused: true, towers };
    current[kind] = null;
    if (tokenizer) {
      postMessage({ progress: 0, label: 'tokenizer' });
      const [tp, tn] = await fetchInto(tokenizer, 'tokenizer');
      const rc = api.loadTok(tp, tn);
      M._free(tp);
      if (rc) throw new Error('bad tokenizer ' + tokenizer);
    }
    const [ptr, size] = await fetchInto(model, 'model');
    towers = api.load(ptr, size);
    if (towers < 0) throw new Error('bad model ' + model);
    current[kind] = key;
    return { size, threads, mt: MT, towers };   // towers available now: 1 = text, 2 = vision
  },
  async info() { return { mt: MT, threads, towers }; },
  async unload({ kind }) { towers = M.ccall('mme2w_unload', 'number', ['number'], [kind === 'text' ? 1 : 2]); current[kind === 'text' ? 'text' : 'image'] = null; return { towers }; },
  async text({ text }) {
    const out = M._malloc(1024 * 4);
    const rc = api.text(text, out);
    const v = rc ? null : M.HEAPF32.slice(out >> 2, (out >> 2) + 1024);
    M._free(out);
    if (!v) throw new Error('text embedding failed');
    return { vec: v };
  },
  async image({ blob, size }) {
    const bmp = await createImageBitmap(blob);
    const c = new OffscreenCanvas(bmp.width, bmp.height), g = c.getContext('2d');
    g.drawImage(bmp, 0, 0);
    const d = g.getImageData(0, 0, bmp.width, bmp.height).data;
    const p = M._malloc(d.length); M.HEAPU8.set(d, p);
    const out = M._malloc(1024 * 4);
    const rc = api.rgba(p, bmp.width, bmp.height, size || 224, out);
    const v = rc ? null : M.HEAPF32.slice(out >> 2, (out >> 2) + 1024);
    M._free(p); M._free(out); bmp.close();
    if (!v) throw new Error('image embedding failed');
    return { vec: v };
  },
};

if (!IS_PTHREAD) onmessage = async (e) => {
  const { id, op } = e.data;
  try { postMessage({ id, ok: true, ...(await ops[op](e.data)) }); }
  catch (err) { postMessage({ id, ok: false, error: String(err && err.message || err) }); }
};
