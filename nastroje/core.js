// Jádro hřiště: safetensors, byte-level BPE tokenizer a dopředný průchod modelu z lekce 2 (= Qwen3).
// Čistý JavaScript bez knihoven, aby šel spustit v prohlížeči i v Node (testy).

/* ---------- safetensors ---------- */
function parseSafetensors(buf) {
  const dv = new DataView(buf);
  const n = Number(dv.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  const base = 8 + n, out = {};
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const [s, e] = info.data_offsets, bytes = buf.slice(base + s, base + e);
    let arr;
    if (info.dtype === 'F32') arr = new Float32Array(bytes);
    else if (info.dtype === 'F16') arr = halfToFloat(new Uint16Array(bytes), false);
    else if (info.dtype === 'BF16') arr = halfToFloat(new Uint16Array(bytes), true);
    else throw new Error(`nepodporovaný dtype ${info.dtype} u ${name}`);
    out[name] = { shape: info.shape, data: arr };
  }
  return out;
}
function halfToFloat(u16, bf16) {
  const f = new Float32Array(u16.length);
  if (bf16) { const u32 = new Uint32Array(f.buffer); for (let i = 0; i < u16.length; i++) u32[i] = u16[i] << 16; return f; }
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    f[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return f;
}

/* ---------- byte-level BPE (kompatibilní s HF tokenizers / GPT-2) ---------- */
const PRETOK = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n++); }
  const enc = new Array(256), dec = new Map();
  bs.forEach((b, i) => { enc[b] = String.fromCodePoint(cs[i]); dec.set(String.fromCodePoint(cs[i]), b); });
  return { enc, dec };
}

class Tokenizer {
  constructor(json) {
    this.vocab = new Map(Object.entries(json.model.vocab));
    this.inv = [];
    for (const [t, id] of this.vocab) this.inv[id] = t;
    this.ranks = new Map();
    json.model.merges.forEach((m, i) => { const [a, b] = Array.isArray(m) ? m : m.split(' '); this.ranks.set(a + ' ' + b, i); });
    this.special = new Map();
    for (const t of json.added_tokens || []) { this.special.set(t.content, t.id); this.inv[t.id] = t.content; }
    this.specialIds = new Set(this.special.values());
    const esc = [...this.special.keys()].sort((a, b) => b.length - a.length).map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
    this.specialRe = esc.length ? new RegExp(`(${esc.join('|')})`) : null;
    const { enc, dec } = bytesToUnicode();
    this.benc = enc; this.bdec = dec;
    this.cache = new Map();
    this.utf8 = new TextEncoder();
  }
  bpe(word) {
    if (this.cache.has(word)) return this.cache.get(word);
    let parts = [...word];
    while (parts.length > 1) {
      let best = -1, rank = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + ' ' + parts[i + 1]);
        if (r !== undefined && r < rank) { rank = r; best = i; }
      }
      if (best < 0) break;
      const a = parts[best], b = parts[best + 1], out = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && parts[i] === a && parts[i + 1] === b) { out.push(a + b); i++; } else out.push(parts[i]);
      }
      parts = out;
    }
    const ids = parts.map(p => this.vocab.get(p));
    this.cache.set(word, ids);
    return ids;
  }
  encode(text) {
    const ids = [];
    const chunks = this.specialRe ? text.split(this.specialRe) : [text];
    for (const ch of chunks) {
      if (!ch) continue;
      if (this.special.has(ch)) { ids.push(this.special.get(ch)); continue; }
      for (const m of ch.matchAll(PRETOK)) {
        const w = Array.from(this.utf8.encode(m[0]), b => this.benc[b]).join('');
        ids.push(...this.bpe(w));
      }
    }
    return ids;
  }
  // Bajty jednoho tokenu (speciální tokeny vrací jako text)
  tokenBytes(id) {
    if (this.specialIds.has(id)) return this.utf8.encode(this.inv[id]);
    return Uint8Array.from([...this.inv[id]], c => this.bdec.get(c));
  }
  decode(ids) {
    const parts = ids.map(id => this.tokenBytes(id)), n = parts.reduce((a, p) => a + p.length, 0);
    const all = new Uint8Array(n); let o = 0;
    for (const p of parts) { all.set(p, o); o += p.length; }
    return new TextDecoder().decode(all);
  }
  // Text jednoho tokenu pro zobrazení: neúplné UTF-8 ukáže jako bajty
  tokenLabel(id) {
    if (this.specialIds.has(id)) return this.inv[id];
    const b = this.tokenBytes(id);
    try { return new TextDecoder('utf-8', { fatal: true }).decode(b); }
    catch { return [...b].map(x => '\\x' + x.toString(16).padStart(2, '0')).join(''); }
  }
}

/* ---------- model ---------- */
// y[o] = sum_i W[o, i] x[i]   (W je řádkově uložená matice out × in, jako nn.Linear.weight)
function matvec(W, x, out, rows, cols) {
  for (let o = 0; o < rows; o++) {
    let s = 0;
    const off = o * cols;
    for (let i = 0; i < cols; i++) s += W[off + i] * x[i];
    out[o] = s;
  }
}
function rmsnorm(x, w, out, n, eps) {
  let ss = 0;
  for (let i = 0; i < n; i++) ss += x[i] * x[i];
  const r = 1 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) out[i] = x[i] * r * w[i];
}

class Model {
  constructor(config, tensors) {
    const c = config;
    this.C = c.hidden_size; this.L = c.num_hidden_layers; this.nh = c.num_attention_heads; this.nkv = c.num_key_value_heads;
    this.hd = c.head_dim || this.C / this.nh; this.F = c.intermediate_size; this.V = c.vocab_size;
    this.T = c.max_position_embeddings; this.eps = c.rms_norm_eps ?? 1e-6; this.theta = c.rope_theta ?? 10000;
    const g = n => { const t = tensors[n]; if (!t) throw new Error(`chybí váha ${n}`); return t.data; };
    this.emb = g('model.embed_tokens.weight');
    this.head = tensors['lm_head.weight'] ? tensors['lm_head.weight'].data : this.emb;   // sdílené váhy
    this.normF = g('model.norm.weight');
    this.layers = [];
    for (let l = 0; l < this.L; l++) {
      const p = `model.layers.${l}.`;
      this.layers.push({
        n1: g(p + 'input_layernorm.weight'), n2: g(p + 'post_attention_layernorm.weight'),
        q: g(p + 'self_attn.q_proj.weight'), k: g(p + 'self_attn.k_proj.weight'), v: g(p + 'self_attn.v_proj.weight'), o: g(p + 'self_attn.o_proj.weight'),
        qn: tensors[p + 'self_attn.q_norm.weight']?.data, kn: tensors[p + 'self_attn.k_norm.weight']?.data,
        gate: g(p + 'mlp.gate_proj.weight'), up: g(p + 'mlp.up_proj.weight'), down: g(p + 'mlp.down_proj.weight'),
      });
    }
    // RoPE tabulky (rotate-half): úhel pozice m a dvojice i je m·θ^(-2i/hd)
    const h = this.hd / 2;
    this.cos = new Float32Array(this.T * h); this.sin = new Float32Array(this.T * h);
    for (let m = 0; m < this.T; m++) for (let i = 0; i < h; i++) {
      const a = m / Math.pow(this.theta, (2 * i) / this.hd);
      this.cos[m * h + i] = Math.cos(a); this.sin[m * h + i] = Math.sin(a);
    }
    this.nParams = Object.values(tensors).reduce((a, t) => a + t.data.length, 0);
    const { C, nh, nkv, hd, F, V } = this;
    this.buf = {
      x: new Float32Array(C), xn: new Float32Array(C), q: new Float32Array(nh * hd), k: new Float32Array(nkv * hd), v: new Float32Array(nkv * hd),
      att: new Float32Array(nh * hd), o: new Float32Array(C), g: new Float32Array(F), u: new Float32Array(F), d: new Float32Array(C),
      logits: new Float32Array(V), tmp: new Float32Array(hd), sc: new Float32Array(this.T),
    };
  }
  newCache() {
    const sz = this.T * this.nkv * this.hd;
    return { pos: 0, k: this.layers.map(() => new Float32Array(sz)), v: this.layers.map(() => new Float32Array(sz)) };
  }
  rope(vec, heads, pos) {
    const h = this.hd / 2, hd = this.hd;
    for (let H = 0; H < heads; H++) {
      const b = H * hd;
      for (let i = 0; i < h; i++) {
        const c = this.cos[pos * h + i], s = this.sin[pos * h + i], x1 = vec[b + i], x2 = vec[b + h + i];
        vec[b + i] = x1 * c - x2 * s; vec[b + h + i] = x1 * s + x2 * c;
      }
    }
  }
  // Jeden token na pozici cache.pos → logity. attn (volitelně): pole [L][nh] vah attention přes pozice 0..pos.
  step(id, cache, wantAttn = false) {
    const { C, nh, nkv, hd, F, V, eps, buf } = this, pos = cache.pos;
    if (pos >= this.T) throw new Error('kontext je plný');
    const x = buf.x;
    x.set(this.emb.subarray(id * C, (id + 1) * C));
    const rep = nh / nkv, scale = 1 / Math.sqrt(hd), attn = wantAttn ? [] : null;
    for (let l = 0; l < this.L; l++) {
      const Ly = this.layers[l];
      rmsnorm(x, Ly.n1, buf.xn, C, eps);
      matvec(Ly.q, buf.xn, buf.q, nh * hd, C);
      matvec(Ly.k, buf.xn, buf.k, nkv * hd, C);
      matvec(Ly.v, buf.xn, buf.v, nkv * hd, C);
      if (Ly.qn) for (let H = 0; H < nh; H++) { const s = buf.q.subarray(H * hd, (H + 1) * hd); rmsnorm(s, Ly.qn, buf.tmp, hd, eps); s.set(buf.tmp); }
      if (Ly.kn) for (let H = 0; H < nkv; H++) { const s = buf.k.subarray(H * hd, (H + 1) * hd); rmsnorm(s, Ly.kn, buf.tmp, hd, eps); s.set(buf.tmp); }
      this.rope(buf.q, nh, pos); this.rope(buf.k, nkv, pos);
      const Kc = cache.k[l], Vc = cache.v[l], rowKV = nkv * hd;
      Kc.set(buf.k, pos * rowKV); Vc.set(buf.v, pos * rowKV);
      const layerAttn = wantAttn ? [] : null;
      for (let H = 0; H < nh; H++) {
        const kvh = Math.floor(H / rep), qo = H * hd, sc = buf.sc;
        let mx = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let s = 0; const ko = t * rowKV + kvh * hd;
          for (let i = 0; i < hd; i++) s += buf.q[qo + i] * Kc[ko + i];
          s *= scale; sc[t] = s; if (s > mx) mx = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { sc[t] = Math.exp(sc[t] - mx); sum += sc[t]; }
        for (let i = 0; i < hd; i++) buf.att[qo + i] = 0;
        for (let t = 0; t <= pos; t++) {
          const w = sc[t] / sum, vo = t * rowKV + kvh * hd;
          sc[t] = w;
          for (let i = 0; i < hd; i++) buf.att[qo + i] += w * Vc[vo + i];
        }
        if (wantAttn) layerAttn.push(Float32Array.from(sc.subarray(0, pos + 1)));
      }
      if (wantAttn) attn.push(layerAttn);
      matvec(Ly.o, buf.att, buf.o, C, nh * hd);
      for (let i = 0; i < C; i++) x[i] += buf.o[i];
      rmsnorm(x, Ly.n2, buf.xn, C, eps);
      matvec(Ly.gate, buf.xn, buf.g, F, C);
      matvec(Ly.up, buf.xn, buf.u, F, C);
      for (let i = 0; i < F; i++) { const a = buf.g[i]; buf.g[i] = (a / (1 + Math.exp(-a))) * buf.u[i]; }
      matvec(Ly.down, buf.g, buf.d, C, F);
      for (let i = 0; i < C; i++) x[i] += buf.d[i];
    }
    rmsnorm(x, this.normF, buf.xn, C, eps);
    const logits = new Float32Array(V);
    matvec(this.head, buf.xn, logits, V, C);
    cache.pos++;
    return { logits, attn };
  }
}

/* ---------- vzorkování ---------- */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
// Vrací rozdělení po všech úpravách + seznam kandidátů pro zobrazení.
// Pořadí jako v llama.cpp: penalizace opakování → teplota → top-k → top-p → min-p.
function sampleDist(logits, opts, history) {
  const V = logits.length, z = Float32Array.from(logits);
  const raw = softmax(logits);
  if (opts.repeatPenalty && opts.repeatPenalty !== 1) {
    const seen = new Set(history.slice(-(opts.repeatLastN || 64)));
    for (const t of seen) z[t] = z[t] > 0 ? z[t] / opts.repeatPenalty : z[t] * opts.repeatPenalty;
  }
  const greedy = !(opts.temperature > 0);
  const tau = greedy ? 1 : opts.temperature;
  for (let i = 0; i < V; i++) z[i] /= tau;
  const p = softmax(z);
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => p[b] - p[a]);
  const keep = new Uint8Array(V);
  const k = opts.topK > 0 ? Math.min(opts.topK, V) : V;
  let cum = 0;
  for (let r = 0; r < k; r++) {
    const i = order[r];
    if (opts.topP < 1 && cum > opts.topP) break;           // jako v notebooku: vyřadíme, pokud kumulace PŘED tokenem > p
    if (opts.minP > 0 && p[i] < opts.minP * p[order[0]]) break;
    keep[i] = 1; cum += p[i];
  }
  if (greedy) { keep.fill(0); keep[order[0]] = 1; }
  let s = 0;
  for (let i = 0; i < V; i++) if (keep[i]) s += p[i];
  const final = new Float32Array(V);
  for (let i = 0; i < V; i++) if (keep[i]) final[i] = p[i] / s;
  let ent = 0;
  for (let i = 0; i < V; i++) if (raw[i] > 0) ent -= raw[i] * Math.log2(raw[i]);
  return { raw, adjusted: p, final, order, kept: keep.reduce((a, b) => a + b, 0), entropy: ent };
}
function softmax(z) {
  let mx = -Infinity;
  for (const v of z) if (v > mx) mx = v;
  const out = new Float32Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) { out[i] = Math.exp(z[i] - mx); s += out[i]; }
  for (let i = 0; i < z.length; i++) out[i] /= s;
  return out;
}
function drawFrom(final, rand) {
  let u = rand(), c = 0, last = 0;
  for (let i = 0; i < final.length; i++) { if (final[i] > 0) { c += final[i]; last = i; if (u < c) return i; } }
  return last;
}

if (typeof module !== 'undefined') module.exports = { parseSafetensors, Tokenizer, Model, sampleDist, drawFrom, mulberry32, softmax };
