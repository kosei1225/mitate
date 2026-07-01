// 見立て (Mitate) — あなたの世界の見え方マップ
// 完全クライアントサイド。写真は端末から外に出ません。
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2/+esm";

env.allowLocalModels = false;          // モデルは Hugging Face から取得
env.useBrowserCache = true;

const GALLERY_SIZE = 48;               // 最初に集める絵画の枚数
const CAND_COUNT = 6;                  // 候補として見せる枚数
const MODEL = "Xenova/clip-vit-base-patch32";
const IIIF = (id, w = 400) => `https://www.artic.edu/iiif/2/${id}/full/${w},/0/default.jpg`;

const app = document.getElementById("app");
let extractor = null;                  // CLIP 画像エンベッダ
let gallery = [];                      // [{id,title,artist,date,url,emb:Float32Array,x,y}]

// ---------- 永続化 ----------
const PICKS_KEY = "mitate.picks.v1";
const loadPicks = () => JSON.parse(localStorage.getItem(PICKS_KEY) || "[]");
const savePicks = (p) => localStorage.setItem(PICKS_KEY, JSON.stringify(p));

function idb() {
  return new Promise((res, rej) => {
    const r = indexedDB.open("mitate", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("kv");
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}
async function idbGet(key) {
  const db = await idb();
  return new Promise((res) => {
    const tx = db.transaction("kv").objectStore("kv").get(key);
    tx.onsuccess = () => res(tx.result);
    tx.onerror = () => res(null);
  });
}
async function idbSet(key, val) {
  const db = await idb();
  return new Promise((res) => {
    const tx = db.transaction("kv", "readwrite").objectStore("kv").put(val, key);
    tx.onsuccess = () => res(true);
    tx.onerror = () => res(false);
  });
}

// ---------- 数学 ----------
function normalize(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / s;
  return out;
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// 上位2主成分で2次元配置（星座マップ用）
function pca2(vecs) {
  const n = vecs.length, d = vecs[0].length;
  const mean = new Float32Array(d);
  for (const v of vecs) for (let i = 0; i < d; i++) mean[i] += v[i] / n;
  const X = vecs.map((v) => { const o = new Float32Array(d); for (let i = 0; i < d; i++) o[i] = v[i] - mean[i]; return o; });
  const randUnit = (seed) => { const v = new Float32Array(d); for (let i = 0; i < d; i++) v[i] = Math.sin(seed * 12.9 + i * 7.13); return normalize(v); };
  const topEig = (excl) => {
    let v = randUnit(excl.length + 1);
    for (let it = 0; it < 24; it++) {
      const u = new Float32Array(d);
      for (const x of X) { const p = dot(x, v); for (let i = 0; i < d; i++) u[i] += p * x[i]; }
      for (const e of excl) { const p = dot(u, e); for (let i = 0; i < d; i++) u[i] -= p * e[i]; }
      v = normalize(u);
    }
    return v;
  };
  const pc1 = topEig([]), pc2 = topEig([pc1]);
  const coords = X.map((x) => [dot(x, pc1), dot(x, pc2)]);
  // -1..1 に正規化
  let maxA = 1e-6, maxB = 1e-6;
  for (const [a, b] of coords) { maxA = Math.max(maxA, Math.abs(a)); maxB = Math.max(maxB, Math.abs(b)); }
  return coords.map(([a, b]) => [a / maxA, b / maxB]);
}

// ---------- ギャラリー取得 ----------
async function fetchArtworks(need) {
  const out = [];
  const fields = "id,title,artist_title,date_display,image_id,is_public_domain";
  for (let page = 1; page <= 8 && out.length < need; page++) {
    const url = `https://api.artic.edu/api/v1/artworks?fields=${fields}&limit=100&page=${page}`;
    let data;
    try { data = await (await fetch(url)).json(); } catch { break; }
    for (const a of data.data || []) {
      if (a.is_public_domain && a.image_id && a.title) {
        out.push({ id: a.id, title: a.title, artist: a.artist_title || "作者不詳", date: a.date_display || "", image_id: a.image_id });
        if (out.length >= need) break;
      }
    }
  }
  return out;
}

// ---------- エンベッダ ----------
async function getExtractor(onProgress) {
  if (extractor) return extractor;
  // wasm + q8（量子化）で固定: 軽量(約80MB)・全環境で安定動作。検証済み。
  extractor = await pipeline("image-feature-extraction", MODEL, {
    device: "wasm",
    dtype: "q8",
    progress_callback: (p) => { if (p.status === "progress" && onProgress) onProgress(p); },
  });
  return extractor;
}
async function embed(imageSource) {
  const ex = await getExtractor();
  const out = await ex(imageSource);
  return normalize(out.data);
}

// ---------- ギャラリー準備（初回のみ・以後キャッシュ） ----------
async function ensureGallery(render) {
  const cached = await idbGet("gallery.v1");
  if (cached && cached.length >= 10) {
    gallery = cached.map((g) => ({ ...g, emb: new Float32Array(g.emb) }));
    return;
  }
  let total = 0, done = 0;
  const setBar = (label) => render(loadingScreen(label, total ? done / total : 0));
  setBar("作品を集めています…");
  const arts = await fetchArtworks(GALLERY_SIZE);
  total = arts.length;
  setBar("モデルを読み込んでいます…（初回のみ）");
  await getExtractor((p) => setBar(`AIを準備中… ${Math.round(p.progress || 0)}%`));

  const built = [];
  for (const a of arts) {
    done++;
    setBar(`絵画を読み解いています… ${done} / ${total}`);
    try {
      const emb = await embed(IIIF(a.image_id, 224));
      built.push({ id: a.id, title: a.title, artist: a.artist, date: a.date, url: IIIF(a.image_id, 400), emb });
    } catch { /* 画像取得失敗はスキップ */ }
  }
  if (built.length < 4) throw new Error("作品を十分に集められませんでした。通信環境をご確認ください。");

  const coords = pca2(built.map((b) => b.emb));
  built.forEach((b, i) => { b.x = coords[i][0]; b.y = coords[i][1]; });
  gallery = built;
  await idbSet("gallery.v1", built.map((b) => ({ ...b, emb: Array.from(b.emb) })));
}

// キャッシュ済みギャラリーをメモリに復元（地図の背景星に必要）
async function loadGalleryFromCache() {
  if (gallery.length) return;
  const cached = await idbGet("gallery.v1");
  if (cached && cached.length) gallery = cached.map((g) => ({ ...g, emb: new Float32Array(g.emb) }));
}

async function gotoMap() {
  await loadGalleryFromCache();
  mount(mapScreen());
}

// ---------- マッチング ----------
function matchCandidates(photoEmb) {
  return gallery
    .map((g) => ({ g, score: dot(photoEmb, g.emb) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, CAND_COUNT)
    .map((x) => x.g);
}

// 写真を縮小して dataURL 化（保存用サムネ）
function fileToThumb(file, size = 256) {
  return new Promise((res) => {
    const img = new Image();
    img.onload = () => {
      const s = Math.min(img.width, img.height);
      const c = document.createElement("canvas");
      c.width = c.height = size;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, size, size);
      res(c.toDataURL("image/jpeg", 0.8));
    };
    img.src = URL.createObjectURL(file);
  });
}

async function tryGeo() {
  return new Promise((res) => {
    if (!navigator.geolocation) return res(null);
    navigator.geolocation.getCurrentPosition(
      (p) => res({ lat: p.coords.latitude, lng: p.coords.longitude }),
      () => res(null),
      { timeout: 4000, maximumAge: 600000 }
    );
  });
}

// =================== 画面 ===================
function clear() { app.innerHTML = ""; }
function mount(node) { clear(); app.appendChild(node); }
function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }

function homeScreen() {
  const picks = loadPicks();
  const s = el(`<div class="screen">
    <h1 class="brand">見立て</h1>
    <div class="tagline">同じ世界を、人はそれぞれ違うふうに見ている。<br>あなたが撮った景色に、いちばん"ピンとくる"絵を。<br>その積み重ねが、あなただけの世界地図になる。</div>
    <div class="center">
      <div class="photo-frame" style="max-width:240px;">
        <div class="muted" style="padding:20px;line-height:1.9">📷 → 🎨<br>写真をひとつ選んで<br>はじめましょう</div>
      </div>
      <button class="btn block" id="start">写真を選ぶ</button>
      <button class="btn ghost block" id="tomap">🗺 世界地図を見る（${picks.length}）</button>
      <div class="muted">写真は端末の外に出ません</div>
    </div>
    <input type="file" id="file" accept="image/*" hidden />
  </div>`);
  s.querySelector("#start").onclick = () => s.querySelector("#file").click();
  s.querySelector("#tomap").onclick = () => gotoMap();
  s.querySelector("#file").onchange = (e) => { const f = e.target.files[0]; if (f) startFlow(f); };
  return s;
}

function loadingScreen(label, ratio = null) {
  return el(`<div class="screen"><div class="center">
    <div class="ring"></div>
    <div style="font-family:var(--serif);font-size:16px;letter-spacing:.06em">${label}</div>
    ${ratio !== null ? `<div class="bar"><i style="width:${Math.round(ratio * 100)}%"></i></div>` : ""}
    <div class="muted">初回は少し時間がかかります（次回からは一瞬）</div>
  </div></div>`);
}

function errorScreen(msg) {
  const s = el(`<div class="screen"><div class="center">
    <div style="font-size:34px">🌫</div>
    <div style="font-family:var(--serif);font-size:16px">${msg}</div>
    <button class="btn" id="back">もどる</button>
  </div></div>`);
  s.querySelector("#back").onclick = () => mount(homeScreen());
  return s;
}

async function startFlow(file) {
  try {
    mount(loadingScreen("はじまりの準備をしています…"));
    await ensureGallery(mount);

    mount(loadingScreen("あなたの一枚を見つめています…"));
    const [thumb, photoEmb, geo] = await Promise.all([
      fileToThumb(file),
      fileToThumb(file, 224).then((d) => embed(d)),
      tryGeo(),
    ]);
    const cands = matchCandidates(photoEmb);
    mount(candidatesScreen(thumb, cands, geo));
  } catch (e) {
    mount(errorScreen(e.message || "うまくいきませんでした"));
  }
}

function candidatesScreen(thumb, cands, geo) {
  const s = el(`<div class="screen">
    <div class="topbar">
      <button class="iconbtn" id="back">‹ もどる</button>
      <div class="ttl">どれがピンとくる？</div>
      <span style="width:48px"></span>
    </div>
    <div class="photo-frame" style="max-width:160px;margin:0 auto 14px;border-radius:14px">
      <img src="${thumb}" alt="あなたの写真" />
    </div>
    <div class="muted" style="text-align:center;margin-bottom:10px">この景色を、あなたはどの世界として見ますか</div>
    <div class="cand-grid" id="grid"></div>
    <div style="height:18px"></div>
  </div>`);
  s.querySelector("#back").onclick = () => mount(homeScreen());
  const grid = s.querySelector("#grid");
  for (const g of cands) {
    const c = el(`<div class="cand">
      <img src="${g.url}" loading="lazy" alt="${g.title}" />
      <div class="meta"><b>${g.title}</b><span>${g.artist}${g.date ? " · " + g.date : ""}</span></div>
    </div>`);
    c.onclick = () => pickPainting(thumb, g, geo);
    grid.appendChild(c);
  }
  const none = el(`<div class="none-card">どれもピンとこない（なしを選ぶ）</div>`);
  none.onclick = () => pickPainting(thumb, null, geo);
  grid.appendChild(none);
  return s;
}

function pickPainting(thumb, g, geo) {
  const picks = loadPicks();
  picks.push({
    t: Date.now(),
    thumb,
    painting: g ? { id: g.id, title: g.title, artist: g.artist, date: g.date, url: g.url, x: g.x, y: g.y } : null,
    geo: geo || null,
  });
  savePicks(picks);
  mount(savedScreen(thumb, g));
}

function savedScreen(thumb, g) {
  const picks = loadPicks();
  const body = g
    ? `<div class="pair">
        <figure><img src="${thumb}"><figcaption>あなたの世界</figcaption></figure>
        <figure><img src="${g.url}"><figcaption>${g.artist}</figcaption></figure>
      </div>
      <h3>${g.title}</h3>
      <div class="by">${g.artist}${g.date ? " · " + g.date : ""}</div>`
    : `<div class="photo-frame" style="max-width:200px;margin:0 auto"><img src="${thumb}"></div>
      <h3 style="text-align:center">まだ、この景色に重なる絵はない</h3>
      <div class="by" style="text-align:center">それも、あなただけの見え方です</div>`;
  const s = el(`<div class="screen">
    <div class="topbar"><span style="width:48px"></span><div class="ttl">記録しました</div><span style="width:48px"></span></div>
    <div class="center" style="gap:14px">
      <div style="width:100%">${body}</div>
      <div class="pill">あなたの世界地図に ${picks.length} 個目の星が灯りました</div>
      <div class="footnav" style="width:100%">
        <button class="btn ghost" id="more" style="flex:1">もう一枚</button>
        <button class="btn" id="map" style="flex:1">世界地図を見る 🗺</button>
      </div>
    </div>
  </div>`);
  s.querySelector("#more").onclick = () => mount(homeScreen());
  s.querySelector("#map").onclick = () => gotoMap();
  return s;
}

function mapScreen() {
  const picks = loadPicks().filter((p) => p.painting);
  const s = el(`<div class="screen">
    <div class="topbar">
      <button class="iconbtn" id="back">‹ ホーム</button>
      <div class="ttl">あなたの世界地図</div>
      <button class="iconbtn" id="share">共有</button>
    </div>
    <div class="map-wrap" id="wrap"><div class="map-canvas" id="canvas"></div></div>
    <div class="muted" style="text-align:center;padding:10px 0 16px">
      ${picks.length ? "光る絵があなたの選んだ世界。淡い点は、まだ出会っていない見え方。" : ""}
    </div>
  </div>`);
  s.querySelector("#back").onclick = () => mount(homeScreen());
  s.querySelector("#share").onclick = () => shareMap(picks.length);
  const canvas = s.querySelector("#canvas");

  if (!picks.length) {
    canvas.innerHTML = `<div class="empty-hint">まだ星がありません。<br>写真を選んで、最初の見立てを記録しましょう。</div>`;
    return s;
  }

  // 全ギャラリーを淡い星として配置（出会っていない見え方）
  const place = (x, y) => ({ left: (x * 0.42 + 0.5) * 100 + "%", top: (y * 0.42 + 0.5) * 100 + "%" });
  for (const g of gallery) {
    const p = place(g.x, g.y);
    const sz = 2 + Math.random() * 2;
    const star = el(`<div class="star"></div>`);
    Object.assign(star.style, { left: p.left, top: p.top, width: sz + "px", height: sz + "px" });
    canvas.appendChild(star);
  }
  // 旅の線（時間順）— viewBox 0..100 で描く
  const ordered = [...picks].sort((a, b) => a.t - b.t);
  const px = (x) => ((x * 0.42 + 0.5) * 100).toFixed(2);
  const py = (y) => ((y * 0.42 + 0.5) * 100).toFixed(2);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("style", "position:absolute;inset:0;width:100%;height:100%;pointer-events:none");
  const d = ordered.map((p, i) => `${i ? "L" : "M"}${px(p.painting.x)} ${py(p.painting.y)}`).join(" ");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", d);
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "rgba(217,168,102,.35)");
  path.setAttribute("stroke-width", "1.2");
  path.setAttribute("vector-effect", "non-scaling-stroke");
  svg.appendChild(path);
  canvas.appendChild(svg);

  // 選んだ絵画
  for (const p of picks) {
    const pos = place(p.painting.x, p.painting.y);
    const pick = el(`<div class="pick" style="left:${pos.left};top:${pos.top}"><img src="${p.painting.url}"></div>`);
    pick.onclick = () => openDetail(p);
    canvas.appendChild(pick);
  }
  return s;
}

function shareMap(count) {
  const text = `見立て — 私だけの世界地図に ${count} 個の見え方が灯りました。あなたはこの世界を、どんな絵として見ますか？`;
  if (navigator.share) navigator.share({ title: "見立て", text }).catch(() => {});
  else { navigator.clipboard?.writeText(text); alert("共有テキストをコピーしました:\n\n" + text); }
}

function openDetail(p) {
  const g = p.painting;
  const bg = el(`<div class="sheet-bg"><div class="sheet">
    <div class="pair">
      <figure><img src="${p.thumb}"><figcaption>あなたが撮った景色</figcaption></figure>
      <figure><img src="${g.url}"><figcaption>あなたが選んだ世界</figcaption></figure>
    </div>
    <h3>${g.title}</h3>
    <div class="by">${g.artist}${g.date ? " · " + g.date : ""}</div>
    <div style="height:14px"></div>
    <button class="btn ghost block" id="close">とじる</button>
  </div></div>`);
  bg.onclick = (e) => { if (e.target === bg) bg.remove(); };
  bg.querySelector("#close").onclick = () => bg.remove();
  document.body.appendChild(bg);
}

// ---------- 起動 ----------
mount(homeScreen());
