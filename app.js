// 見立て (Mitate) — あなたの世界の見え方マップ
// 完全クライアントサイド。写真は端末から外に出ません。
// 絵画の埋め込みは事前計算済み(gallery.json)。写真選択時に必要な通信はAIモデルの初回DLのみ。
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2/+esm";

env.allowLocalModels = false;
env.useBrowserCache = true;

const CAND_COUNT = 6;
const MODEL = "Xenova/clip-vit-base-patch32";

const app = document.getElementById("app");
let extractor = null;     // CLIP 画像エンベッダ
let gallery = [];         // [{id,title,artist,date,url,emb:Float32Array,x,y}]
let lastFile = null;      // リトライ用

// ---------- 永続化（選択の記録） ----------
const PICKS_KEY = "mitate.picks.v1";
const loadPicks = () => JSON.parse(localStorage.getItem(PICKS_KEY) || "[]");
const savePicks = (p) => localStorage.setItem(PICKS_KEY, JSON.stringify(p));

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

// ---------- ギャラリー（事前計算済みJSONを読むだけ） ----------
async function loadGallery() {
  if (gallery.length) return;
  const res = await fetch("./gallery.json", { cache: "force-cache" });
  if (!res.ok) throw new Error("作品データを読み込めませんでした");
  const data = await res.json();
  gallery = data.map((g) => ({ ...g, emb: normalize(new Float32Array(g.emb)) }));
}

async function gotoMap() {
  try { await loadGallery(); } catch { /* 地図は選択記録だけでも表示 */ }
  mount(mapScreen());
}

// ---------- エンベッダ（写真1枚だけを埋め込む） ----------
async function getExtractor(onProgress) {
  if (extractor) return extractor;
  // wasm + q8（量子化・約80MB）で固定: 全環境で安定動作。検証済み。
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

// ---------- マッチング ----------
function matchCandidates(photoEmb) {
  return gallery
    .map((g) => ({ g, score: dot(photoEmb, g.emb) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, CAND_COUNT)
    .map((x) => x.g);
}

// 写真を縮小して dataURL 化
function fileToThumb(file, size = 256) {
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => {
      const s = Math.min(img.width, img.height);
      const c = document.createElement("canvas");
      c.width = c.height = size;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, size, size);
      res(c.toDataURL("image/jpeg", 0.8));
    };
    img.onerror = () => rej(new Error("画像を読み込めませんでした"));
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

// ローディング表示（既存があれば中身だけ更新＝ちらつき防止）
function showLoading(label, ratio = null) {
  const scr = app.querySelector(".loading");
  if (!scr) { mount(loadingScreen(label, ratio)); return; }
  scr.querySelector(".ld-label").textContent = label;
  const bar = scr.querySelector(".bar > i");
  if (bar && ratio != null) bar.style.width = Math.round(ratio * 100) + "%";
}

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
  return el(`<div class="screen loading"><div class="center">
    <div class="ring"></div>
    <div class="ld-label" style="font-family:var(--serif);font-size:16px;letter-spacing:.06em">${label}</div>
    <div class="bar"><i style="width:${ratio != null ? Math.round(ratio * 100) : 0}%"></i></div>
    <div class="muted">初回はAIの読み込みで少し時間がかかります（次回からは一瞬）</div>
  </div></div>`);
}

function errorScreen(msg, canRetry = true) {
  const s = el(`<div class="screen"><div class="center">
    <div style="font-size:34px">🌫</div>
    <div style="font-family:var(--serif);font-size:16px;line-height:1.7">${msg}</div>
    <div class="footnav" style="width:100%;max-width:320px">
      ${canRetry ? `<button class="btn" id="retry" style="flex:1">もう一度ためす</button>` : ""}
      <button class="btn ghost" id="back" style="flex:1">ホームへ</button>
    </div>
  </div></div>`);
  s.querySelector("#back").onclick = () => mount(homeScreen());
  const r = s.querySelector("#retry");
  if (r) r.onclick = () => { if (lastFile) startFlow(lastFile); else mount(homeScreen()); };
  return s;
}

async function startFlow(file) {
  lastFile = file;
  try {
    showLoading("作品を読み込んでいます…", 0.05);
    await loadGallery();

    let modelReady = !!extractor;
    showLoading(modelReady ? "あなたの一枚を見つめています…" : "AIを準備しています…（初回のみ）", 0.1);
    await getExtractor((p) => {
      if (!modelReady) showLoading(`AIを準備中… ${Math.round(p.progress || 0)}%`, (p.progress || 0) / 100);
    });

    showLoading("あなたの一枚を見つめています…", 0.9);
    const [thumb, photoEmb, geo] = await Promise.all([
      fileToThumb(file),
      fileToThumb(file, 224).then((d) => embed(d)),
      tryGeo(),
    ]);
    const cands = matchCandidates(photoEmb);
    mount(candidatesScreen(thumb, cands, geo));
  } catch (e) {
    const msg = /network|fetch|Failed|load|通信|読み込め/i.test(e.message || "")
      ? "通信が不安定でAIの準備に失敗しました。<br>電波の良い場所でもう一度おためしください。"
      : (e.message || "うまくいきませんでした");
    mount(errorScreen(msg));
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

  const place = (x, y) => ({ left: (x * 0.42 + 0.5) * 100 + "%", top: (y * 0.42 + 0.5) * 100 + "%" });
  for (const g of gallery) {
    const p = place(g.x, g.y);
    const sz = 2 + ((g.id % 3));
    const star = el(`<div class="star"></div>`);
    Object.assign(star.style, { left: p.left, top: p.top, width: sz + "px", height: sz + "px" });
    canvas.appendChild(star);
  }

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
loadGallery().catch(() => {}); // 地図の背景用に先読み
