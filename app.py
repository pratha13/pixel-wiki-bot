"""
PIXEL WIKI-BOT (light version for free hosting, no PyTorch, no Docker).
Embeddings come from the Gemini API and are stored in a FAISS vector index.
Each visitor gets their own private index.
Needs the GEMINI_API_KEY environment variable.
"""

import os
import re
import time
import threading
from collections import OrderedDict
from urllib.parse import quote

import numpy as np
import faiss
import requests
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify, Response

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
GEMINI_MODEL = "gemini-3.5-flash-lite"
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40
MAX_CHUNKS = 150
TOP_K = 5
MAX_TOPICS = 3
MAX_SESSIONS = 50
UA = {"User-Agent": "pixel-wiki-bot/1.0 (educational)"}

app = Flask(__name__)
sessions = OrderedDict()  # sid -> {"index": faiss index, "docs": [...], "metas": [...]}
lock = threading.Lock()


def api_key():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("The server has no GEMINI_API_KEY set.")
    return key


def check_sid(sid):
    if len(re.sub(r"[^a-zA-Z0-9]", "", sid or "")) < 6:
        raise ValueError("Bad session. Refresh the page.")


# ---------------- STEP 1: Load document ----------------
def to_url(source):
    return "https://en.wikipedia.org/wiki/" + quote(source.replace(" ", "_"))


def resolve(source):
    if source.startswith("http"):
        return source
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "opensearch", "search": source, "limit": 1, "format": "json"},
            headers=UA, timeout=15,
        )
        data = r.json()
        if data[3]:
            return data[3][0]
    except Exception:
        pass
    return to_url(source)


def load_document(source):
    url = resolve(source)
    if "wikipedia.org" not in url:
        raise ValueError("Please use a Wikipedia page or a plain topic name.")
    resp = requests.get(url, headers=UA, timeout=30)
    if resp.status_code == 404:
        raise ValueError(f"I couldn't find a Wikipedia page for '{source}'.")
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    title = soup.find("h1").get_text(strip=True)
    content = soup.find("div", id="mw-content-text")
    paragraphs = [p.get_text(" ", strip=True) for p in content.find_all("p")]
    text = re.sub(r"\[[^\]]*\]", "", "\n".join(p for p in paragraphs if p))
    return title, url, text


def chunk_text(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)][:MAX_CHUNKS]


# ---------------- STEP 2: Generate embeddings (Gemini API) ----------------
def embed_texts(texts):
    url = f"{API_BASE}/{EMBED_MODEL}:batchEmbedContents"
    headers = {"x-goog-api-key": api_key(), "Content-Type": "application/json"}
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        body = {"requests": [
            {"model": f"models/{EMBED_MODEL}",
             "content": {"parts": [{"text": t}]},
             "outputDimensionality": EMBED_DIM}
            for t in batch
        ]}
        for attempt in range(4):
            resp = requests.post(url, headers=headers, json=body, timeout=120)
            if resp.status_code == 429 and attempt < 3:
                time.sleep(6)
                continue
            break
        if resp.status_code == 429:
            raise RuntimeError("Too many requests right now. Try again in a minute.")
        if resp.status_code != 200:
            raise RuntimeError(f"The embedding service returned an error ({resp.status_code}).")
        vectors += [e["values"] for e in resp.json()["embeddings"]]
    arr = np.array(vectors, dtype="float32")
    faiss.normalize_L2(arr)  # cosine similarity = inner product on unit vectors
    return arr


# ---------------- STEP 3: Store embeddings in a vector index ----------------
def build_index(sid, sources):
    check_sid(sid)
    docs, metas, titles, vecs = [], [], [], []
    for source in sources[:MAX_TOPICS]:
        title, url, text = load_document(source)
        chunks = chunk_text(text)
        vecs.append(embed_texts(chunks))
        docs += chunks
        metas += [{"title": title, "url": url}] * len(chunks)
        titles.append(title)

    matrix = np.vstack(vecs)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    with lock:
        sessions[sid] = {"index": index, "docs": docs, "metas": metas}
        sessions.move_to_end(sid)
        while len(sessions) > MAX_SESSIONS:  # drop the oldest visitor's data
            sessions.popitem(last=False)
    return titles, len(docs)


# ---------------- STEPS 4-7: Query, embed, search, retrieve ----------------
def retrieve(sid, query, k=TOP_K):
    s = sessions[sid]
    qv = embed_texts([query])
    _, idx = s["index"].search(qv, k)
    return [(s["docs"][i], s["metas"][i]) for i in idx[0] if i >= 0]


# ---------------- STEPS 8-10: Augment, LLM, answer ----------------
def generate_answer(query, retrieved):
    context = "\n\n---\n\n".join(f"[Source: {m['title']}]\n{doc}" for doc, m in retrieved)
    prompt = f"""You are a friendly pixel robot. Answer the question using ONLY the context below.
If the context doesn't contain the answer, say you don't know.
Reply in plain text (no markdown, no bullet symbols), in at most 3 short sentences.

<context>
{context}
</context>

Question: {query}"""

    resp = requests.post(
        f"{API_BASE}/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=120,
    )
    if resp.status_code == 429:
        raise RuntimeError("I'm getting too many questions right now. Try again in a minute.")
    if resp.status_code != 200:
        raise RuntimeError(f"The language model returned an error ({resp.status_code}).")
    try:
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError):
        raise RuntimeError("The model returned no answer for that question.")


# ---------------- Web routes ----------------
@app.post("/load")
def load_route():
    body = request.get_json(force=True)
    topics = (body.get("topics") or "").strip()
    sources = [t.strip() for t in topics.split(",") if t.strip()]
    if not sources:
        return jsonify(error="Type a person or topic first."), 400
    try:
        titles, total = build_index(body.get("sid", ""), sources)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception:
        return jsonify(error="Could not load that page. Try another name."), 500
    return jsonify(titles=titles, chunks=total)


@app.post("/ask")
def ask_route():
    body = request.get_json(force=True)
    sid = body.get("sid", "")
    q = (body.get("question") or "").strip()[:400]
    if sid not in sessions:
        return jsonify(error="Load a topic first (it may have expired)."), 400
    if not q:
        return jsonify(error="Ask me something."), 400
    try:
        retrieved = retrieve(sid, q)
        answer = generate_answer(q, retrieved)
    except Exception as e:
        return jsonify(error=str(e)), 500
    sources = sorted({m["title"] for _, m in retrieved})
    return jsonify(answer=answer, sources=sources)


@app.get("/health")
def health():
    return "ok"


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PIXEL WIKI-BOT</title>
<link href="https://fonts.googleapis.com/css2?family=Press+Start+2P&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #1a1a2e; --panel: #16213e; --ink: #f1f1f1; --accent: #ffd43b;
    --blue: #4dabf7; --pink: #ff4d6d; --line: #0b0b16;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; overflow: hidden; }
  body {
    color: var(--ink);
    font-family: 'Press Start 2P', 'Courier New', monospace; font-size: 9px; line-height: 1.7;
    background-color: var(--bg);
    background-image:
      linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
    background-size: 8px 8px;
    display: flex; justify-content: center; padding: 10px 12px; height: 100vh; height: 100dvh;
  }
  #trail { position: fixed; inset: 0; z-index: 200; pointer-events: none; }
  .wrap { width: 100%; max-width: 860px; height: 100%; min-height: 0; display: flex; flex-direction: column; gap: 12px; }
  h1 { font-size: 12px; color: var(--accent); text-align: center; margin: 2px 0 0; text-shadow: 2px 2px 0 var(--pink); }
  .px {
    background: var(--panel); padding: 10px;
    box-shadow: 0 -2px 0 0 var(--line), 0 2px 0 0 var(--line), -2px 0 0 0 var(--line), 2px 0 0 0 var(--line);
  }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  input {
    flex: 1; min-width: 120px; font: inherit; color: var(--ink); background: var(--line);
    border: 0; padding: 9px; outline: 2px solid var(--blue);
  }
  input:focus { outline-color: var(--accent); }
  button {
    font: inherit; color: var(--line); background: var(--accent); border: 0; padding: 9px 11px; cursor: pointer;
    box-shadow: inset -2px -2px 0 rgba(0,0,0,.25), inset 2px 2px 0 rgba(255,255,255,.35);
  }
  button:hover { background: #ffe066; }
  button:active { transform: translate(1px, 1px); }
  button:disabled { background: #666; cursor: not-allowed; }
  button.alt { background: var(--blue); }
  #status { margin-top: 6px; color: #9ab; font-size: 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  .main { flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; gap: 22px; }
  .botcol { flex: 0 0 auto; display: flex; flex-direction: column; align-items: center; }
  #bot { width: 176px; height: 176px; image-rendering: pixelated; cursor: crosshair; animation: bob 1.6s steps(2) infinite; }
  @keyframes bob { 50% { transform: translateY(-3px); } }
  .right { flex: 1; min-width: 0; max-height: 100%; display: flex; flex-direction: column; gap: 6px; }
  #you { color: var(--blue); font-size: 8px; min-height: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .bubble {
    position: relative; background: #fff; color: #111; padding: 12px; min-height: 90px; max-height: 300px; overflow-y: auto;
    box-shadow: 0 -2px 0 0 #111, 0 2px 0 0 #111, -2px 0 0 0 #111, 2px 0 0 0 #111;
  }
  .bubble::after {
    content: ""; position: absolute; left: -12px; top: 50%; margin-top: -8px; width: 0; height: 0;
    border-top: 8px solid transparent; border-bottom: 8px solid transparent; border-right: 10px solid #111;
  }
  #say::after { content: "_"; animation: caret 1s steps(1) infinite; }
  @keyframes caret { 50% { opacity: 0; } }
  #src { color: #8a8; font-size: 7px; min-height: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .quick { margin-top: 8px; }
  .quick button { font-size: 8px; }


  /* ---------- 2-second landing screen ---------- */
  #splash {
    position: fixed; inset: 0; z-index: 100; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 20px;
    background-color: var(--bg);
    background-image:
      linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
    background-size: 8px 8px; cursor: pointer; transition: opacity .3s steps(4);
  }
  #splash.hide { opacity: 0; pointer-events: none; }
  #splash h2 { font-size: clamp(14px, 5vw, 22px); color: var(--accent); text-shadow: 3px 3px 0 var(--pink); margin: 0; text-align: center; }
  #splashBot { width: 128px; height: 128px; image-rendering: pixelated; animation: bob 1.2s steps(2) infinite; }
  .bar { width: min(320px, 70vw); height: 18px; padding: 3px; background: var(--line); box-shadow: 0 0 0 2px var(--blue); }
  .bar i { display: block; height: 100%; width: 0; background: repeating-linear-gradient(90deg, var(--accent) 0 8px, transparent 8px 10px); animation: fillbar 1.8s steps(16) forwards; }
  @keyframes fillbar { to { width: 100%; } }
  #splash p { font-size: 8px; color: #9ab; margin: 0; }
  .spark { position: absolute; width: 6px; height: 6px; animation: twinkle 1.2s steps(2) infinite; }
  @keyframes twinkle { 50% { opacity: .15; } }

  @media (max-width: 640px) {
    body { padding: 8px; }
    .wrap { gap: 8px; }
    .main { flex-direction: column; gap: 14px; justify-content: flex-start; }
    #bot { width: 112px; height: 112px; }
    .right { width: 100%; flex: 1; }
    .bubble { flex: 1; max-height: none; padding: 10px; }
    .bubble::after {
      left: 50%; top: -10px; margin: 0 0 0 -8px; border: 0;
      border-left: 8px solid transparent; border-right: 8px solid transparent; border-bottom: 10px solid #111;
    }
  }
</style>
</head>
<body>
<canvas id="trail"></canvas>
<div id="splash">
  <canvas id="splashBot" width="32" height="32"></canvas>
  <h2>PIXEL WIKI-BOT</h2>
  <div class="bar"><i></i></div>
  <p>LOADING...</p>
</div>
<div class="wrap">
  <h1>PIXEL WIKI-BOT</h1>

  <div class="px">
    <div class="row">
      <input id="topic" value="Steve Jobs" placeholder="Person or topic (comma for more)" autocomplete="off">
      <button id="loadBtn">LOAD</button>
    </div>
    <div id="status">Pick any Wikipedia topic. Move your mouse to paint pixels!</div>
  </div>

  <div class="main">
    <div class="botcol"><canvas id="bot" width="32" height="32"></canvas></div>
    <div class="right">
      <div id="you"></div>
      <div class="bubble"><span id="say"></span></div>
      <div id="src"></div>
    </div>
  </div>

  <div class="px">
    <div class="row">
      <input id="q" placeholder="Ask the bot a question..." autocomplete="off">
      <button id="askBtn" class="alt">ASK</button>
    </div>
    <div class="quick row" id="quick">
      <button data-kind="about">ABOUT</button>
      <button data-kind="born">BORN?</button>
      <button data-kind="death">DEATH?</button>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const SID = Math.random().toString(36).slice(2, 12) + Date.now().toString(36);

/* ================= Bot sprite (32x32 pixels) ================= */
const N = 32;
const botCanvas = $('bot'), ctx = botCanvas.getContext('2d');
const PAL = { K:'#14142b', B:'#4dabf7', L:'#8fd0ff', D:'#2f80c9', S:'#16213e', E:'#7ee8fa', C:'#ff9ecb', R:'#ff4d6d', Y:'#ffd43b' };
const base = Array.from({ length: N }, () => Array(N).fill(null));
function fill(x1, y1, x2, y2, c) { for (let y = y1; y <= y2; y++) for (let x = x1; x <= x2; x++) base[y][x] = c; }
function box(x1, y1, x2, y2, c) {
  fill(x1, y1, x2, y2, 'K'); fill(x1 + 1, y1 + 1, x2 - 1, y2 - 1, c);
  base[y1][x1] = base[y1][x2] = base[y2][x1] = base[y2][x2] = null;   // rounded corners
}
fill(15, 4, 16, 8, 'K');                       // antenna stalk
box(4, 8, 27, 24, 'B');                        // head
fill(6, 10, 25, 10, 'L'); fill(5, 23, 26, 23, 'D');
box(1, 13, 3, 19, 'D'); box(28, 13, 30, 19, 'D');   // ears
fill(7, 12, 24, 21, 'K'); fill(8, 13, 23, 20, 'S'); // screen
fill(9, 18, 10, 19, 'C'); fill(21, 18, 22, 19, 'C');// cheeks
fill(12, 25, 19, 26, 'K'); fill(13, 25, 18, 26, 'D');// neck
box(8, 27, 23, 31, 'B'); fill(13, 29, 18, 30, 'D'); fill(14, 29, 17, 29, 'Y'); // torso

let blink = false, mouth = 0, lamp = false;
const tint = Array.from({ length: N }, () => Array(N).fill(null)); // {c, a}
const TINTS = ['#ff4d6d', '#ffd43b', '#69db7c', '#da77f2', '#ff922b', '#ffffff'];

function rect(x, y, w, h, c) { ctx.fillStyle = c; ctx.fillRect(x, y, w, h); }
function drawBot() {
  ctx.clearRect(0, 0, N, N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if (base[y][x]) rect(x, y, 1, 1, PAL[base[y][x]]);
  rect(14, 1, 4, 3, lamp ? PAL.Y : PAL.R);                                   // antenna lamp
  [10, 19].forEach(ex => { if (blink) rect(ex, 16, 4, 1, PAL.E); else rect(ex, 14, 4, 4, PAL.E); });
  if (mouth) rect(13, 18, 6, 3, PAL.E); else rect(13, 19, 6, 1, PAL.E);      // mouth
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {                  // mouse-painted pixels
    const t = tint[y][x];
    if (t && base[y][x]) { ctx.globalAlpha = t.a; rect(x, y, 1, 1, t.c); ctx.globalAlpha = 1; }
  }
}
function paintBot(e) {
  const r = botCanvas.getBoundingClientRect();
  const cx = Math.floor((e.clientX - r.left) / r.width * N), cy = Math.floor((e.clientY - r.top) / r.height * N);
  const c = TINTS[Math.floor(Math.random() * TINTS.length)];
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    const x = cx + dx, y = cy + dy;
    if (x >= 0 && x < N && y >= 0 && y < N) tint[y][x] = { c, a: 0.95 };
  }
}
botCanvas.addEventListener('mousemove', paintBot);
setInterval(() => { blink = true; setTimeout(() => { blink = false; }, 160); }, 3200);
setInterval(() => { lamp = !lamp; }, 600);

/* ================= Mouse pixel trail ================= */
const bg = $('trail'), bctx = bg.getContext('2d');
const CELL = 8, COLORS = ['#ff4d6d', '#ffd43b', '#4dabf7', '#69db7c', '#da77f2', '#ff922b'];
const cells = new Map();
let ci = 0, lastX = null, lastY = null;
function resize() { bg.width = innerWidth; bg.height = innerHeight; }
addEventListener('resize', resize); resize();

function addCell(x, y, c, a) {
  const k = x + ',' + y, old = cells.get(k);
  if (!old || old.a < a) cells.set(k, { x, y, c, a });
}
function trailTo(px, py) {
  const cx = Math.floor(px / CELL), cy = Math.floor(py / CELL);
  const steps = lastX === null ? 1 : Math.max(Math.abs(cx - lastX), Math.abs(cy - lastY), 1);
  const c = COLORS[Math.floor(ci / 4) % COLORS.length]; ci++;
  for (let i = 1; i <= steps; i++) {
    const x = lastX === null ? cx : Math.round(lastX + (cx - lastX) * i / steps);
    const y = lastY === null ? cy : Math.round(lastY + (cy - lastY) * i / steps);
    addCell(x, y, c, 0.85);
    addCell(x + 1, y, c, 0.4); addCell(x - 1, y, c, 0.4); addCell(x, y + 1, c, 0.4); addCell(x, y - 1, c, 0.4);
  }
  lastX = cx; lastY = cy;
}
addEventListener('mousemove', e => trailTo(e.clientX, e.clientY));
addEventListener('touchmove', e => { const t = e.touches[0]; if (t) trailTo(t.clientX, t.clientY); }, { passive: true });

/* ================= Animation loop ================= */
function frame() {
  bctx.clearRect(0, 0, bg.width, bg.height);
  for (const [k, cell] of cells) {
    bctx.globalAlpha = cell.a; bctx.fillStyle = cell.c;
    bctx.fillRect(cell.x * CELL, cell.y * CELL, CELL - 1, CELL - 1);
    cell.a -= 0.02;
    if (cell.a <= 0) cells.delete(k);
  }
  bctx.globalAlpha = 1;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const t = tint[y][x];
    if (t) { t.a -= 0.015; if (t.a <= 0) tint[y][x] = null; }
  }
  drawBot();
  requestAnimationFrame(frame);
}
frame();

/* ================= Speech ================= */
let timer = null;
function speak(text) {
  clearInterval(timer);
  const box = $('say'); box.textContent = ''; let i = 0;
  timer = setInterval(() => {
    box.textContent += text[i++];
    mouth = (i % 3 === 0) ? 1 : 0;
    box.parentElement.scrollTop = box.parentElement.scrollHeight;
    if (i >= text.length) { clearInterval(timer); mouth = 0; }
  }, 22);
}

/* ================= App logic ================= */
let busy = false;
function setBusy(b) {
  busy = b;
  ['loadBtn', 'askBtn'].forEach(id => $(id).disabled = b);
  document.querySelectorAll('#quick button').forEach(x => x.disabled = b);
}

async function post(url, body) {
  body.sid = SID;
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  return { ok: r.ok, data: await r.json() };
}

let currentTitle = null;
const QUICK = {
  about: t => `Give a short summary about ${t}.`,
  born: t => `When was ${t} born?`,
  death: t => `How did ${t} die?`
};
document.querySelectorAll('#quick button').forEach(b => {
  b.onclick = () => {
    if (!currentTitle) { speak('Load a topic first!'); return; }
    ask(QUICK[b.dataset.kind](currentTitle));
  };
});

async function loadTopic() {
  if (busy) return;
  const topics = $('topic').value.trim();
  if (!topics) { speak('Type a person or topic first!'); return; }
  setBusy(true); $('status').textContent = 'Loading...'; $('src').textContent = '';
  speak('Reading Wikipedia, one moment...');
  try {
    const { ok, data } = await post('/load', { topics });
    if (!ok) { $('status').textContent = 'Failed.'; speak(data.error); }
    else {
      const names = data.titles.join(' + ');
      $('status').textContent = `Loaded: ${names} (${data.chunks} chunks)`;
      currentTitle = data.titles[0];
      speak(`Done! I read about ${names}. Ask me anything!`);
    }
  } catch (e) { speak('I cannot reach my server right now. Try again in a moment.'); }
  setBusy(false);
}

async function ask(q) {
  q = (q || '').trim();
  if (!q || busy) return;
  setBusy(true); $('you').textContent = '> ' + q; $('src').textContent = ''; $('q').value = '';
  speak('Thinking...');
  try {
    const { ok, data } = await post('/ask', { question: q });
    if (!ok) speak('Oops: ' + data.error);
    else { speak(data.answer); $('src').textContent = 'Source: ' + data.sources.join(', '); }
  } catch (e) { speak('I cannot reach my server right now. Try again in a moment.'); }
  setBusy(false);
}

$('loadBtn').onclick = loadTopic;
$('askBtn').onclick = () => ask($('q').value);
$('q').addEventListener('keydown', e => { if (e.key === 'Enter') ask($('q').value); });
$('topic').addEventListener('keydown', e => { if (e.key === 'Enter') loadTopic(); });

/* ================= Landing screen (2 seconds) ================= */
const splash = $('splash'), sctx = $('splashBot').getContext('2d');
let sOpen = 0;
function drawSplashBot() {
  sctx.clearRect(0, 0, N, N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if (base[y][x]) { sctx.fillStyle = PAL[base[y][x]]; sctx.fillRect(x, y, 1, 1); }
  const f = (x, y, w, h, c) => { sctx.fillStyle = c; sctx.fillRect(x, y, w, h); };
  f(14, 1, 4, 3, sOpen ? PAL.Y : PAL.R);
  f(10, 14, 4, 4, PAL.E); f(19, 14, 4, 4, PAL.E);
  if (sOpen) f(13, 18, 6, 3, PAL.E); else f(13, 19, 6, 1, PAL.E);
}
drawSplashBot();
const splashAnim = setInterval(() => { sOpen = 1 - sOpen; drawSplashBot(); }, 250);
for (let i = 0; i < 28; i++) {
  const d = document.createElement('span');
  d.className = 'spark';
  d.style.left = Math.random() * 100 + '%'; d.style.top = Math.random() * 100 + '%';
  d.style.background = COLORS[i % COLORS.length];
  d.style.animationDelay = (Math.random() * 1.2) + 's';
  splash.appendChild(d);
}
function endSplash() {
  if (splash.classList.contains('hide')) return;
  splash.classList.add('hide');
  clearInterval(splashAnim);
  setTimeout(() => splash.remove(), 350);
  speak('Hi! I am Wiki-Bot. Loading my first topic...');
  setTimeout(loadTopic, 1500);
}
setTimeout(endSplash, 2000);
splash.addEventListener('click', endSplash);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False)
