"""Serve the local Web Studio and speech synthesis API.

The Studio provides a tap-to-speak board, guided microphone recording,
and audiobook narration. It binds to localhost by default and embeds
all of its JavaScript and CSS. The /v1/audio/speech endpoint accepts
plain text and SSML.
"""

from __future__ import annotations

import base64
import io
import json
import pathlib
import re
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from . import AS_IS_NOTICE, __version__
from .audio_dsp import SAMPLE_RATE_HZ
from .audiobook import render_audiobook_chapter
from .interop import parse_ssml

DEFAULT_TILES: List[Dict[str, str]] = [
    {
        "id": "t_hi",
        "category": "Greetings",
        "color": "#1f6feb",
        "text": "Hello! Good to see you today.",
        "emotion": "happy",
    },
    {
        "id": "t_yes",
        "category": "Quick",
        "color": "#238636",
        "text": "Yes, that sounds great, thank you.",
        "emotion": "warm",
    },
    {
        "id": "t_no",
        "category": "Quick",
        "color": "#da3633",
        "text": "No thank you, not right now.",
        "emotion": "neutral",
    },
    {
        "id": "t_wait",
        "category": "Quick",
        "color": "#9e6a03",
        "text": "Hold on one second, let me explain what I mean clearly.",
        "emotion": "clear",
    },
    {
        "id": "t_coffee",
        "category": "Everyday",
        "color": "#8957e5",
        "text": "Could I please have a warm drink when you get a chance?",
        "emotion": "warm",
    },
    {
        "id": "t_laugh",
        "category": "Social",
        "color": "#db61a2",
        "text": "Haha, that actually made my whole day, tell me that again!",
        "emotion": "laughing",
    },
    {
        "id": "t_thanks",
        "category": "Social",
        "color": "#1f6feb",
        "text": (
            "Thank you so much for being patient "
            "with me, I really appreciate it."
        ),
        "emotion": "warm",
    },
    {
        "id": "t_tired",
        "category": "Comfort",
        "color": "#6e7681",
        "text": (
            "I am feeling a little tired right "
            "now, could we take a short break?"
        ),
        "emotion": "sad",
    },
    {
        "id": "t_lights",
        "category": "Comfort",
        "color": "#388bfd",
        "text": (
            "Hey, could we turn the lights down a "
            "little bit? It is bright in here."
        ),
        "emotion": "whisper",
    },
    {
        "id": "t_help",
        "category": "Urgent",
        "color": "#f85149",
        "text": "Excuse me, I need a quick hand with this right now, please.",
        "emotion": "clear",
    },
]

GUIDED_SENTENCES: List[str] = [
    (
        "When the sunlight strikes raindrops in the air, "
        "they act as a prism and form a rainbow."
    ),
    (
        "The rainbow is a division of white light into "
        "many beautiful colors across the sky."
    ),
    (
        "Good morning, I am glad we have time to "
        "sit down and talk together today."
    ),
    (
        "Could you please pass me a glass of cold "
        "water whenever you get a moment?"
    ),
    (
        "Throughout the centuries, people have shared "
        "stories in every corner of the world."
    ),
]

STUDIO_HTML = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Open Voice Bank Studio (v{__version__})</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --fg:#f0f6fc; --muted:#9da7b3; \
--accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --red:#f85149; \
--border:#30363d; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe \
UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); \
line-height:1.45; }}
  .wrap {{ max-width:1040px; margin:0 auto; padding:18px 16px 56px; }}
  .top {{ display:flex; flex-wrap:wrap; align-items:center; \
justify-content:space-between; gap:10px; margin-bottom:10px; }}
  h1 {{ margin:0; font-size:1.45rem; }}
  .pill {{ display:inline-block; background:#173222; color:#56d364; \
padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700; }}
  .notice {{ background:#211d13; border-left:4px solid var(--warn); \
padding:10px 14px; border-radius:6px; font-size:0.86rem; color:#f0d890; \
margin-bottom:14px; }}
  .tabs {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; \
border-bottom:1px solid var(--border); padding-bottom:10px; }}
  .tab {{ background:#21262d; color:var(--fg); border:1px solid \
var(--border); border-radius:8px; padding:11px 18px; font-size:1rem; \
font-weight:700; cursor:pointer; }}
  .tab.active {{ background:var(--accent); color:#07111e; \
border-color:var(--accent); }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  .card {{ background:var(--card); border:1px solid var(--border); \
border-radius:12px; padding:16px; margin-bottom:16px; }}
  h2 {{ margin:0 0 10px; font-size:1.12rem; color:var(--accent); }}
  textarea, input, select {{ width:100%; background:#0b0f14; color:var(--fg); \
border:1px solid var(--border); border-radius:8px; padding:11px; \
font:inherit; }}
  .moods {{ display:flex; flex-wrap:wrap; gap:8px; margin:10px 0 14px; }}
  .mood {{ background:#21262d; color:var(--fg); border:2px solid \
var(--border); border-radius:999px; padding:8px 14px; font-weight:700; \
cursor:pointer; font-size:0.92rem; }}
  .mood.active {{ border-color:var(--accent); background:#132b47; color:#fff; \
}}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, \
minmax(195px, 1fr)); gap:12px; }}
  .tile {{ border:0; border-radius:12px; padding:16px 14px; min-height:106px; \
color:#fff; text-align:left; cursor:pointer; display:flex; \
flex-direction:column; justify-content:space-between; font-size:1.02rem; \
font-weight:700; box-shadow:0 3px 10px rgba(0,0,0,0.35); transition:transform \
0.08s; }}
  .tile:active {{ transform:scale(0.97); }}
  .tile small {{ font-size:0.74rem; opacity:0.86; font-weight:600; \
text-transform:uppercase; letter-spacing:0.04em; }}
  .btn {{ background:var(--accent); color:#07111e; border:0; \
border-radius:8px; padding:11px 18px; font-weight:800; font-size:0.98rem; \
cursor:pointer; }}
  .btn.sec {{ background:#21262d; color:var(--fg); border:1px solid \
var(--border); }}
  .btn.rec {{ background:var(--red); color:#fff; }}
  .btn.ok {{ background:var(--ok); color:#061a0c; }}
  .row {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; \
margin-top:10px; }}
  .row2 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, \
1fr)); gap:12px; }}
  audio {{ width:100%; margin-top:10px; }}
  pre {{ background:#0b0f14; border:1px solid var(--border); \
border-radius:8px; padding:10px; overflow:auto; font-size:0.82rem; \
color:var(--muted); margin:10px 0 0; max-height:180px; }}
  .promptbox {{ background:#0b1320; border:1px solid #264873; \
border-radius:10px; padding:14px; font-size:1.12rem; margin:10px 0; }}
  .status {{ font-size:0.9rem; color:#7ee787; margin-top:8px; \
font-weight:600; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <h1>Open Voice Bank Studio</h1>
    <span class="pill">100% Free &amp; Offline (Apache-2.0)</span>
  </div>
  <div class="notice"><strong>Notice:</strong> {AS_IS_NOTICE}</div>

  <div class="tabs" role="tablist">
    <button class="tab active" onclick="showTab('board', this)">1. \
Tap-to-Speak Board</button>
    <button class="tab" onclick="showTab('record', this)">2. Save My \
Voice</button>
    <button class="tab" onclick="showTab('book', this)">3. Audiobook &amp; \
Narration</button>
  </div>

  <!-- TAB 1: TAP-TO-SPEAK COMMUNICATION BOARD -->
  <div id="tab-board" class="panel active">
    <div class="card">
      <h2>Type Anything or Tap a Tile Below</h2>
      <textarea id="quickText" rows="2" placeholder="Type a sentence to speak \
without clipping...">Good morning! Could I please have a warm cup of coffee \
when you get a chance?</textarea>
      <div class="moods" id="moodBar">
        <button class="mood active" data-emo="warm" \
onclick="pickMood(this)">Warm</button>
        <button class="mood" data-emo="neutral" \
onclick="pickMood(this)">Neutral</button>
        <button class="mood" data-emo="happy" \
onclick="pickMood(this)">Happy</button>
        <button class="mood" data-emo="laughing" \
onclick="pickMood(this)">Laughing</button>
        <button class="mood" data-emo="sad" onclick="pickMood(this)">Soft / \
Sad</button>
        <button class="mood" data-emo="whisper" \
onclick="pickMood(this)">Whisper</button>
        <button class="mood" data-emo="clear" onclick="pickMood(this)">Slow \
&amp; Clear</button>
      </div>
      <div class="row">
        <button class="btn" \
onclick="speakText(document.getElementById('quickText').value)">Speak \
Now</button>
        <button class="btn sec" onclick="pinQuickTile()">+ Pin as Tile</button>
        <a id="dlLast" class="btn sec" \
style="text-decoration:none;display:none;" \
download="open_voice_bank.wav">Download WAV</a>
      </div>
      <audio id="player" controls></audio>
      <div id="boardStatus" class="status">Ready. Tap any tile to speak \
immediately.</div>
    </div>

    <div class="card">
      <h2>Tap-to-Speak Tiles</h2>
      <div class="grid" id="tileGrid"></div>
    </div>

    <div class="card">
      <h2>Fix a Word's Pronunciation (No Retraining Needed)</h2>
      <div class="row2">
        <input id="wordSrc" placeholder="Written word (e.g. Nguyen or AAC)">
        <input id="wordDst" placeholder="Sounds like (e.g. Win or A. A. C.)">
      </div>
      <div class="row">
        <button class="btn sec" onclick="addWordRule()">Save Word Fix</button>
        <span id="ruleSummary" \
style="color:var(--muted);font-size:0.88rem;"></span>
      </div>
    </div>
  </div>

  <!-- TAB 2: SAVE MY VOICE (MIC OR FILE DROP) -->
  <div id="tab-record" class="panel">
    <div class="card">
      <h2>Option A: Record 5 Short Sentences With Your Microphone</h2>
      <p style="color:var(--muted);margin:0 0 8px;">Audio stays 100% on this \
computer. Read the line below, tap Stop, then Next Sentence.</p>
      <div class="promptbox" id="guidedPrompt"></div>
      <div class="row">
        <button id="recBtn" class="btn rec" onclick="toggleRecord()">Start \
Recording</button>
        <button class="btn sec" onclick="nextPrompt()">Next Sentence \
&rarr;</button>
        <span id="recCount" style="color:#7ee787;font-weight:700;">0 clips \
saved locally</span>
      </div>
    </div>

    <div class="card">
      <h2>Option B: Upload Existing Recordings (.wav, .mp3, .m4a, .mp4)</h2>
      <p style="color:var(--muted);margin:0 0 8px;">Works with short voice \
memos or longer family videos (automatically split into clean sentences \
locally).</p>
      <input type="file" id="fileUpload" multiple accept="audio/*,video/*">
      <div class="row">
        <button class="btn sec" onclick="uploadFiles()">Add Selected \
Files</button>
      </div>
    </div>

    <div class="card">
      <h2>Create My Portable Offline Voice Bank (~2.6 MB File)</h2>
      <div class="row2">
        <div>
          <label style="font-size:0.86rem;color:var(--muted);">Voice \
Name</label>
          <input id="voiceName" value="my_voice">
        </div>
        <div>
          <label style="font-size:0.86rem;color:var(--muted);">Training \
Mode</label>
          <select id="trainMode">
            <option value="full_voice_bank">Standard Voice Bank (best for \
clear or archival clips)</option>
            <option value="timbre_lock_clean_speech">Voice Sound Only + \
Smooth Fluency (freezes fluent speech timing)</option>
          </select>
        </div>
      </div>
      <div class="row">
        <button class="btn ok" onclick="startTrain()">Save My Voice \
Locally</button>
      </div>
      <pre id="trainLog">Waiting for recordings or uploaded audio files.</pre>
    </div>
  </div>

  <!-- TAB 3: AUDIOBOOK & NARRATION STUDIO -->
  <div id="tab-book" class="panel">
    <div class="card">
      <h2>Audiobook &amp; Long-Form Narration Studio</h2>
      <p style="color:var(--muted);margin:0 0 8px;">Paste a full chapter or \
script. Optional delivery cue tags at the start of any line: \
<code>[warm]</code> <code>[neutral]</code> <code>[happy]</code> \
<code>[laughing]</code> <code>[sad]</code> <code>[whisper]</code> \
<code>[clear]</code>. Use <code>---</code> for a longer scene pause.</p>
      <textarea id="bookScript" rows="9">[warm] Chapter One. Morning light \
crept slowly across the harbor, turning the mist to silver.

[whisper] "Did you hear that?" she asked softly, leaning toward the rail.

[laughing] "Relax, it is only the wind in the rigging!"

---

[sad] By dusk, the last ship had vanished beyond the fog, leaving only the \
steady sound of the tide.</textarea>
      <div class="row">
        <button class="btn" onclick="renderBook()">Render Unclipped Chapter \
WAV</button>
        <a id="dlBook" class="btn ok" \
style="text-decoration:none;display:none;" \
download="chapter_mastered.wav">Download Chapter WAV</a>
      </div>
      <audio id="bookPlayer" controls></audio>
      <pre id="bookMeta">Ready to render.</pre>
    </div>
  </div>
</div>

<script>
let currentMood = 'warm';
let tiles = [];
let wordRules = {{ word_overrides: {{}}, pause_style: 'natural', \
enforce_terminal_punctuation: true }};
const guided = {json.dumps(GUIDED_SENTENCES)};
let promptIdx = 0;
let mediaRec = null, audioCtx = null, recChunks = [], recStream = null, isRec \
= false, savedClips = 0;

function showTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => \
p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}}

function pickMood(btn) {{
  document.querySelectorAll('.mood').forEach(m => \
m.classList.remove('active'));
  btn.classList.add('active');
  currentMood = btn.dataset.emo;
}}

async function loadState() {{
  document.getElementById('guidedPrompt').textContent = guided[0];
  try {{
    const r = await fetch('/api/tiles');
    tiles = await r.json();
    renderTiles();
  }} catch (e) {{}}
}}

function renderTiles() {{
  const grid = document.getElementById('tileGrid');
  grid.innerHTML = '';
  tiles.forEach(t => {{
    const b = document.createElement('button');
    b.className = 'tile';
    b.style.background = t.color || '#1f6feb';
    b.innerHTML = '<small>' + (t.category || 'Board') + ' (' + (t.emotion || \
currentMood) + ')</small><span>' + t.text + '</span>';
    b.onclick = () => speakText(t.text, currentMood || t.emotion);
    grid.appendChild(b);
  }});
}}

async function speakText(text, emoOverride) {{
  const st = document.getElementById('boardStatus');
  const emo = emoOverride || currentMood;
  const cad = (emo === 'clear') ? 'slow_clear' : 'natural';
  st.textContent = 'Generating unclipped audio (' + emo + ')...';
  const res = await fetch('/api/speak', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{ text, emotion: emo, emotion_strength: emo === \
'neutral' ? 0.0 : 0.65, cadence: cad, rules: wordRules }})
  }});
  const data = await res.json();
  if (!res.ok) {{ st.textContent = 'Error: ' + JSON.stringify(data); return; }}
  const url = 'data:audio/wav;base64,' + data.wav_b64;
  const pl = document.getElementById('player');
  pl.src = url;
  pl.play().catch(() => {{}});
  const dl = document.getElementById('dlLast');
  dl.href = url;
  dl.style.display = 'inline-block';
  const qa = (data.meta && data.meta.audio_qa) || {{}};
  st.textContent = 'Played cleanly: ' + (qa.duration_s || '?') + 's, peak ' + \
(qa.peak_dbfs || '?') + ' dBFS, clipped samples: ' + (qa.clipped_samples ?? 0);
}}

async function pinQuickTile() {{
  const text = document.getElementById('quickText').value.trim();
  if (!text) return;
  tiles.unshift({{ id: 't_' + Date.now(), category: 'Custom', color: \
'#2ea043', text, emotion: currentMood }});
  renderTiles();
  await fetch('/api/tiles', {{ method: 'POST', headers: {{'Content-Type': \
'application/json'}}, body: JSON.stringify(tiles) }});
}}

async function addWordRule() {{
  const s = document.getElementById('wordSrc').value.trim();
  const d = document.getElementById('wordDst').value.trim();
  if (!s || !d) return;
  wordRules.word_overrides[s] = d;
  document.getElementById('wordSrc').value = '';
  document.getElementById('wordDst').value = '';
  document.getElementById('ruleSummary').textContent = \
Object.entries(wordRules.word_overrides).map(([k,v]) => k + ' -> ' + \
v).join(' | ');
  await fetch('/api/rules', {{ method: 'POST', headers: {{'Content-Type': \
'application/json'}}, body: JSON.stringify(wordRules) }});
}}

function nextPrompt() {{
  promptIdx = (promptIdx + 1) % guided.length;
  document.getElementById('guidedPrompt').textContent = guided[promptIdx];
}}

function encodeWavPCM16(samples, sr) {{
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const wStr = (o, s) => {{ for (let i = 0; i < s.length; i++) \
view.setUint8(o + i, s.charCodeAt(i)); }};
  wStr(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true); wStr(8, \
'WAVE');
  wStr(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, \
true); view.setUint16(22, 1, true);
  view.setUint32(24, sr, true); view.setUint32(28, sr * 2, true); \
view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  wStr(36, 'data'); view.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 2) {{
    let s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }}
  return new Uint8Array(buf);
}}

async function toggleRecord() {{
  const btn = document.getElementById('recBtn');
  if (!isRec) {{
    recStream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(recStream);
    const proc = audioCtx.createScriptProcessor(4096, 1, 1);
    recChunks = [];
    proc.onaudioprocess = e => recChunks.push(new \
Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(proc); proc.connect(audioCtx.destination);
    mediaRec = {{ src, proc }};
    isRec = true; btn.textContent = 'Stop & Save Clip';
  }} else {{
    isRec = false; btn.textContent = 'Start Recording';
    mediaRec.proc.disconnect(); mediaRec.src.disconnect();
    recStream.getTracks().forEach(t => t.stop());
    const total = recChunks.reduce((a, b) => a + b.length, 0);
    const merged = new Float32Array(total);
    let p = 0; recChunks.forEach(c => {{ merged.set(c, p); p += c.length; }});
    const wavBytes = encodeWavPCM16(merged, audioCtx.sampleRate);
    let bin = ''; for (let i = 0; i < wavBytes.length; i++) bin += \
String.fromCharCode(wavBytes[i]);
    const res = await fetch('/api/upload_clip', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{ filename: 'mic_' + Date.now() + '.wav', \
data_b64: btoa(bin), text: guided[promptIdx] }})
    }});
    if (res.ok) {{
      savedClips++;
      document.getElementById('recCount').textContent = savedClips + ' \
clip(s) saved locally';
      nextPrompt();
    }}
  }}
}}

async function uploadFiles() {{
  const inp = document.getElementById('fileUpload');
  for (const f of inp.files) {{
    const ab = await f.arrayBuffer();
    const u8 = new Uint8Array(ab);
    let bin = ''; for (let i = 0; i < u8.length; i++) bin += \
String.fromCharCode(u8[i]);
    const res = await fetch('/api/upload_clip', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{ filename: f.name, data_b64: btoa(bin), text: '' \
}})
    }});
    if (res.ok) savedClips++;
  }}
  document.getElementById('recCount').textContent = savedClips + ' clip(s) \
saved locally';
}}

async function startTrain() {{
  const log = document.getElementById('trainLog');
  log.textContent = 'Starting local training...';
  const res = await fetch('/api/train', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{ voice_name: \
document.getElementById('voiceName').value, mode: \
document.getElementById('trainMode').value }})
  }});
  const data = await res.json();
  log.textContent = JSON.stringify(data, null, 2);
}}

async function renderBook() {{
  const meta = document.getElementById('bookMeta');
  meta.textContent = 'Rendering chapter locally (unclipped -3.5 dBTP \
mastering)...';
  const res = await fetch('/api/audiobook', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{ script: \
document.getElementById('bookScript').value }})
  }});
  const data = await res.json();
  if (!res.ok) {{ meta.textContent = 'Error: ' + JSON.stringify(data); \
return; }}
  const url = 'data:audio/wav;base64,' + data.wav_b64;
  document.getElementById('bookPlayer').src = url;
  const dl = document.getElementById('dlBook');
  dl.href = url;
  dl.style.display = 'inline-block';
  meta.textContent = JSON.stringify(data.chapter_meta, null, 2);
}}

loadState();
</script>
</body>
</html>
"""


def wav_array_to_bytes(wav: np.ndarray, sr: int = SAMPLE_RATE_HZ) -> bytes:
    """Encode a mono waveform as a 16-bit PCM WAV in memory."""
    x = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = np.round(x * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def create_server(
    synth_fn: Callable[
        [str, str, float, str, Optional[Dict[str, Any]]],
        Tuple[np.ndarray, Dict[str, Any]],
    ],
    host: str = "127.0.0.1",
    port: int = 8788,
    rules_path: Optional[pathlib.Path] = None,
    workspace_dir: Optional[pathlib.Path] = None,
    train_fn: Optional[
        Callable[[pathlib.Path, str, str], Dict[str, Any]]
    ] = None,
) -> ThreadingHTTPServer:
    """Create a threaded HTTP server for the Studio and speech API.

    Store uploads and board tiles in workspace_dir (default .ovb_studio).
    The caller supplies the synthesis function and may attach a training
    callback. Call serve_forever on the returned server to start serving.
    """
    ws = (
        pathlib.Path(workspace_dir)
        if workspace_dir is not None
        else pathlib.Path.cwd() / ".ovb_studio"
    )
    ws.mkdir(parents=True, exist_ok=True)
    uploads_dir = ws / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    tiles_path = ws / "board_tiles.json"

    init_tiles = (
        json.loads(tiles_path.read_text(encoding="utf-8"))
        if tiles_path.is_file()
        else list(DEFAULT_TILES)
    )
    state: Dict[str, Any] = {"rules": None, "tiles": init_tiles}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        """Handle Studio and speech requests using shared server state."""

        def log_message(self, fmt: str, *args: Any) -> None:
            """Suppress the default HTTP request log."""
            return

        def _send_json(self, code: int, obj: Any) -> None:
            """Send a UTF-8 JSON response with the given HTTP status."""
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            """Serve the Studio page, health information, or board tiles."""
            if self.path in ("/", "/index.html"):
                body = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": __version__,
                        "notice": AS_IS_NOTICE,
                    },
                )
                return
            if self.path == "/api/tiles":
                with lock:
                    self._send_json(200, state["tiles"])
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            """Process board edits, uploads, training, or speech requests."""
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(max(0, length))
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception as e:
                self._send_json(400, {"error": f"invalid_json: {e}"})
                return

            if self.path == "/api/tiles":
                if not isinstance(payload, list):
                    self._send_json(400, {"error": "tiles_must_be_list"})
                    return
                with lock:
                    state["tiles"] = payload
                    tiles_path.write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False)
                        + "\n",
                        encoding="utf-8",
                    )
                self._send_json(200, {"saved": True, "n_tiles": len(payload)})
                return

            if self.path == "/api/rules":
                with lock:
                    state["rules"] = payload
                    if rules_path is not None:
                        rules_path.parent.mkdir(parents=True, exist_ok=True)
                        rules_path.write_text(
                            json.dumps(payload, indent=2) + "\n",
                            encoding="utf-8",
                        )
                self._send_json(
                    200,
                    {
                        "saved": True,
                        "n_overrides": len(
                            payload.get("word_overrides") or {}
                        ),
                    },
                )
                return

            if self.path == "/api/upload_clip":
                fn = (
                    re.sub(
                        r"[^a-zA-Z0-9._-]+",
                        "_",
                        str(payload.get("filename") or "clip.wav"),
                    ).strip("._")
                    or "clip.wav"
                )
                b64 = str(payload.get("data_b64") or "")
                txt = str(payload.get("text") or "").strip()
                if not b64:
                    self._send_json(400, {"error": "missing_data_b64"})
                    return
                dst = uploads_dir / fn
                dst.write_bytes(base64.b64decode(b64))
                if txt:
                    dst.with_suffix(".txt").write_text(
                        txt + "\n", encoding="utf-8"
                    )
                self._send_json(
                    200,
                    {
                        "saved": dst.name,
                        "bytes": dst.stat().st_size,
                        "has_transcript": bool(txt),
                    },
                )
                return

            if self.path == "/api/train":
                if train_fn is None:
                    self._send_json(
                        501,
                        {
                            "error": "training_handler_not_attached",
                            "uploads_dir": str(uploads_dir),
                        },
                    )
                    return
                vname = (
                    re.sub(
                        r"[^a-zA-Z0-9_-]+",
                        "_",
                        str(payload.get("voice_name") or "my_voice"),
                    ).strip("_")
                    or "my_voice"
                )
                mode = str(payload.get("mode") or "full_voice_bank")
                with lock:
                    result = train_fn(uploads_dir, vname, mode)
                self._send_json(200, result)
                return

            if self.path == "/api/audiobook":
                script = str(payload.get("script") or "").strip()
                if not script:
                    self._send_json(400, {"error": "empty_script"})
                    return
                with lock:
                    wav, meta = render_audiobook_chapter(
                        script_text=script,
                        synth_fn=lambda t, e, s, c, _seed: synth_fn(
                            t, e, s, c, state["rules"]
                        ),
                    )
                wav_bytes = wav_array_to_bytes(wav, SAMPLE_RATE_HZ)
                self._send_json(
                    200,
                    {
                        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        "chapter_meta": meta,
                    },
                )
                return

            if self.path == "/api/speak":
                text = str(payload.get("text") or "").strip()
                if not text:
                    self._send_json(400, {"error": "empty_text"})
                    return
                emo = str(payload.get("emotion") or "neutral")
                emo_str = float(payload.get("emotion_strength", 0.65))
                cad = str(payload.get("cadence") or "natural")
                rules = (
                    payload.get("rules")
                    if isinstance(payload.get("rules"), dict)
                    else state["rules"]
                )
                with lock:
                    wav, meta = synth_fn(text, emo, emo_str, cad, rules)
                wav_bytes = wav_array_to_bytes(
                    wav, int(meta.get("sample_rate_hz", SAMPLE_RATE_HZ))
                )
                self._send_json(
                    200,
                    {
                        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        "meta": meta,
                    },
                )
                return

            if self.path == "/v1/audio/speech":
                raw_input = str(
                    payload.get("input") or payload.get("text") or ""
                ).strip()
                if not raw_input:
                    self._send_json(400, {"error": "empty_input"})
                    return
                parsed = (
                    parse_ssml(raw_input)
                    if (
                        payload.get("ssml")
                        or ("<" in raw_input and ">" in raw_input)
                    )
                    else {
                        "text": raw_input,
                        "cadence": "natural",
                        "emotion": "neutral",
                    }
                )
                text = parsed["text"]
                if not text:
                    self._send_json(400, {"error": "empty_input"})
                    return
                emo = str(
                    payload.get("emotion")
                    or parsed.get("emotion")
                    or "neutral"
                )
                emo_str = float(payload.get("emotion_strength", 0.65))
                cad = str(
                    payload.get("cadence")
                    or parsed.get("cadence")
                    or "natural"
                )
                with lock:
                    wav, meta = synth_fn(
                        text, emo, emo_str, cad, state["rules"]
                    )
                wav_bytes = wav_array_to_bytes(
                    wav, int(meta.get("sample_rate_hz", SAMPLE_RATE_HZ))
                )
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)
                return

            self._send_json(404, {"error": "not_found"})

    return ThreadingHTTPServer((host, int(port)), Handler)
