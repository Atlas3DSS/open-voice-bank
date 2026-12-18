"""Offline-first, zero-CDN local Web Studio and OpenAI-compatible TTS HTTP server.

Runs strictly on localhost (127.0.0.1) by default with zero telemetry, zero
accounts, and zero external CDN requests. Provides:
  - Browser voice recording studio (in-browser WebAudio WAV capture)
  - Unclipped sentence speech generator with emotion/cadence sliders
  - In-code pronunciation override editor (JSON persisted locally)
  - OpenAI-compatible POST /v1/audio/speech endpoint for open AAC apps/tools
"""
from __future__ import annotations

import base64
import io
import json
import pathlib
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional

import numpy as np

from . import AS_IS_NOTICE, __version__
from .audio_dsp import SAMPLE_RATE_HZ, analyze_audio_quality, unclipped_master
from .pronunciation import apply_pronunciation_rules

STUDIO_HTML = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Open Voice Bank Local Studio (v{__version__})</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --fg:#e6edf3; --muted:#9da7b3; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; --border:#30363d; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }}
  .wrap {{ max-width:920px; margin:0 auto; padding:24px 18px 48px; }}
  .notice {{ background:#1f242c; border-left:4px solid var(--warn); padding:12px 16px; border-radius:6px; font-size:0.92rem; color:#f0d890; margin-bottom:20px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px; margin-bottom:18px; }}
  h1 {{ margin:0 0 6px; font-size:1.55rem; }}
  h2 {{ margin:0 0 12px; font-size:1.1rem; color:var(--accent); }}
  label {{ display:block; font-size:0.88rem; color:var(--muted); margin:10px 0 4px; }}
  textarea, input, select {{ width:100%; background:#0b0f14; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:10px; font:inherit; }}
  .row {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:12px; }}
  button {{ background:var(--accent); color:#07111e; font-weight:700; border:0; border-radius:6px; padding:10px 16px; cursor:pointer; margin-top:12px; }}
  button.sec {{ background:#21262d; color:var(--fg); border:1px solid var(--border); }}
  audio {{ width:100%; margin-top:12px; }}
  pre {{ background:#0b0f14; border:1px solid var(--border); border-radius:6px; padding:10px; overflow:auto; font-size:0.82rem; color:var(--muted); }}
  .pill {{ display:inline-block; background:#1b3222; color:var(--ok); padding:2px 8px; border-radius:999px; font-size:0.78rem; margin-left:6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Open Voice Bank <span class="pill">100% Local &amp; Free (Apache-2.0)</span></h1>
  <div class="notice"><strong>Notice:</strong> {AS_IS_NOTICE}</div>

  <div class="card">
    <h2>1. Speak Without Clipping</h2>
    <label for="txt">Phrase or full sentence (whole sentence is planned before speaking the first syllable)</label>
    <textarea id="txt" rows="3">Good morning! Could I have a warm cup of coffee when you get a chance, please?</textarea>
    <div class="row">
      <div>
        <label for="emo">Emotion / Delivery</label>
        <select id="emo">
          <option value="neutral">Neutral</option>
          <option value="warm">Warm</option>
          <option value="happy">Happy</option>
          <option value="laughing">Laughing</option>
          <option value="sad">Sad</option>
          <option value="whisper">Whisper</option>
          <option value="clear">Clear / Enunciated</option>
        </select>
      </div>
      <div>
        <label for="emoStr">Delivery Strength (<span id="emoVal">0.65</span>)</label>
        <input id="emoStr" type="range" min="0" max="1" step="0.05" value="0.65" oninput="document.getElementById('emoVal').textContent=this.value">
      </div>
      <div>
        <label for="cad">Cadence</label>
        <select id="cad">
          <option value="natural">Natural Flow</option>
          <option value="slow_clear">Slow &amp; Clear Pauses</option>
        </select>
      </div>
    </div>
    <button onclick="speak()">Generate Unclipped Audio</button>
    <audio id="player" controls></audio>
    <pre id="meta">Ready.</pre>
  </div>

  <div class="card">
    <h2>2. Pronunciation Overrides (Fix Words in Code Without Retraining)</h2>
    <label for="rules">Plain JSON word overrides (example: {{"Dr. Nguyen": "Doctor Win"}})</label>
    <textarea id="rules" rows="4">{{"word_overrides": {{}}, "pause_style": "natural", "enforce_terminal_punctuation": true}}</textarea>
    <button class="sec" onclick="saveRules()">Save Rules Locally</button>
  </div>

  <div class="card">
    <h2>3. Local OpenAI-Compatible API for Any AAC App</h2>
    <pre>POST http://127.0.0.1:8788/v1/audio/speech
{{"input": "Hello everyone!", "voice": "bank", "emotion": "happy", "response_format": "wav"}}</pre>
  </div>
</div>
<script>
async function speak() {{
  const meta = document.getElementById('meta');
  meta.textContent = 'Synthesizing locally...';
  let rules = null;
  try {{ rules = JSON.parse(document.getElementById('rules').value); }} catch (e) {{}}
  const res = await fetch('/api/speak', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{
      text: document.getElementById('txt').value,
      emotion: document.getElementById('emo').value,
      emotion_strength: parseFloat(document.getElementById('emoStr').value),
      cadence: document.getElementById('cad').value,
      rules: rules
    }})
  }});
  const data = await res.json();
  if (!res.ok) {{ meta.textContent = 'Error: ' + JSON.stringify(data); return; }}
  document.getElementById('player').src = 'data:audio/wav;base64,' + data.wav_b64;
  document.getElementById('player').play().catch(() => {{}});
  meta.textContent = JSON.stringify(data.meta, null, 2);
}}
async function saveRules() {{
  const res = await fetch('/api/rules', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: document.getElementById('rules').value
  }});
  document.getElementById('meta').textContent = await res.text();
}}
</script>
</body>
</html>
"""


def wav_array_to_bytes(wav: np.ndarray, sr: int = SAMPLE_RATE_HZ) -> bytes:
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
    synth_fn: Callable[[str, str, float, str, Optional[Dict[str, Any]]], tuple[np.ndarray, Dict[str, Any]]],
    host: str = "127.0.0.1",
    port: int = 8788,
    rules_path: Optional[pathlib.Path] = None,
) -> ThreadingHTTPServer:
    """Create a local-only HTTP server exposing Web Studio + /v1/audio/speech."""
    state: Dict[str, Any] = {"rules": None}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "version": __version__, "notice": AS_IS_NOTICE})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(max(0, length))
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception as e:
                self._send_json(400, {"error": f"invalid_json: {e}"})
                return

            if self.path == "/api/rules":
                with lock:
                    state["rules"] = payload
                    if rules_path is not None:
                        rules_path.parent.mkdir(parents=True, exist_ok=True)
                        rules_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                self._send_json(200, {"saved": True, "n_overrides": len(payload.get("word_overrides") or {})})
                return

            if self.path == "/api/speak":
                text = str(payload.get("text") or "").strip()
                if not text:
                    self._send_json(400, {"error": "empty_text"})
                    return
                emo = str(payload.get("emotion") or "neutral")
                emo_str = float(payload.get("emotion_strength", 0.65))
                cad = str(payload.get("cadence") or "natural")
                rules = payload.get("rules") if isinstance(payload.get("rules"), dict) else state["rules"]
                with lock:
                    wav, meta = synth_fn(text, emo, emo_str, cad, rules)
                wav_bytes = wav_array_to_bytes(wav, int(meta.get("sample_rate_hz", SAMPLE_RATE_HZ)))
                self._send_json(200, {"wav_b64": base64.b64encode(wav_bytes).decode("ascii"), "meta": meta})
                return

            if self.path == "/v1/audio/speech":
                text = str(payload.get("input") or payload.get("text") or "").strip()
                if not text:
                    self._send_json(400, {"error": "empty_input"})
                    return
                emo = str(payload.get("emotion") or "neutral")
                emo_str = float(payload.get("emotion_strength", 0.65))
                cad = str(payload.get("cadence") or "natural")
                with lock:
                    wav, meta = synth_fn(text, emo, emo_str, cad, state["rules"])
                wav_bytes = wav_array_to_bytes(wav, int(meta.get("sample_rate_hz", SAMPLE_RATE_HZ)))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)
                return

            self._send_json(404, {"error": "not_found"})

    return ThreadingHTTPServer((host, int(port)), Handler)
