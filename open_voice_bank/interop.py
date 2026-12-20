"""Open AAC interoperability helpers: Open Board Format (.obz) and SSML.

Zero-compromise Apache-2.0 interoperability:
  1. Open Board Format (.obz / .obf): standard JSON+ZIP AAC board interchange
     supported by Cboard, CoughDrop, AsTeRICS Grid, and OBF-compatible AAC
     software. Embeds unclipped WAV/MP3 phrases for offline playback.
  2. SSML parser: parses standard Speech Synthesis Markup Language requests
     sent by iOS AVSpeechSynthesisProviderAudioUnit and Android
     TextToSpeechService into clean text plus cadence/emotion cues.
"""

from __future__ import annotations

import json
import pathlib
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Tuple


def parse_ssml(ssml_or_text: str) -> Dict[str, Any]:
    """Parse SSML or plain text safely into speakable text and delivery cues.

    Args:
        ssml_or_text: Raw plain text or SSML markup from an OS TTS bridge.

    Returns:
        Dictionary with keys text, cadence ('natural' or 'slow_clear'),
        emotion ('neutral' or 'clear'), and is_ssml (bool).
    """
    raw = str(ssml_or_text or "").strip()
    if not raw:
        return {
            "text": "",
            "cadence": "natural",
            "emotion": "neutral",
            "is_ssml": False,
        }
    if "<" not in raw or ">" not in raw:
        return {
            "text": raw,
            "cadence": "natural",
            "emotion": "neutral",
            "is_ssml": False,
        }

    cadence = "natural"
    emotion = "neutral"
    wrapped = (
        raw if raw.lstrip().startswith("<speak") else f"<speak>{raw}</speak>"
    )
    try:
        root = ET.fromstring(wrapped)
    except ET.ParseError:
        # Fallback: strip XML tags cleanly on malformed vendor SSML.
        plain = re.sub(r"<[^>]+>", " ", raw)
        plain = re.sub(r"\s+", " ", plain).strip()
        return {
            "text": plain,
            "cadence": cadence,
            "emotion": emotion,
            "is_ssml": True,
        }

    parts: List[str] = []

    def _walk(node: ET.Element) -> None:
        """Recursively traverse SSML nodes to collect text and prosody cues.

        Args:
            node: Current XML element in the parsed SSML tree.
        """
        nonlocal cadence, emotion
        tag = node.tag.split("}")[-1].lower()
        if tag == "prosody":
            rate = str(node.attrib.get("rate") or "").lower()
            is_slow_pct = (
                rate.endswith("%")
                and rate[:-1].isdigit()
                and int(rate[:-1]) < 88
            )
            if rate in ("slow", "x-slow") or is_slow_pct:
                cadence = "slow_clear"
        elif tag == "emphasis":
            lvl = str(node.attrib.get("level") or "moderate").lower()
            if lvl in ("strong", "moderate"):
                emotion = "clear"
        elif tag == "break":
            parts.append(",")

        if node.text and node.text.strip():
            parts.append(node.text.strip())
        for child in node:
            _walk(child)
            if child.tail and child.tail.strip():
                parts.append(child.tail.strip())

    _walk(root)
    text = re.sub(r"\s+,", ",", " ".join(parts))
    text = re.sub(r"\s+", " ", text).strip()
    return {
        "text": text,
        "cadence": cadence,
        "emotion": emotion,
        "is_ssml": True,
    }


def export_obz_package(
    board_manifest_path: pathlib.Path,
    out_obz_path: pathlib.Path,
    board_name: str = "Open Voice Bank Board",
    locale: str = "en",
    columns: int = 4,
) -> Dict[str, Any]:
    """Package an exported AAC phrase bank into an Open Board Format archive.

    Follows the Open Board Format v0.1 specification (openboardformat.org):
      - manifest.json (root board pointer and file paths)
      - boards/main.obf (grid buttons and embedded audio references)
      - sounds/<id>.mp3 (or .wav fallback)

    Args:
        board_manifest_path: Path to board_manifest.json from export-board.
        out_obz_path: Destination .obz ZIP file path.
        board_name: Display title embedded inside boards/main.obf.
        locale: BCP-47 locale tag for the board.
        columns: Grid column count (clamped to >= 1).

    Returns:
        Summary dictionary with schema_version, obz_path, n_buttons,
        n_embedded_sounds, and size_kb.

    Raises:
        ValueError: If board_manifest.json contains zero phrases.
        OSError: If input manifest or output archive cannot be accessed.
    """
    board_manifest_path = pathlib.Path(board_manifest_path)
    base_dir = board_manifest_path.parent
    bm = json.loads(board_manifest_path.read_text(encoding="utf-8"))
    phrases = bm.get("phrases") or []
    if not phrases:
        raise ValueError("Board manifest contains zero phrases.")

    buttons: List[Dict[str, Any]] = []
    sounds: List[Dict[str, Any]] = []
    zip_files: List[Tuple[str, pathlib.Path]] = []
    paths_sounds: Dict[str, str] = {}

    palette = {
        "greetings": "rgb(31, 111, 235)",
        "everyday": "rgb(137, 87, 229)",
        "social": "rgb(219, 97, 162)",
        "clarification": "rgb(158, 106, 3)",
        "comfort": "rgb(56, 139, 253)",
        "feelings": "rgb(110, 118, 129)",
        "urgent": "rgb(248, 81, 73)",
    }

    for idx, ph in enumerate(phrases):
        bid = f"btn_{idx + 1:03d}"
        sid = f"snd_{idx + 1:03d}"
        audio_rel = ph.get("mp3") or ph.get("wav")
        audio_src = (base_dir / audio_rel) if audio_rel else None
        sound_arc: Optional[str] = None
        if audio_src is not None and audio_src.is_file():
            ext = audio_src.suffix.lower()
            ctype = "audio/mpeg" if ext == ".mp3" else "audio/wav"
            sound_arc = f"sounds/{ph['id']}{ext}"
            sounds.append(
                {"id": sid, "path": sound_arc, "content_type": ctype}
            )
            paths_sounds[sid] = sound_arc
            zip_files.append((sound_arc, audio_src))

        cat = str(ph.get("category") or "general").lower()
        btn: Dict[str, Any] = {
            "id": bid,
            "label": str(ph.get("text") or ph.get("id")),
            "vocalization": str(
                ph.get("spoken_text") or ph.get("text") or ""
            ),
            "background_color": palette.get(cat, "rgb(46, 160, 67)"),
            "border_color": "rgb(240, 246, 252)",
        }
        if sound_arc is not None:
            btn["sound_id"] = sid
        buttons.append(btn)

    cols = max(1, int(columns))
    rows = (len(buttons) + cols - 1) // cols
    order: List[List[Optional[str]]] = []
    k = 0
    for _ in range(rows):
        row: List[Optional[str]] = []
        for _ in range(cols):
            if k < len(buttons):
                row.append(buttons[k]["id"])
                k += 1
            else:
                row.append(None)
        order.append(row)

    obf_board = {
        "format": "open-board-0.1",
        "id": "open_voice_bank_main",
        "locale": locale,
        "name": board_name,
        "description_html": (
            "Generated offline by Open Voice Bank (Apache-2.0 AS-IS utility; "
            "not a medical device, no clinical promises)."
        ),
        "grid": {"rows": rows, "columns": cols, "order": order},
        "buttons": buttons,
        "images": [],
        "sounds": sounds,
    }
    obz_manifest = {
        "format": "open-board-0.1",
        "root": "boards/main.obf",
        "paths": {
            "boards": {"open_voice_bank_main": "boards/main.obf"},
            "images": {},
            "sounds": paths_sounds,
        },
    }

    out_obz_path = pathlib.Path(out_obz_path)
    out_obz_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        out_obz_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as zf:
        zf.writestr(
            "manifest.json",
            json.dumps(obz_manifest, indent=2, ensure_ascii=False) + "\n",
        )
        zf.writestr(
            "boards/main.obf",
            json.dumps(obf_board, indent=2, ensure_ascii=False) + "\n",
        )
        for arc_name, src_file in zip_files:
            zf.write(src_file, arcname=arc_name)

    return {
        "schema_version": "ovb_obz_export_v1",
        "obz_path": str(out_obz_path),
        "n_buttons": len(buttons),
        "n_embedded_sounds": len(sounds),
        "size_kb": round(out_obz_path.stat().st_size / 1024.0, 2),
    }
