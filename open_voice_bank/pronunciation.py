"""In-code pronunciation, phrasing, pause, and phoneme override controls.

Allows users to fix hard-to-pronounce names, local words, phrasing pauses, or
specific sound substitutions directly in a plain JSON file without retraining
any model weights.
"""

from __future__ import annotations

from functools import lru_cache
import json
import pathlib
import re
from typing import Any, Dict, List, Optional, Tuple


@lru_cache(maxsize=256)
def _compile_word_pat(word: str) -> re.Pattern[str]:
    """Compile and cache case-insensitive whole-word override regex (T1 FSA)."""
    return re.compile(rf"(?i)\b{re.escape(word)}\b")


@lru_cache(maxsize=256)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile and cache user-defined orthographic/phoneme regex (T1 FSA)."""
    return re.compile(pattern)

DEFAULT_RULES: Dict[str, Any] = {
    "schema_version": "ovb_pronunciation_rules_v1",
    "word_overrides": {},
    "phoneme_substitutions": [],
    "pause_style": "natural",
    "enforce_terminal_punctuation": True,
}


def load_pronunciation_rules(
    path: Optional[pathlib.Path],
) -> Dict[str, Any]:
    """Load pronunciation and cadence override rules from a JSON file.

    Args:
        path: Optional path to a pronunciation override JSON file. When None,
            returns a fresh copy of DEFAULT_RULES.

    Returns:
        Dictionary containing normalized word_overrides,
        phoneme_substitutions, pause_style, and
        enforce_terminal_punctuation fields.

    Raises:
        OSError: If path is provided and cannot be read.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    rules = dict(DEFAULT_RULES)
    rules["word_overrides"] = {}
    rules["phoneme_substitutions"] = []
    if path is None:
        return rules
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data.get("word_overrides"), dict):
        rules["word_overrides"] = {
            str(k): str(v) for k, v in data["word_overrides"].items()
        }
    if isinstance(data.get("phoneme_substitutions"), list):
        rules["phoneme_substitutions"] = list(data["phoneme_substitutions"])
    if "pause_style" in data:
        rules["pause_style"] = str(data["pause_style"])
    if "enforce_terminal_punctuation" in data:
        rules["enforce_terminal_punctuation"] = bool(
            data["enforce_terminal_punctuation"]
        )
    return rules


def apply_pronunciation_rules(
    text: str,
    rules: Optional[Dict[str, Any]] = None,
    cadence: str = "natural",
) -> Tuple[str, List[Dict[str, str]]]:
    """Apply deterministic pronunciation overrides and cadence phrasing rules.

    Autoregressive speech models drop pitch smoothly and decay energy cleanly
    when a phrase terminates with explicit punctuation ('.', '?', '!') rather
    than ending mid-clause with no terminal stop.

    Args:
        text: Input text string to normalize and rewrite.
        rules: Optional rule dictionary matching DEFAULT_RULES.
        cadence: Requested delivery cadence ('natural' or 'slow_clear').

    Returns:
        Tuple of (rewritten_text, applied_rules), where applied_rules logs
        each word override, pattern substitution, or terminal cadence stop.
    """
    applied: List[Dict[str, str]] = []
    out = re.sub(r"\s+", " ", str(text or "")).strip()
    if not out:
        return "", applied

    r = rules or DEFAULT_RULES
    # 1. Exact whole-word case-insensitive overrides (longest keys first).
    overrides: Dict[str, str] = r.get("word_overrides") or {}
    for src in sorted(overrides.keys(), key=len, reverse=True):
        dst = str(overrides[src])
        pat = _compile_word_pat(src)
        if pat.search(out):
            out = pat.sub(dst, out)
            applied.append({"kind": "word_override", "from": src, "to": dst})

    # 2. Optional user-defined orthographic/phoneme-pattern rules.
    for sub in r.get("phoneme_substitutions") or []:
        pat_s = str(sub.get("pattern") or "")
        rep_s = str(sub.get("replacement") or "")
        if not pat_s:
            continue
        pat = _compile_pattern(pat_s)
        if pat.search(out):
            out = pat.sub(rep_s, out)
            applied.append({"kind": "pattern", "from": pat_s, "to": rep_s})

    # 3. Cadence / clarity phrasing adjustments without artificial dashes.
    eff_cadence = cadence or str(r.get("pause_style") or "natural")
    if eff_cadence == "slow_clear":
        out = re.sub(r"\s*;\s*", ". ", out)
        out = re.sub(
            r"\s+(and then|because|however|please)\s+",
            r", \1 ",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r",\s*,+", ",", out)

    # 4. Ensure clean terminal punctuation so cadence resolves without clips.
    if (
        r.get("enforce_terminal_punctuation", True)
        and out
        and out[-1] not in ".!?"
    ):
        out = out + "."
        applied.append(
            {
                "kind": "terminal_cadence_stop",
                "from": "(none)",
                "to": ".",
            }
        )

    return out, applied
