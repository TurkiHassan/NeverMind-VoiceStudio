#!/usr/bin/env python3
"""Prepare and segment an Arabic MSA script for Habibi-TTS Specialized MSA.

Applies empirically verified rules:
- Strips Arabic diacritics and tatweel (Habibi Specialized MSA performs best on raw MSA text).
- Strips problematic punctuation (Arabic semicolon `؛`, em/en dashes `—`/`–`).
- Splits into 8-15 word segments respecting sentence and clause boundaries.
- Flags bare numbers, Latin tokens, or overly long segments for editorial cleanup before rendering.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOICES_PATH = ROOT / "voices.json"

DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
DIGITS_RE = re.compile(r"[0-9\u0660-\u0669]+")
LATIN_RE = re.compile(r"[A-Za-z]+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.؟!])\s+")


def load_voice(voice_id: str | None) -> tuple[str, dict]:
    data = json.loads(VOICES_PATH.read_text(encoding="utf-8"))
    vid = voice_id or data["default_voice"]
    if vid not in data["voices"]:
        available = ", ".join(sorted(data["voices"].keys()))
        raise SystemExit(f"Unknown voice '{vid}'. Available: {available}")
    return vid, data["voices"][vid]


def clean_text(raw: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    if DIACRITICS_RE.search(text):
        warnings.append(
            "Removed Arabic diacritics/tatweel (Habibi Specialized MSA performs best on raw undiacritized text)."
        )
        text = DIACRITICS_RE.sub("", text)

    if any(ch in text for ch in ("؛", ";", "—", "–")):
        warnings.append(
            "Replaced problematic punctuation (؛ / ; / — / –) with Arabic comma or space to prevent vocal artifacts."
        )
        text = text.replace("؛", "،").replace(";", "،")
        text = text.replace("—", "، ").replace("–", "، ")

    # Normalize quotation marks and parentheses that can disrupt prosody
    text = re.sub(r'[«»"“”\(\)\[\]]+', " ", text)
    # Collapse repeated spaces inside lines while preserving paragraph breaks
    paragraphs = []
    for block in re.split(r"\n\s*\n", text.strip()):
        merged = re.sub(r"\s+", " ", block).strip()
        if merged:
            paragraphs.append(merged)
    return "\n\n".join(paragraphs), warnings


def split_clause_chunks(sentence: str, max_words: int) -> list[tuple[str, str]]:
    """Split a long sentence into clause-level chunks with boundary type ('clause' | 'sentence')."""
    words = sentence.split()
    if len(words) <= max_words:
        return [(sentence, "sentence")]

    # First try splitting on Arabic comma `،`
    parts = [p.strip() for p in sentence.split("،") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for i, part in enumerate(parts):
        suffix = "،" if i < len(parts) - 1 else ""
        candidate_part = f"{part}{suffix}"
        if not buf:
            buf = candidate_part
        elif len((buf + " " + candidate_part).split()) <= max_words:
            buf = f"{buf} {candidate_part}"
        else:
            chunks.append(buf)
            buf = candidate_part
    if buf:
        chunks.append(buf)

    # If any chunk still exceeds max_words, split safely on conjunction boundaries or midpoint
    final_chunks: list[str] = []
    for chunk in chunks:
        cwords = chunk.split()
        if len(cwords) <= max_words:
            final_chunks.append(chunk)
            continue
        # Walk and cut near max_words preferring natural conjunctions
        conj = {"و", "بل", "لكن", "أو", "ثم", "حيث", "بينما", "عندما", "لأن", "التي", "الذي"}
        start = 0
        while start < len(cwords):
            end = min(start + max_words, len(cwords))
            if end < len(cwords):
                cut = end
                for idx in range(end, max(start + 5, start + max_words // 2), -1):
                    if cwords[idx] in conj or cwords[idx].startswith("و"):
                        cut = idx
                        break
                final_chunks.append(" ".join(cwords[start:cut]))
                start = cut
            else:
                final_chunks.append(" ".join(cwords[start:end]))
                start = end

    result: list[tuple[str, str]] = []
    for idx, ch in enumerate(final_chunks):
        kind = "sentence" if idx == len(final_chunks) - 1 else "clause"
        result.append((ch, kind))
    return result


def build_plan(
    text: str,
    voice_id: str,
    voice_cfg: dict,
    max_words_override: int | None = None,
    speed_override: float | None = None,
) -> dict:
    cleaned, warnings = clean_text(text)
    max_words = max_words_override or int(voice_cfg["max_words"])
    speed = speed_override if speed_override is not None else float(voice_cfg["neural_speed"])

    paragraphs = [p for p in cleaned.split("\n\n") if p.strip()]
    segments = []
    seg_idx = 1

    for p_idx, para in enumerate(paragraphs):
        raw_sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for s_idx, sent in enumerate(raw_sentences):
            is_last_sent_in_para = s_idx == len(raw_sentences) - 1
            is_last_para = p_idx == len(paragraphs) - 1

            # Ensure sentence ends with clean punctuation for natural falling/rising intonation
            if sent[-1] not in ".؟!":
                sent = sent + "."

            chunks = split_clause_chunks(sent, max_words)
            for c_idx, (chunk_text, boundary_kind) in enumerate(chunks):
                is_last_chunk = c_idx == len(chunks) - 1
                if is_last_chunk and is_last_sent_in_para and is_last_para:
                    pause_ms = 0
                elif is_last_chunk and is_last_sent_in_para:
                    pause_ms = int(voice_cfg["paragraph_pause_ms"])
                elif boundary_kind == "sentence":
                    pause_ms = int(voice_cfg["sentence_pause_ms"])
                else:
                    pause_ms = int(voice_cfg["clause_pause_ms"])

                seg_warnings: list[str] = []
                if DIGITS_RE.search(chunk_text):
                    seg_warnings.append("Contains bare digits — spell numbers out in Arabic MSA words.")
                if LATIN_RE.search(chunk_text):
                    seg_warnings.append("Contains Latin characters — transliterate into Arabic letters.")
                wc = len(chunk_text.split())
                if wc > max_words:
                    seg_warnings.append(f"Word count ({wc}) exceeds target ({max_words}).")

                segments.append(
                    {
                        "id": f"s{seg_idx}",
                        "text": chunk_text,
                        "word_count": wc,
                        "boundary": boundary_kind,
                        "pause_after_ms": pause_ms,
                        "speed": speed,
                        "gold": "",  # fully diacritized ruler for the ear (written by the agent, reviewed by the user)
                        "accept": [],  # alternative correct readings the ear must not flag, e.g. "جُمْعَةٍ"
                        "warnings": seg_warnings,
                    }
                )
                seg_idx += 1

    return {
        "engine": "habibi-tts-specialized-msa",
        "voice_id": voice_id,
        "voice_label": voice_cfg["label"],
        "commercial_safe": voice_cfg["commercial_safe"],
        "ref_audio": voice_cfg["ref_audio"],
        "ref_text": voice_cfg["ref_text"],
        "default_speed": speed,
        "post_atempo": float(voice_cfg.get("post_atempo", 1.0)),
        "global_warnings": warnings,
        "segments": segments,
    }


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = argparse.ArgumentParser(description="Prepare Arabic MSA script into VoiceStudio plan.json")
    parser.add_argument("input", nargs="?", help="Path to UTF-8 Arabic text file (or '-' for stdin)")
    parser.add_argument("-o", "--output", required=True, help="Output plan.json path")
    parser.add_argument("-v", "--voice", default=None, help="Voice ID from voices.json (default: from voices.json)")
    parser.add_argument("--max-words", type=int, default=None, help="Override max words per segment")
    parser.add_argument("--speed", type=float, default=None, help="Override neural TTS speed")
    args = parser.parse_args()

    if not args.input or args.input == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args.input).read_text(encoding="utf-8")

    if not raw.strip():
        raise SystemExit("Input script is empty.")

    voice_id, voice_cfg = load_voice(args.voice)
    plan = build_plan(raw, voice_id, voice_cfg, args.max_words, args.speed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Created plan: {out_path} ({len(plan['segments'])} segments, voice={voice_id}, speed={plan['default_speed']})")
    if not plan["commercial_safe"]:
        print(f"  [NOTICE] Voice '{voice_id}' is marked non-commercial ({voice_cfg['license']}).")
    for w in plan["global_warnings"]:
        print(f"  [WARN] {w}")
    for seg in plan["segments"]:
        flag = "  <-- CHECK" if seg["warnings"] else ""
        print(f"  {seg['id']} ({seg['word_count']}w, pause={seg['pause_after_ms']}ms): {seg['text']}{flag}")
        for sw in seg["warnings"]:
            print(f"      ! {sw}")


if __name__ == "__main__":
    main()
