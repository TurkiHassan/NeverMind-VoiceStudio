#!/usr/bin/env python3
"""Prepare and segment an Arabic MSA script for NeverMind-VoiceStudio.

Supports two standalone engine paths:
1. `--engine habibi` (default): Habibi-TTS Specialized MSA
   - Strips Arabic diacritics and tatweel (Habibi performs best on raw undiacritized MSA).
   - Strips problematic punctuation (`؛`, `;`, `—`, `–`).
   - Splits into 8-15 word segments respecting sentence and clause boundaries.
2. `--engine phonon`: Gradium Phonon 40M Arabic (`gradium/phonon-40m-ar`)
   - Preserves targeted Arabic diacritics (Phonon obeys diacritics natively).
   - Automatically strips harakat from the final letter before pause punctuation (waqf-aware).
   - Groups sentences into longer breath units (default up to 60 words) for fluid prosody.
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
TATWEEL_RE = re.compile(r"\u0640")
# Strip harakat/tanween/sukun attached to the final Arabic letter immediately before pause punctuation or EOS
WAQF_DIACRITICS_RE = re.compile(r"([\u0621-\u064A\u0671])([\u064b-\u0652\u0670]+)(?=\s*(?:[.،؟!]|$))")
WAQF_TANWEEN_ALIF_RE = re.compile(r"\u064b(?=[اى]\s*(?:[.،؟!]|$))")
DIGITS_RE = re.compile(r"[0-9\u0660-\u0669]+")
LATIN_RE = re.compile(r"[A-Za-z]+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.؟!])\s+")


def load_voice(voice_id: str | None, engine: str | None = None) -> tuple[str, dict]:
    data = json.loads(VOICES_PATH.read_text(encoding="utf-8"))
    if voice_id:
        vid = voice_id
    elif engine == "phonon":
        vid = data.get("default_phonon_voice", "phonon_default")
    else:
        vid = data["default_voice"]
    if vid not in data["voices"]:
        available = ", ".join(sorted(data["voices"].keys()))
        raise SystemExit(f"Unknown voice '{vid}'. Available: {available}")
    return vid, data["voices"][vid]


def resolve_engine(engine_arg: str | None, voice_cfg: dict) -> str:
    voice_engine = voice_cfg.get("engine", "habibi")
    if engine_arg is None:
        return voice_engine
    if engine_arg != voice_engine:
        raise SystemExit(
            f"Engine/voice mismatch: --engine '{engine_arg}' cannot be used with voice "
            f"'{voice_cfg.get('label', '?')}' (engine='{voice_engine}')."
        )
    return engine_arg


def strip_waqf_diacritics(text: str) -> str:
    """Remove final-letter harakat/tanween directly before pause punctuation or end of text."""
    text = WAQF_TANWEEN_ALIF_RE.sub("", text)
    return WAQF_DIACRITICS_RE.sub(lambda match: match[1] + ("\u0651" if "\u0651" in match[2] else ""), text)


def clean_text(raw: str, engine: str = "habibi") -> tuple[str, list[str]]:
    warnings: list[str] = []
    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    if engine == "habibi":
        if DIACRITICS_RE.search(text):
            warnings.append(
                "Removed Arabic diacritics/tatweel (Habibi Specialized MSA performs best on raw undiacritized text)."
            )
            text = DIACRITICS_RE.sub("", text)
    else:
        if TATWEEL_RE.search(text):
            text = TATWEEL_RE.sub("", text)
        stripped = strip_waqf_diacritics(text)
        if stripped != text:
            warnings.append(
                "Stripped final harakat before pause punctuation (waqf-aware mode for natural Phonon pauses)."
            )
            text = stripped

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

    final_chunks: list[str] = []
    for chunk in chunks:
        cwords = chunk.split()
        if len(cwords) <= max_words:
            final_chunks.append(chunk)
            continue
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


def group_breath_units(sentences: list[str], max_words: int) -> list[str]:
    """Pack full sentences into breath units up to max_words (used by Phonon)."""
    units: list[str] = []
    buf = ""
    for sent in sentences:
        if not buf:
            buf = sent
        elif len((buf + " " + sent).split()) <= max_words:
            buf = f"{buf} {sent}"
        else:
            units.append(buf)
            buf = sent
    if buf:
        units.append(buf)
    return units


def build_plan(
    text: str,
    voice_id: str,
    voice_cfg: dict,
    max_words_override: int | None = None,
    speed_override: float | None = None,
    engine: str = "habibi",
) -> dict:
    engine = resolve_engine(engine, voice_cfg)
    cleaned, warnings = clean_text(text, engine=engine)
    max_words = max_words_override or int(voice_cfg["max_words"])

    paragraphs = [p for p in cleaned.split("\n\n") if p.strip()]
    segments = []
    seg_idx = 1

    if engine == "phonon":
        duration_delta = speed_override if speed_override is not None else float(voice_cfg.get("duration_delta", 0.0))
        for p_idx, para in enumerate(paragraphs):
            raw_sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
            norm_sents = [s if s[-1] in ".؟!" else f"{s}." for s in raw_sentences]
            units = group_breath_units(norm_sents, max_words)
            is_last_para = p_idx == len(paragraphs) - 1
            for u_idx, unit_text in enumerate(units):
                is_last_unit = u_idx == len(units) - 1
                unit_text = strip_waqf_diacritics(unit_text)
                if is_last_unit and is_last_para:
                    pause_ms = 0
                elif is_last_unit:
                    pause_ms = int(voice_cfg.get("paragraph_pause_ms", 650))
                else:
                    pause_ms = int(voice_cfg.get("sentence_pause_ms", 450))

                seg_warnings: list[str] = []
                if DIGITS_RE.search(unit_text):
                    seg_warnings.append(
                        "Contains digits — Phonon reads digits natively in modern Arabic, but spelling them out gives strict classical MSA grammar."
                    )
                if LATIN_RE.search(unit_text):
                    seg_warnings.append("Contains Latin characters — transliterate into Arabic letters.")
                wc = len(unit_text.split())

                segments.append(
                    {
                        "id": f"s{seg_idx}",
                        "text": unit_text,
                        "word_count": wc,
                        "boundary": "paragraph" if is_last_unit else "sentence",
                        "pause_after_ms": pause_ms,
                        "duration_delta": duration_delta,
                        "gold": "",
                        "accept": [],
                        "warnings": seg_warnings,
                    }
                )
                seg_idx += 1

        return {
            "engine": "phonon-40m-ar",
            "model_id": "gradium/phonon-40m-ar",
            "voice_id": voice_id,
            "phonon_voice": voice_cfg["phonon_voice"],
            "voice_label": voice_cfg["label"],
            "commercial_safe": voice_cfg["commercial_safe"],
            "duration_delta": duration_delta,
            "post_atempo": 1.0,
            "global_warnings": warnings,
            "segments": segments,
        }

    # Habibi-TTS Specialized MSA path (100% preserved)
    speed = speed_override if speed_override is not None else float(voice_cfg["neural_speed"])
    for p_idx, para in enumerate(paragraphs):
        raw_sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for s_idx, sent in enumerate(raw_sentences):
            is_last_sent_in_para = s_idx == len(raw_sentences) - 1
            is_last_para = p_idx == len(paragraphs) - 1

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

                seg_warnings = []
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
                        "gold": "",
                        "accept": [],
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
    parser.add_argument(
        "-e",
        "--engine",
        choices=["habibi", "phonon"],
        default=None,
        help="TTS engine path: 'phonon' (local fast, waqf-targeted diacritics) or 'habibi' (default unless a phonon_* voice is chosen)",
    )
    parser.add_argument("--backend", choices=["ptts", "llama-cpp"], default=None,
                        help="Phonon only: explicitly pin native ptts or tested llama.cpp in plan.json")
    parser.add_argument("-v", "--voice", default=None, help="Voice ID from voices.json")
    parser.add_argument("--max-words", type=int, default=None, help="Override max words per segment")
    parser.add_argument("--speed", type=float, default=None, help="Override Habibi neural speed or Phonon duration_delta")
    args = parser.parse_args()

    if not args.input or args.input == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args.input).read_text(encoding="utf-8")

    if not raw.strip():
        raise SystemExit("Input script is empty.")

    voice_id, voice_cfg = load_voice(args.voice, engine=args.engine)
    engine = resolve_engine(args.engine, voice_cfg)
    if args.backend and engine != "phonon":
        parser.error("--backend is for Phonon only. Habibi uses colab_worker.py.")
    plan = build_plan(raw, voice_id, voice_cfg, args.max_words, args.speed, engine=engine)
    if args.backend:
        if args.backend == "llama-cpp" and (plan["phonon_voice"] != "default" or plan["duration_delta"] != 0):
            parser.error("Phonon llama-cpp requires phonon_default and duration_delta=0. Use ptts for catalog voices/rate.")
        plan["backend"] = args.backend

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    pace_desc = (
        f"duration_delta={plan['duration_delta']}"
        if engine == "phonon"
        else f"speed={plan['default_speed']}"
    )
    path_label = "Habibi Studio — colab_worker.py" if engine == "habibi" else (
        "Phonon Local — phonon_worker.py (" + (plan.get("backend") or "ptts default; llama-cpp optional") + ")")
    print(f"Engine path: {path_label}")
    print(f"Created plan: {out_path} ({len(plan['segments'])} segments, engine={plan['engine']}, voice={voice_id}, {pace_desc})")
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
