#!/usr/bin/env python3
"""Standalone local synthesis worker for Gradium Phonon 40M Arabic (`gradium/phonon-40m-ar`).

Runs 100% locally via the Rust-backed `ptts` package inside `.venv-phonon` (no PyTorch,
no Google Colab required). Outputs `takes/sX.wav`, `takes/cand/sX__s<seed>.wav`, and
`report.json` in the exact format consumed by `scripts/ear_select.py` and `scripts/master_audio.py`.

License notice: `gradium/phonon-40m-ar` weights are licensed under CC BY-NC 4.0
(non-commercial research and personal use only) and require accepting the gated repo terms
on Hugging Face (`https://huggingface.co/gradium/phonon-40m-ar`) + `hf auth login`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
import array
import json
import os
import shutil
import sys
import time
import wave
from pathlib import Path
from typing import Callable

MODEL_ID = "gradium/phonon-40m-ar"
VOICES_REPO = "gradium/phonon-voices"
LLAMA_BUILD = "13701"
LLAMA_COMMIT = "8d72c26b8"
ROOT = Path(__file__).resolve().parent.parent
LOCAL_LLAMA = ROOT / ".local" / "phonon-llama-b13701"


def resolve_backend(plan: dict, override: str | None) -> str:
    if plan.get("engine") != "phonon-40m-ar":
        raise SystemExit("Wrong engine plan. Phonon requires prepare_script.py --engine phonon.")
    pinned = plan.get("backend")
    if pinned and override and pinned != override:
        raise SystemExit(f"Plan pins Phonon backend {pinned}; cannot use {override}. Prepare a separate plan.")
    backend = override or pinned or "ptts"
    if backend not in ("ptts", "llama-cpp"):
        raise SystemExit(f"Unknown Phonon backend: {backend}")
    return backend


def resolve_device_quant(device: str, quant: str | None) -> tuple[str, str]:
    quant = quant or ("f32" if device == "metal" else "q8_0")
    if device == "metal" and quant != "f32":
        raise SystemExit("Metal Phonon requires f32; use --quant f32 or --device cpu.")
    return device, quant


class LlamaPhonon:
    """Explicitly pinned tested llama.cpp backend; only locally provided assets."""
    sample_rate = 24000

    def __init__(self, binary: Path, model: Path, mmproj: Path, threads: int = 4):
        self.binary, self.model, self.mmproj = map(Path.resolve, (binary, model, mmproj))
        for path in (self.binary, self.model, self.mmproj):
            if not path.is_file():
                raise SystemExit(f"Missing local Phonon llama.cpp asset: {path}. See README.")
        self.threads = threads
        result = subprocess.run([str(self.binary), "--version"], check=True, capture_output=True,
                                text=True, timeout=20)
        version = result.stdout + result.stderr
        if f"build {LLAMA_BUILD}" not in version or LLAMA_COMMIT not in version:
            raise SystemExit(f"Expected tested llama.cpp build {LLAMA_BUILD} ({LLAMA_COMMIT}).")
        self.duration_delta = 0.0

    def set_conditions(self, conditions):
        self.duration_delta = float(conditions.get("duration_delta", 0))
        if self.duration_delta != 0:
            raise SystemExit("Tested llama.cpp backend supports duration_delta=0 only; use --backend ptts for rate control.")

    def synth(self, text, *, voice=None, seed=None):
        if voice not in (None, "default"):
            raise SystemExit("Tested llama.cpp bundle includes only the default voice; use --backend ptts for catalog voices.")
        with tempfile.TemporaryDirectory(prefix="phonon_llama_") as td:
            wav = Path(td) / "take.wav"
            command = [str(self.binary), "-m", str(self.model), "-mm", str(self.mmproj),
                       "--tts-voice", "default", "--tts-lang", "ar", "-p", text,
                       "-o", str(wav), "-s", str(seed), "-t", str(self.threads),
                       "-ngl", "0", "-n", "2000"]
            result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
            log = result.stdout + result.stderr
            if "exceeds the 50 token budget" in log:
                raise ValueError("Phonon segment exceeds the internal 50-token limit. Split at a natural pause and retry.")
            with wave.open(str(wav), "rb") as f:
                if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, self.sample_rate):
                    raise ValueError("Unexpected Phonon WAV format.")
                samples = array.array("h")
                samples.frombytes(f.readframes(f.getnframes()))
            if sys.byteorder != "little":
                samples.byteswap()
            if not samples or max(abs(x) for x in samples) == 0:
                raise ValueError("Phonon returned empty or silent audio.")
            return [x / 32768.0 for x in samples]


def normalized_arabic(text: str) -> str:
    text = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", text)
    text = text.translate(str.maketrans("أإآٱىة", "اااايه"))
    return " ".join(re.sub(r"[^\u0621-\u064a\s]", " ", text).split())


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1]


def local_asr_score(wav: Path, text: str, model: Path) -> dict:
    """Optional local Whisper measurement; never send audio remotely."""
    with tempfile.TemporaryDirectory(prefix="phonon_asr_") as td:
        audio = Path(td) / "audio.wav"
        output = Path(td) / "asr"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), "-ar", "16000", "-ac", "1",
                        "-c:a", "pcm_s16le", str(audio)], check=True, timeout=60)
        subprocess.run(["whisper-cli", "-m", str(model), "-f", str(audio), "-l", "ar", "-t", "4",
                        "-otxt", "-of", str(output), "-nt"], check=True, capture_output=True, timeout=180)
        transcript = output.with_suffix(".txt").read_text(encoding="utf-8").strip()
    ref, hyp = normalized_arabic(text), normalized_arabic(transcript)
    return {"cer": round(edit_distance(ref, hyp) / max(1, len(ref)), 4),
            "wer": round(edit_distance(ref.split(), hyp.split()) / max(1, len(ref.split())), 4),
            "transcript": transcript, "asr_status": "measured"}





def format_hf_auth_error(exc: Exception) -> str:
    return (
        f"Cannot access gated Hugging Face model '{MODEL_ID}' ({exc}).\n"
        "To enable Phonon 40M Arabic (CC BY-NC 4.0, automatic approval):\n"
        f"  1. Open https://huggingface.co/{MODEL_ID} and click 'Agree and access repository'.\n"
        "  2. Authenticate locally with: hf auth login  (or export HF_TOKEN)."
    )


def resolve_model_dir(model_id: str = MODEL_ID, quant: str = "q8_0") -> Path:
    """Download/locate the Phonon checkpoint locally with XET disabled to avoid stalls."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    if quant.startswith("q8"):
        ignore = ["model.safetensors", "*.q4k.gguf"]
    elif quant.startswith("q4"):
        ignore = ["model.safetensors", "*.q8.gguf"]
    else:
        ignore = ["*.gguf"]

    try:
        path = snapshot_download(model_id, ignore_patterns=ignore)
        return Path(path)
    except Exception as exc:
        msg = str(exc).lower()
        if any(tok in msg for tok in ("401", "403", "gated", "restricted", "unauthorized", "access")):
            raise SystemExit(format_hf_auth_error(exc)) from exc
        raise


def resolve_voice_path(voice_name: str) -> Path | None:
    """Resolve a Phonon voice: 'default' (bundled), a local .safetensors file, or a catalog name."""
    if not voice_name or voice_name.lower() == "default":
        return None
    local_cand = Path(voice_name)
    if local_cand.is_file():
        return local_cand

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    voices_jsonl = Path(hf_hub_download(VOICES_REPO, "voices.jsonl"))
    target = voice_name.strip().lower()
    for line in voices_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("name", "").lower() == target or row.get("voice_id", "").lower() == target:
            return Path(hf_hub_download(VOICES_REPO, row["filename"]))
    raise SystemExit(
        f"Unknown Phonon voice '{voice_name}'. Use 'default', an Arabic catalog name "
        "(Bilal, Zainab, Ammar, Suhaib, Asma, Tala), or a path to a .safetensors voice file."
    )


def write_wav_pcm16(path: Path, samples, sample_rate: int) -> float:
    """Write float32 [-1, 1] mono audio to 16-bit PCM WAV; return duration in seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import numpy as np
        import soundfile as sf

        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        arr = np.clip(arr, -1.0, 1.0)
        sf.write(str(path), arr, sample_rate, subtype="PCM_16")
        return len(arr) / float(sample_rate)
    except ImportError:
        pcm16 = array.array(
            "h",
            (max(-32768, min(32767, int(round(float(x) * 32767.0)))) for x in samples),
        )
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())
        return len(pcm16) / float(sample_rate)


def build_tts_engine(model_id: str, device: str, quant: str, voice_name: str):
    import ptts

    model_dir = resolve_model_dir(model_id=model_id, quant=quant)
    tts = ptts.TTS(str(model_dir), device=device, quant=quant, lang="ar")
    voice_path = resolve_voice_path(voice_name)
    if voice_path is not None:
        tts.add_voice(voice_name, str(voice_path))
    return tts


def run_synthesis(
    plan: dict,
    out_dir: Path,
    tts_factory: Callable[[], object],
    seeds: list[int],
    only_ids: set[str] | None,
    append: bool,
    voice_override: str | None,
    duration_delta_override: float | None,
    scorer=None,
    backend: str = "ptts",
) -> dict:
    takes_dir = out_dir / "takes"
    cand_dir = takes_dir / "cand"
    cand_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "report.json"
    prior_by_id: dict[str, dict] = {}
    prior = {}
    if report_path.exists():
        try:
            prior = json.loads(report_path.read_text(encoding="utf-8"))
            for seg in prior.get("segments", []):
                prior_by_id[seg["id"]] = seg
        except Exception:
            pass

    voice_name = voice_override or plan.get("phonon_voice") or "default"
    default_delta = (
        duration_delta_override
        if duration_delta_override is not None
        else float(plan.get("duration_delta", 0.0))
    )
    if abs(default_delta) > 0.12:
        print(
            f"[WARN] duration_delta={default_delta} exceeds recommended ±0.12 range and may add slight artifacts.",
            file=sys.stderr,
        )

    if not seeds:
        raise ValueError("At least one seed is required.")
    if prior and prior.get("engine") != "phonon-40m-ar":
        raise ValueError("Output directory contains a different engine report. Use a separate directory.")
    if prior and prior.get("backend", "ptts") != backend:
        raise ValueError("Cannot mix takes generated with a different backend. Use a new output directory.")
    if prior and prior.get("phonon_voice", "default") != voice_name:
        raise ValueError("Cannot mix takes generated with a different voice. Use a new output directory.")
    tts = tts_factory()
    sample_rate = int(getattr(tts, "sample_rate", 24000))
    report_segments: list[dict] = []

    for seg in plan["segments"]:
        sid = seg["id"]
        if not re.fullmatch(r"s[1-9][0-9]*", sid):
            raise ValueError(f"Invalid segment id: {sid}")
        if only_ids is not None and sid not in only_ids:
            if sid in prior_by_id:
                kept = dict(prior_by_id[sid])
                if kept.get("text") != seg["text"]:
                    raise ValueError(f"Segment {sid} changed; include it in --only to regenerate.")
                kept["gold"] = seg.get("gold") or kept.get("gold", "")
                kept["accept"] = seg.get("accept") or kept.get("accept", [])
                report_segments.append(kept)
            continue

        seg_delta = (
            duration_delta_override
            if duration_delta_override is not None
            else float(seg.get("duration_delta", default_delta))
        )
        if hasattr(tts, "set_conditions"):
            tts.set_conditions({"duration_delta": seg_delta})

        candidates: list[dict] = []
        previous = prior_by_id.get(sid, {})
        same_text = previous.get("text") == seg["text"]
        if append and same_text:
            for old in previous.get("candidates", []):
                if (out_dir / old["file"]).is_file():
                    candidate = dict(old)
                    if not candidate.get("asr_status"):
                        candidate.update(cer=None, wer=None, asr_status="not_measured")
                    candidates.append(candidate)
        existing_seeds = {c["seed"] for c in candidates}

        for seed in seeds:
            if append and seed in existing_seeds:
                continue
            t0 = time.perf_counter()
            pcm = tts.synth(seg["text"], voice=voice_name, seed=seed)
            compute_s = max(1e-6, time.perf_counter() - t0)
            cand_rel = Path("takes") / "cand" / f"{sid}__s{seed}.wav"
            dur_s = write_wav_pcm16(out_dir / cand_rel, pcm, sample_rate)
            rtf = round(dur_s / compute_s, 2)
            quality = scorer(out_dir / cand_rel, seg["text"]) if scorer else {"cer": None, "wer": None, "asr_status": "not_measured"}
            candidates.append(
                {
                    "seed": seed,
                    "file": cand_rel.as_posix(),
                    **quality,
                    "duration_s": round(dur_s, 3),
                    "compute_s": round(compute_s, 3),
                    "rtf_x": rtf,
                }
            )
            print(f"  {sid} seed={seed}: {dur_s:.2f}s audio in {compute_s:.2f}s ({rtf:.1f}x RT)")

        chosen = next((c for c in candidates if c["seed"] == previous.get("chosen_seed")), candidates[0])
        take = takes_dir / f"{sid}.wav"
        if not (append and same_text and take.is_file()):
            shutil.copy2(out_dir / chosen["file"], take)

        report_segments.append(
            {
                "id": sid,
                "text": seg["text"],
                "gold": seg.get("gold") or (previous.get("gold", "") if same_text else ""),
                "accept": seg.get("accept") or (previous.get("accept", []) if same_text else []),
                "chosen_seed": chosen["seed"],
                "candidates": candidates,
            }
        )

    report = {
        "engine": "phonon-40m-ar",
        "backend": backend,
        "commercial_safe": False,
        "asr_status": "mixed_or_measured" if scorer else "not_measured",
        "model_id": plan.get("model_id", MODEL_ID),
        "voice_id": plan.get("voice_id"),
        "phonon_voice": voice_name,
        "sample_rate": sample_rate,
        "segments": report_segments,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    parser = argparse.ArgumentParser(description="Local Phonon 40M Arabic synthesis worker for VoiceStudio")
    parser.add_argument("--plan", required=True, type=Path, help="Path to plan.json (generated with --engine phonon)")
    parser.add_argument("--out-dir", required=True, type=Path, help="Project output directory (writes takes/ and report.json)")
    parser.add_argument("--voice", default=None, help="Override Phonon voice ('default', Bilal, Zainab, or .safetensors path)")
    parser.add_argument("--quant", default=None, choices=["q8_0", "f32", "q4k"], help="ptts quantization (CPU default q8_0, Metal default f32)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "metal"], help="Inference backend (default: cpu)")
    parser.add_argument("--backend", choices=["ptts", "llama-cpp"], default=None,
                        help="ptts or tested local llama.cpp b13701; uses plan backend when pinned, otherwise ptts")
    parser.add_argument("--llama-bin", type=Path, default=LOCAL_LLAMA / "bin" / ("llama-tts.exe" if os.name == "nt" else "llama-tts"))
    parser.add_argument("--llama-model", type=Path, default=LOCAL_LLAMA / "phonon-ar.gguf")
    parser.add_argument("--llama-mmproj", type=Path, default=LOCAL_LLAMA / "mmproj-phonon-ar.gguf")
    parser.add_argument("--whisper-model", type=Path, help="Optional local whisper.cpp multilingual model for real CER/WER")
    parser.add_argument("--seeds", default="101", help="Comma-separated seeds (default: 101)")
    parser.add_argument("--duration-delta", type=float, default=None, help="Optional speaking rate offset (keep within ±0.12)")
    parser.add_argument("--only", default=None, help="Comma-separated segment IDs to (re)generate (e.g. s2,s4)")
    parser.add_argument("--append", action="store_true", help="Append new seeds onto existing candidates in report.json")
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    args.backend = resolve_backend(plan, args.backend)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    only_ids = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    voice_name = args.voice or plan.get("phonon_voice") or "default"
    model_id = plan.get("model_id", MODEL_ID)

    if args.backend == "llama-cpp":
        if args.device != "cpu" or args.quant not in (None, "f32"):
            raise SystemExit("Tested llama.cpp path uses CPU/f32 assets only.")
        factory = lambda: LlamaPhonon(args.llama_bin, args.llama_model, args.llama_mmproj)
    else:
        args.device, args.quant = resolve_device_quant(args.device, args.quant)
        factory = lambda: build_tts_engine(model_id, args.device, args.quant, voice_name)
    if args.whisper_model and not args.whisper_model.is_file():
        raise SystemExit("Local Whisper model not found.")
    scorer = (lambda wav, text: local_asr_score(wav, text, args.whisper_model)) if args.whisper_model else None
    print(f"Phonon local synthesis: backend={args.backend} model={model_id} voice={voice_name} seeds={seeds}")
    report = run_synthesis(
        plan=plan,
        out_dir=args.out_dir,
        tts_factory=factory,
        seeds=seeds,
        only_ids=only_ids,
        append=args.append,
        voice_override=args.voice,
        duration_delta_override=args.duration_delta,
        scorer=scorer,
        backend=args.backend,
    )
    print(f"Done ({len(report['segments'])} segments) -> {args.out_dir / 'takes'} & {args.out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
