#!/usr/bin/env python3
"""Synthesis + ASR QA worker for NeverMind-VoiceStudio (Habibi-TTS Specialized MSA + Faster-Whisper).

Runs identically on:
  - Local NVIDIA CUDA GPU (Windows / Linux) or CPU / Apple Silicon (MPS fallback)
  - Google Colab GPU (`/tmp/habibi_venv`, with MPLBACKEND=Agg)

Example (local):
  python scripts/colab_worker.py --plan projects/demo/plan.json \
      --ref-audio references/clartts_msa_1.wav --ref-text references/clartts_msa_1.txt \
      --out-dir projects/demo --no-archive

Example (Colab):
  MPLBACKEND=Agg /tmp/habibi_venv/bin/python colab_worker.py \
      --plan /content/voicestudio/plan.json \
      --ref-audio /content/voicestudio/ref.wav \
      --ref-text /content/voicestudio/ref.txt \
      --out-dir /content/voicestudio/out
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

# Take headroom before 16-bit write (see the clipping note at sf.write below).
HEADROOM_GAIN = 10 ** (-6 / 20)   # fixed -6 dB for every take
PEAK_CEILING = 10 ** (-1 / 20)    # never write above -1 dBFS


AR_DIAC = re.compile(r"[\u064b-\u065f\u0670\u0640]")
NON_AR = re.compile(r"[^\u0621-\u064a\s]")


def normalize_arabic(text: str) -> str:
    t = AR_DIAC.sub("", text)
    t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    t = t.replace("ة", "ه").replace("ى", "ي")
    t = NON_AR.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def parse_seeds(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def validate_habibi_plan(plan: dict, out_dir: Path) -> None:
    if plan.get("engine") != "habibi-tts-specialized-msa":
        raise SystemExit("Wrong engine plan. Habibi requires prepare_script.py --engine habibi; use phonon_worker.py for Phonon.")
    report_path = out_dir / "report.json"
    if report_path.exists():
        existing = json.loads(report_path.read_text(encoding="utf-8"))
        # Legacy Habibi reports had no engine field; recognize by the CER threshold.
        existing_engine = existing.get("engine")
        if existing_engine != "habibi-tts-specialized-msa" and not (
            existing_engine is None and "cer_threshold" in existing
        ):
            raise SystemExit("Output directory contains a different engine report. Use a separate directory.")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = argparse.ArgumentParser(description="Synthesize and QA-score MSA segments with Habibi-TTS")
    parser.add_argument("--plan", required=True, help="Path to plan.json")
    parser.add_argument("--ref-audio", required=True, help="Path to reference 24kHz mono WAV")
    parser.add_argument("--ref-text", required=True, help="Path to reference raw MSA transcript .txt")
    parser.add_argument("--out-dir", required=True, help="Output directory for takes/ and report.json")
    parser.add_argument("--seeds", default="101,202,303,404,505,606",
                        help="Comma-separated seeds (round 1: 101..606; round 2 for segments the ear rejects: 707..1212)")
    parser.add_argument("--append", action="store_true",
                        help="With --only: add these seeds' candidates to the segment's existing ones instead of replacing them")
    parser.add_argument("--cer-threshold", type=float, default=0.04, help="Max CER for automatic PASS")
    parser.add_argument("--only", default="", help="Optional comma-separated segment IDs to (re)generate, e.g. s1,s3")
    parser.add_argument("--nfe-step", type=int, default=32, help="Diffusion NFE steps (default 32)")
    parser.add_argument("--cfg-strength", type=float, default=2.0, help="CFG strength (default 2.0)")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto",
                        help="TTS compute device (default: auto -> cuda if available, else cpu)")
    parser.add_argument("--no-archive", action="store_true",
                        help="Skip creating takes.tar.gz (recommended when running locally)")
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    validate_habibi_plan(plan, out_dir)

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from cached_path import cached_path
    from faster_whisper import WhisperModel
    from f5_tts.infer.utils_infer import infer_process, load_model, load_vocoder, preprocess_ref_audio_text
    from f5_tts.model import DiT
    from jiwer import cer as calc_cer, wer as calc_wer

    t0 = time.time()
    ref_text_raw = Path(args.ref_text).read_text(encoding="utf-8").strip()
    takes_dir = out_dir / "takes"
    takes_dir.mkdir(parents=True, exist_ok=True)

    only_ids = {x.strip() for x in args.only.split(",") if x.strip()}
    seeds = parse_seeds(args.seeds)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "mps":
        has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        device = "mps" if has_mps else "cpu"
    else:
        device = args.device
    asr_device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[VoiceStudio Worker] TTS={device}, ASR={asr_device}, segments={len(plan['segments'])}, seeds={seeds}")

    # Load Habibi-TTS Specialized MSA (Apache 2.0)
    ckpt_path = str(cached_path("hf://SWivid/Habibi-TTS/Specialized/MSA/model_200000.safetensors"))
    vocab_path = str(cached_path("hf://SWivid/Habibi-TTS/Specialized/MSA/vocab.txt"))
    model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
    tts_model = load_model(DiT, model_cfg, ckpt_path, vocab_file=vocab_path, device=device)
    vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)

    ref_audio_proc, ref_text_proc = preprocess_ref_audio_text(str(args.ref_audio), ref_text_raw)
    print(f"[VoiceStudio Worker] Reference prepared: {ref_audio_proc}")

    # Load Faster-Whisper large-v3-turbo for automated Arabic ASR scoring (CTranslate2 supports cuda/cpu)
    asr_compute = "float16" if asr_device == "cuda" else "int8"
    asr = WhisperModel("deepdml/faster-whisper-large-v3-turbo-ct2", device=asr_device, compute_type=asr_compute)

    # Load previous report if doing selective --only re-render
    report_path = out_dir / "report.json"
    existing_by_id: dict[str, dict] = {}
    cand_dir = takes_dir / "cand"
    cand_dir.mkdir(exist_ok=True)
    if only_ids and report_path.exists():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        for item in prev.get("segments", []):
            existing_by_id[item["id"]] = item

    results = []
    for seg in plan["segments"]:
        sid = seg["id"]
        if only_ids and sid not in only_ids:
            if sid in existing_by_id:
                results.append(existing_by_id[sid])
            continue

        text = seg["text"]
        speed = float(seg.get("speed", plan.get("default_speed", 0.88)))
        norm_target = normalize_arabic(text)
        best = None
        candidates = []
        if args.append and sid in existing_by_id:
            prev = existing_by_id[sid]
            if prev.get("text") == text:
                candidates = [c for c in prev.get("candidates", []) if c["seed"] not in seeds]
                for c in candidates:
                    if best is None or c["cer"] < best["cer"]:
                        best = {**c, "wav": None, "sr": None}

        for seed in seeds:
            torch.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(seed)

            wav, sr, _ = infer_process(
                ref_audio_proc,
                ref_text_proc,
                text,
                tts_model,
                vocoder,
                mel_spec_type="vocos",
                nfe_step=args.nfe_step,
                cfg_strength=args.cfg_strength,
                speed=speed,
                device=device,
            )

            wav_np = np.asarray(wav, dtype=np.float32)
            # Habibi/vocos output overshoots full scale by ~3-4 dB on loud syllables; writing that
            # straight to PCM_16 hard-clips it (audible crackle). Apply one fixed headroom gain to
            # every take so segment levels stay comparable (master_audio.py loudness-normalizes later),
            # and pull a take down further only if it would still exceed -1 dBFS.
            raw_peak = float(np.abs(wav_np).max()) if wav_np.size else 0.0
            wav_np = wav_np * HEADROOM_GAIN
            extra_gain_db = 0.0
            if raw_peak * HEADROOM_GAIN > PEAK_CEILING:
                extra = PEAK_CEILING / (raw_peak * HEADROOM_GAIN)
                wav_np = wav_np * extra
                extra_gain_db = 20 * float(np.log10(extra))
            raw_peak_dbfs = round(20 * float(np.log10(max(raw_peak, 1e-9))), 2)
            duration_s = float(len(wav_np) / sr)
            cand_file = f"takes/cand/{sid}__s{seed}.wav"
            sf.write(str(out_dir / cand_file), wav_np, sr, subtype="PCM_16")

            # Resample to 16kHz in memory to bypass PyAV open() version mismatch
            wav_t = torch.from_numpy(wav_np).unsqueeze(0)
            wav_16k = torchaudio.functional.resample(wav_t, sr, 16000).squeeze(0).numpy()

            asr_segs, _ = asr.transcribe(wav_16k, language="ar", beam_size=5, vad_filter=False)
            transcript = " ".join(s.text.strip() for s in asr_segs).strip()
            norm_hyp = normalize_arabic(transcript)

            cer_val = float(calc_cer(norm_target, norm_hyp)) if norm_target else 0.0
            wer_val = float(calc_wer(norm_target, norm_hyp)) if norm_target else 0.0

            cand = {
                "seed": seed,
                "cer": round(cer_val, 4),
                "wer": round(wer_val, 4),
                "duration_s": round(duration_s, 3),
                "raw_peak_dbfs": raw_peak_dbfs,
                "extra_gain_db": round(extra_gain_db, 2),
                "transcript": transcript,
                "file": cand_file,
            }
            candidates.append(cand)

            if best is None or cer_val < best["cer"]:
                best = {**cand, "wav": wav_np, "sr": sr}

        assert best is not None
        out_wav = takes_dir / f"{sid}.wav"
        if best["wav"] is None:  # best is an earlier-round candidate already on disk
            import shutil
            shutil.copy(out_dir / best["file"], out_wav)
        else:
            sf.write(str(out_wav), best["wav"], best["sr"], subtype="PCM_16")

        passed = best["cer"] <= args.cer_threshold
        seg_report = {
            "id": sid,
            "text": text,
            "speed": speed,
            "chosen_seed": best["seed"],
            "cer": best["cer"],
            "wer": best["wer"],
            "duration_s": best["duration_s"],
            "transcript": best["transcript"],
            "passed": passed,
            "gold": seg.get("gold", ""),
            "accept": seg.get("accept", []),
            "wav_file": f"takes/{sid}.wav",
            "candidates": candidates,
        }
        results.append(seg_report)
        status = "PASS" if passed else "RETRY"
        print(f"  [{status}] {sid}: CER={best['cer']:.4f} WER={best['wer']:.4f} dur={best['duration_s']:.2f}s seed={best['seed']}")
        if not passed:
            print(f"         target: {text}")
            print(f"         heard : {best['transcript']}")

    failed_ids = [r["id"] for r in results if not r["passed"]]
    report = {
        "engine": "habibi-tts-specialized-msa",
        "voice_id": plan.get("voice_id"),
        "cer_threshold": args.cer_threshold,
        "elapsed_s": round(time.time() - t0, 2),
        "all_passed": len(failed_ids) == 0,
        "failed_ids": failed_ids,
        "segments": results,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Bundle takes/ into a single tar.gz for fast one-request download from Colab
    if not args.no_archive:
        archive_path = out_dir / "takes.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(takes_dir, arcname="takes")

    print(f"[VoiceStudio Worker] Done in {report['elapsed_s']}s. Failed segments: {failed_ids or 'none'}")


if __name__ == "__main__":
    main()
