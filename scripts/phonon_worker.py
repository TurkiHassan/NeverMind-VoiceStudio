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
) -> dict:
    takes_dir = out_dir / "takes"
    cand_dir = takes_dir / "cand"
    cand_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / "report.json"
    prior_by_id: dict[str, dict] = {}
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

    tts = tts_factory()
    sample_rate = int(getattr(tts, "sample_rate", 24000))
    report_segments: list[dict] = []

    for seg in plan["segments"]:
        sid = seg["id"]
        if only_ids is not None and sid not in only_ids:
            if sid in prior_by_id:
                kept = dict(prior_by_id[sid])
                kept["gold"] = seg.get("gold", kept.get("gold", ""))
                kept["accept"] = seg.get("accept", kept.get("accept", []))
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
        if append and sid in prior_by_id:
            candidates.extend(prior_by_id[sid].get("candidates", []))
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
            candidates.append(
                {
                    "seed": seed,
                    "file": cand_rel.as_posix(),
                    "cer": 0.0,
                    "duration_s": round(dur_s, 3),
                    "compute_s": round(compute_s, 3),
                    "rtf_x": rtf,
                }
            )
            print(f"  {sid} seed={seed}: {dur_s:.2f}s audio in {compute_s:.2f}s ({rtf:.1f}x RT)")

        chosen = candidates[0]
        shutil.copy2(out_dir / chosen["file"], takes_dir / f"{sid}.wav")

        report_segments.append(
            {
                "id": sid,
                "text": seg["text"],
                "gold": seg.get("gold", ""),
                "accept": seg.get("accept", []),
                "chosen_seed": chosen["seed"],
                "candidates": candidates,
            }
        )

    report = {
        "engine": "phonon-40m-ar",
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
    parser.add_argument("--quant", default="q8_0", choices=["q8_0", "f32", "q4k"], help="Model quantization (default: q8_0, 74.6 MB)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "metal"], help="Inference backend (default: cpu)")
    parser.add_argument("--seeds", default="101", help="Comma-separated seeds (default: 101)")
    parser.add_argument("--duration-delta", type=float, default=None, help="Optional speaking rate offset (keep within ±0.12)")
    parser.add_argument("--only", default=None, help="Comma-separated segment IDs to (re)generate (e.g. s2,s4)")
    parser.add_argument("--append", action="store_true", help="Append new seeds onto existing candidates in report.json")
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("engine") != "phonon-40m-ar":
        print(
            f"[WARN] plan.json has engine='{plan.get('engine')}'. Recommended: prepare_script.py --engine phonon.",
            file=sys.stderr,
        )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    only_ids = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    voice_name = args.voice or plan.get("phonon_voice") or "default"
    model_id = plan.get("model_id", MODEL_ID)

    print(f"Phonon local synthesis: model={model_id} voice={voice_name} quant={args.quant} device={args.device} seeds={seeds}")
    report = run_synthesis(
        plan=plan,
        out_dir=args.out_dir,
        tts_factory=lambda: build_tts_engine(model_id, args.device, args.quant, voice_name),
        seeds=seeds,
        only_ids=only_ids,
        append=args.append,
        voice_override=args.voice,
        duration_delta_override=args.duration_delta,
    )
    print(f"Done ({len(report['segments'])} segments) -> {args.out_dir / 'takes'} & {args.out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
