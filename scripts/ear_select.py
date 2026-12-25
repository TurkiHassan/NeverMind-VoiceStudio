#!/usr/bin/env python3
"""Ear gate for VoiceStudio: choose each segment's take by the Gemini "ear", not by CER alone.

Policy proven in experiments e02-e04 (see docs/FINDINGS.md):
  1. Round 1: 6 seeds per segment. The ear judges candidates that pass the CER gate.
  2. Segments with no ear-passed take -> round 2: 6 more seeds (--only ... --append).
  3. Still no pass after 12 takes -> reword the segment to avoid the hard word (user approves),
     then generate again. More seeds do not fix these words (e04: «القِدَم» 0/36).

  python3 scripts/ear_select.py tasks  --project projects/<slug>   # -> ear/ear_tasks.tsv for the ear
  python3 scripts/ear_select.py select --project projects/<slug>   # -> takes/sX.wav + ear/ear_selection.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROUND2_SEEDS = "707,808,909,1010,1111,1212"
MAX_TAKES = 12


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def take_id(seg: dict, seed: int) -> str:
    """Includes a hash of the text, so a reworded segment's takes are never mistaken for old judged ones."""
    h = hashlib.md5(seg["text"].encode("utf-8")).hexdigest()[:6]
    return f"{seg['id']}_{h}__s{seed}"


def qualifies(candidate: dict, engine: str, gate: float) -> bool:
    # Only Phonon permits an explicitly unmeasured candidate to reach human/AI ear review.
    if candidate.get("cer") is None:
        return engine == "phonon-40m-ar" and candidate.get("asr_status") == "not_measured"
    return candidate["cer"] <= gate


def cer_rank(candidate: dict) -> float:
    return candidate["cer"] if candidate.get("cer") is not None else float("inf")


def tasks(project: Path, gate: float) -> None:
    report = load(project / "report.json")
    missing = [s["id"] for s in report["segments"] if not s.get("gold")]
    if missing:
        sys.exit(f"No diacritized ruler (gold) for: {', '.join(missing)}. Write it in plan.json and re-run the worker, "
                 "or add it to report.json segments.")
    (project / "ear").mkdir(exist_ok=True)
    labels = project / "ear" / "ear_labels.json"
    prior = load(labels) if labels.exists() else {}  # later rounds: only new takes go to the ear
    lines = ["segment\ttake_id\tpath\tgold\taccept"]
    for seg in report["segments"]:
        cands = sorted((c for c in seg["candidates"] if qualifies(c, report.get("engine", ""), gate)), key=lambda c: (cer_rank(c), c["seed"]))
        if any(prior.get(take_id(seg, c["seed"]), {}).get("verdict") == "pass" for c in cands):
            continue  # segment already has an ear-passed take
        for c in cands:
            if take_id(seg, c["seed"]) in prior:
                continue
            lines.append(f"{seg['id']}\t{take_id(seg, c['seed'])}\t{c['file']}\t{seg['gold']}\t"
                         f"{'، '.join(seg.get('accept', []))}")
    (project / "ear" / "ear_tasks.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines) - 1} candidates for the ear -> {project / 'ear' / 'ear_tasks.tsv'}")


def select(project: Path, gate: float) -> None:
    report = load(project / "report.json")
    ear = load(project / "ear" / "ear_labels.json")
    out, round2, reword = [], [], []
    for seg in report["segments"]:
        sid = seg["id"]
        cands = seg["candidates"]
        judged = [c for c in cands if take_id(seg, c["seed"]) in ear]
        passing = [c for c in judged if qualifies(c, report.get("engine", ""), gate) and ear[take_id(seg, c["seed"])].get("verdict") == "pass"]
        errs = collections.Counter()
        for c in judged:
            for e in ear[take_id(seg, c["seed"])].get("errors", []):
                errs[f"{e.get('expected', e.get('word', '?'))} ← {e.get('heard', '?')}"] += 1
        entry = {"id": sid, "text": seg["text"], "n_takes": len(cands), "n_judged": len(judged),
                 "n_pass": len(passing), "top_errors": errs.most_common(3)}
        if passing:
            best = min(passing, key=lambda c: (len(ear[take_id(seg, c["seed"])].get("unclear", [])), cer_rank(c), c["seed"]))
            shutil.copy(project / best["file"], project / "takes" / f"{sid}.wav")
            entry.update(status="pass", chosen_seed=best["seed"])
        elif len(cands) < MAX_TAKES:
            entry.update(status="round2", chosen_seed=seg.get("chosen_seed"))
            round2.append(sid)
        else:
            entry.update(status="reword", chosen_seed=seg.get("chosen_seed"))
            reword.append(sid)
        out.append(entry)
    (project / "ear" / "ear_selection.json").write_text(
        json.dumps({"segments": out, "round2": round2, "reword": reword}, ensure_ascii=False, indent=2), encoding="utf-8")

    n_pass = sum(e["status"] == "pass" for e in out)
    print(f"ear passed {n_pass}/{len(out)} segments; chosen takes copied to takes/sX.wav")
    if round2:
        worker = ("phonon_worker.py --backend " + report.get("backend", "ptts")) if report.get("engine") == "phonon-40m-ar" else "colab_worker.py"
        print(f"ROUND 2 (no pass): run {worker} --only {','.join(round2)} "
              f"--append --seeds {ROUND2_SEEDS}, then tasks + ear + select again.")
    for e in out:
        if e["status"] == "reword":
            print(f"REWORD {e['id']} (0/{e['n_takes']} passed): {e['text']}")
            for err, n in e["top_errors"]:
                print(f"    {n}× {err}")
    if reword:
        print("Propose a rewording that avoids the failing word, get the user's approval, update plan.json "
              "(text + gold), and re-run those segments with the round-1 seeds (no --append).")
    if not round2 and not reword:
        print("All segments passed the ear. Next: master_audio.py.")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tasks", "select"])
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--cer-gate", type=float, default=0.04)
    a = ap.parse_args()
    (tasks if a.cmd == "tasks" else select)(a.project.resolve(), a.cer_gate)


if __name__ == "__main__":
    main()
