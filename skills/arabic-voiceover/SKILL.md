---
name: arabic-voiceover
description: >-
  Generate studio-grade Modern Standard Arabic (MSA / فصحى) voiceovers using
  NeverMind-VoiceStudio with TWO standalone paths: Path 1 — Gradium Phonon 40M Arabic
  (CC BY-NC 4.0, fast local CPU/Metal via .venv-phonon, waqf-aware targeted diacritics, no Colab)
  or Path 2 — Habibi-TTS Specialized MSA (Apache 2.0, offline voice cloning, 6-12 takes,
  Faster-Whisper CER + AI Ear Gate), plus shared local FFmpeg mastering (48kHz WAV, MP3, SRT, timeline.json).
---

# NeverMind-VoiceStudio — Arabic MSA Voiceover Pipeline (Dual-Engine)

Always ask the user upfront which **standalone engine path** they want for the project:

- **Path 1 — Phonon Local (`gradium/phonon-40m-ar`, `CC BY-NC 4.0`):** 100% local on CPU/Metal via `.venv-phonon` (74.6 MB `q8_0`, no PyTorch, no Colab), obeys **waqf-aware targeted diacritics**, reads full paragraphs naturally, fast single-take Ear Gate verification.
- **Path 2 — Habibi-TTS Architecture (`Apache 2.0`):** Offline zero-shot voice cloning (`clartts_calm` baritone, `cv_female_calm`, custom WAVs), 6–12 takes + Faster-Whisper CER + Ear Gate.

Works cross-platform on **Windows**, **macOS**, and **Linux**. Both paths share `scripts/master_audio.py` and `scripts/ear_select.py`.

> **License Note:** NeverMind-VoiceStudio is for **non-commercial** personal, educational, and research use only. Any direct or indirect commercial use requires prior written permission via [x.com/nevermind_turki](https://x.com/nevermind_turki).

---

## First-Time Setup / Environment Check

Before running the first job in a new environment, run:

```bash
# macOS / Linux
python3 scripts/check_env.py --json

# Windows (PowerShell)
python scripts/check_env.py --json
```

See [references/setup-guide.md](./references/setup-guide.md) for OS-specific installation (`Windows`, `macOS`, `Linux`), local CUDA venv setup, `colab-mcp` setup, browser Colab Notebook instructions, and adding custom voices.

---

## Path 1 — Phonon Local Workflow (`--engine phonon`)

Use this path when the user selects **Phonon** (fast local CPU/Metal, non-commercial `CC BY-NC 4.0`).

### Optional tested llama.cpp backend (research only)

For the Arabic question-mark fix, use `scripts/phonon_worker.py --backend llama-cpp`
with the pinned b13701 runtime and locally converted assets described in the
repo README. This is an experimental alternative to ptts, not the default.
Use CPU, `phonon_default`, and duration_delta=0. Use `prepare_script.py --engine phonon --backend llama-cpp` (1A) or `--backend ptts` (1B) to pin the explicit backend; Habibi (2) uses `--engine habibi` and `colab_worker.py` instead. Use a new project directory
for each backend. Optional `--whisper-model` gives real local CER/WER;
without it the scores are unmeasured, never zero by assumption.
Listen to each take before mastering. Do not upload the gated weights.

### Phonon Rules
1. **Waqf-aware targeted diacritics:** Put diacritics on ambiguous/critical words (`نتائجَ`, `مساجدَ`, `أُعْلِنَ`, `القِدَم`, `كلَّ جمعةٍ`, `أداةً يوميةً`). Leave normal words bare (dense full diacritics on every letter can occasionally confuse tanween endings). `prepare_script.py --engine phonon` automatically strips harakat from the final letter before `.` `،` `؟` `!` for natural Arabic waqf.
2. **Breath-unit paragraphs:** Do NOT chop into 8–15 word fragments — Phonon handles full multi-sentence paragraphs (~45–60 words) smoothly in one shot.
3. **Keep `duration_delta` at `0.0`** (or within `±0.08`; values ≥ `0.15` can introduce slight breath artifacts).
4. **Voice profiles (`voices.json`):** `phonon_default` *(recommended formal broadcast MSA)*, `phonon_bilal` *(warm explainer male)*, `phonon_zainab` *(calm female MSA with diacritics)*, plus `phonon_ammar`, `phonon_suhaib`, `phonon_asma`, `phonon_tala`.

### Phonon Steps (4 Fast Steps)
1. **Prepare plan:**
   ```bash
   python3 scripts/prepare_script.py --engine phonon projects/<slug>/script.txt -o projects/<slug>/plan.json --voice phonon_default
   ```
   Fill `gold` (full diacritized ruler) in `plan.json` for Ear Gate auditing.
2. **Synthesize locally (no Colab, ~12× RT on Apple M1):**
   ```bash
   # macOS / Linux
   .venv-phonon/bin/python scripts/phonon_worker.py --plan projects/<slug>/plan.json --out-dir projects/<slug>

   # Windows (PowerShell)
   .venv-phonon\Scripts\python.exe scripts/phonon_worker.py --plan projects/<slug>/plan.json --out-dir projects/<slug>
   ```
3. **Fast Ear Gate audit:** Listen directly to `projects/<slug>/takes/sX.wav` (or run `ear_select.py tasks` → judge → `select`). If any rare vowel slip appears, add/adjust one diacritic on that word in `plan.json` and re-run `phonon_worker.py --only sX` (~0.5s!).
4. **Master locally:**
   ```bash
   python3 scripts/master_audio.py --plan projects/<slug>/plan.json --takes-dir projects/<slug>/takes --out-dir projects/<slug>/master --warm
   ```
   *(Automatically applies gentle `-58dB` edge trimming for Phonon; `--warm` adds subtle broadcast low-mid warmth.)*

---

## Path 2 — Habibi-TTS Architecture (`--engine habibi`)

## Hard Rules (Empirically Verified — see `docs/FINDINGS.md`)

1. **Raw undiacritized MSA text ONLY for TTS.** Never apply full or partial Arabic diacritics (تشكيل) to the synthesis `text` — Habibi Specialized MSA breaks on diacritized text (e01: 118% WER). Put full diacritics ONLY in the `gold` field used by the Ear Gate.
2. **Punctuation hygiene.** Strip Arabic semicolon `؛`, ASCII `;`, and em/en dashes `—`/`–` (they cause audible guttural artifacts). Keep only `،`, `.`, `؟`, `!`.
3. **Spell out numbers, years, percentages, and Latin acronyms in Arabic words** (e.g., `2026` → `ألفين وستة وعشرين`, `AI` → `الذكاء الاصطناعي`, `15%` → `خمسة عشر بالمئة`) before synthesis.
4. **Short sentence chunking.** Keep segments to **8–15 words** (`<= 12` words for faster voices like `habibi_broadcast`). Long segments cause dropped opening/ending words.
5. **Consent & Voice Ethics.** Never clone real living narrators or copyrighted audio without explicit written consent.
6. **Colab Runtime Reuse (if using `colab-mcp`).** Always call `list_runtimes` first and reuse an active GPU runtime across the session. Creating & deleting runtimes repeatedly triggers a Colab cooldown. Omit custom `runtimeId` when calling `create_runtime`. Never print `COLAB_PROXY_TOKEN` or `connectionInfo.token` in logs.
7. **Never deliver without auditing.** Always verify the mastered `.wav` via audio listening (or guide the user to listen if your agent lacks audio input) before final delivery.

---

## Voice Profiles (`voices.json`)

Match the user's Arabic or English style description automatically:

| Voice ID | When to Select (User Description) | Reference License | Default Settings |
| :--- | :--- | :--- | :--- |
| `clartts_calm` *(default)* | «هادئ»، «وثائقي»، «عميق»، «رزين»، «تعليمي»، «شرح»، «قصصي» / calm, documentary, warm | Public Domain (LibriVox / ClArTTS) | `speed=0.88`, `pause=680ms / 320ms`, `max_words=15` |
| `habibi_broadcast` | «إعلامي»، «حيوي»، «حماسي»، «برومو»، «نشرة»، «مذيع» / broadcast, energetic, promo | SWivid/Habibi-TTS sample | `speed=0.78`, `pause=650ms / 300ms`, `max_words=12` |
| `cv_female_calm` | «نسائي»، «أنثوي»، «هادئ»، «ناعم» / female, soft, calm | CC0 1.0 (Common Voice 17.0) | `speed=0.88`, `pause=650ms / 300ms`, `max_words=14` |

**Pacing Overrides:**
- Slower / documentary («أهدأ / أبطأ») → lower `speed` by `-0.05` (or pass `--atempo 0.92` locally) and increase `sentence_pause_ms` to `800`.
- Faster / promo («أسرع / إيقاع برومو») → raise `speed` by `+0.05` and shorten `sentence_pause_ms` to `500`.

To add the user's own recorded voice, see [references/setup-guide.md](./references/setup-guide.md).

---

## End-to-End Workflow (5 Steps + Ear Gate)

Create a clean per-project folder inside the repo: `projects/<slug>/` (gitignored automatically).

### Step 1: Prepare & Review the Script (`plan.json`)

Write the raw Arabic MSA script to `projects/<slug>/script.txt`, then run:

```bash
# macOS / Linux
python3 scripts/prepare_script.py projects/<slug>/script.txt -o projects/<slug>/plan.json --voice clartts_calm

# Windows (PowerShell)
python scripts/prepare_script.py projects/<slug>/script.txt -o projects/<slug>/plan.json --voice clartts_calm
```

Inspect printed warnings and `plan.json`:
- Rewrite any flagged digits, Latin acronyms, or ambiguous homographs directly in `plan.json`.
- **Write the fully diacritized ruler (`gold`)** for every segment (used ONLY by the Ear Gate, never sent to Habibi-TTS). Add any valid alternative readings to `accept` (e.g. `["جُمْعَةٍ"]`). Confirm debatable case endings with the user before rendering.

---

### Step 2: Synthesize 6 Takes per Segment + Faster-Whisper CER QA

Choose the path matching the user's compute mode:

#### Path A — Local NVIDIA CUDA GPU (Windows / Linux) or Local CPU/MPS
Run `scripts/colab_worker.py` directly inside the repo's `.venv`:

```bash
# Windows (PowerShell)
.venv\Scripts\python.exe scripts/colab_worker.py `
  --plan projects/<slug>/plan.json `
  --ref-audio references/clartts_msa_1.wav `
  --ref-text references/clartts_msa_1.txt `
  --out-dir projects/<slug> `
  --seeds 101,202,303,404,505,606 `
  --cer-threshold 0.04 `
  --no-archive

# macOS / Linux
.venv/bin/python scripts/colab_worker.py \
  --plan projects/<slug>/plan.json \
  --ref-audio references/clartts_msa_1.wav \
  --ref-text references/clartts_msa_1.txt \
  --out-dir projects/<slug> \
  --seeds 101,202,303,404,505,606 \
  --cer-threshold 0.04 \
  --no-archive
```

*(For Apple Silicon experimental MPS TTS + CPU Whisper, add `--device mps`.)*

#### Path B — Google Colab via `colab-mcp`
1. Call `list_runtimes` → reuse active GPU runtime if present; otherwise call `create_runtime` (`runtimeSpec: "gpu_t4"` or `"gpu_l4"`, omit `runtimeId`).
2. Call `get_runtime` for `connectionInfo.url` and `connectionInfo.token`, then `create_session`.
3. Run the `/tmp/habibi_venv` setup cell from [references/setup-guide.md](./references/setup-guide.md).
4. Upload `scripts/colab_worker.py`, `plan.json`, and the reference `.wav` + `.txt` via `scripts/colab_transfer.py` (passing `COLAB_PROXY_TOKEN` as an env var).
5. Run `colab_worker.py` with `MPLBACKEND=Agg` inside `execute_code` (pass a deterministic `executionId` UUID for long runs).
6. Download `report.json` and `takes.tar.gz` via `scripts/colab_transfer.py`, then extract cross-platform:
   ```bash
   python scripts/colab_transfer.py extract --archive projects/<slug>/takes.tar.gz --out projects/<slug>
   ```

#### Path C — Google Colab Browser Notebook (No MCP Needed)
Guide the user to open `notebooks/voicestudio_colab.ipynb` in Google Colab with **T4 GPU**, upload `projects/<slug>/plan.json`, run all cells, download `report.json` and `takes.tar.gz` into `projects/<slug>/`, and extract with `scripts/colab_transfer.py extract`.

---

### Step 3: Ear Gate (Choose Takes by Correct I'rab)

CER cannot detect Arabic *i'rab* errors. Run the Ear Gate:

1. Generate the ear task sheet:
   ```bash
   python scripts/ear_select.py tasks --project projects/<slug>
   ```
2. **If your agent supports audio listening:** Follow `scripts/ear_prompt.md` strictly (blind listen first, apply the *waqf* rule, write `projects/<slug>/ear/ear_labels.json`, no shell commands during judging).
   **If your agent does NOT support audio listening:** Present the top CER-passing clips in `projects/<slug>/takes/cand/` from `ear/ear_tasks.tsv` so the user can listen and record verdicts (or choose CER-only mode if requested).
3. Select winners and check next action:
   ```bash
   python scripts/ear_select.py select --project projects/<slug>
   ```
   - **ROUND 2** (no pass in 6 takes): Re-run the worker with `--only <ids> --append --seeds 707,808,909,1010,1111,1212`, then repeat `tasks` → ear → `select`.
   - **REWORD** (no pass in 12 takes): Propose a rewording avoiding the failing word (with updated `gold`). After user approval, update `plan.json` and re-run those segments with Round-1 seeds (without `--append`).

---

### Step 4: Local Broadcast Mastering, Subtitles & Timeline

```bash
python scripts/master_audio.py \
  --plan projects/<slug>/plan.json \
  --takes-dir projects/<slug>/takes \
  --out-dir projects/<slug>/master
```

Outputs inside `projects/<slug>/master/`:
- `final_voiceover.wav` — 48kHz, 16-bit PCM mono, `-16 LUFS` (`highpass=f=75, loudnorm=I=-16:TP=-1.5:LRA=11`)
- `final_voiceover.mp3` — 192kbps ready for preview/sharing
- `subtitles.srt` — Exact segment timestamps
- `timeline.json` — Millisecond segment map for video / motion graphics sync

*(Fast pacing tweaks without re-synthesizing: pass `--atempo 0.92` or edit `pause_after_ms` in `plan.json` and re-run `master_audio.py` in ~1 second.)*

---

### Step 5: Final Audit & Delivery

1. Audit `projects/<slug>/master/final_voiceover.wav` by ear (for >2 min audio, audit key segments).
2. Check for clipped consonants, wrong *shaddah*/vowels on proper nouns, or awkward pauses. Fix individual segments with `--only sX` if needed.
3. Deliver paths/links to `final_voiceover.wav`, `final_voiceover.mp3`, `subtitles.srt`, and `timeline.json`, plus duration and Ear Gate summary.
4. If using `colab-mcp`, ask the user if they are done before calling `delete_runtime` to avoid burning idle compute units.
