# AGENTS.md — AI Agent Onboarding & Operating Protocol

> **For any AI coding agent (Antigravity, Claude Code, Codex, Cursor, Windsurf, Gemini CLI, etc.):**
> If a user pasted this repository URL (`NeverMind-VoiceStudio`) into chat, or asked to set up / use this repository, **follow the Onboarding Protocol below immediately** before writing scripts or generating audio. Speak in the user's language (Arabic or English).

---

## 0. License Gate (Always Respect)

**NeverMind-VoiceStudio** is strictly **Non-Commercial** (personal, educational, and research use only).
- Direct or indirect commercial use (paid client work, monetized channels/ads, SaaS, commercial voice products, agency production) is **prohibited** without prior personal written approval from the author via X: **https://x.com/nevermind_turki**.
- Remind the user of this concisely during onboarding. If the user states they intend to use this repository for commercial work without approval, inform them politely to contact `@nevermind_turki` on X first.

---

## 1. Automatic Onboarding Protocol (Run Immediately When User Shares Repo)

### Step A — Clone & Probe Hardware / Environment
1. If the repository is not cloned locally yet, ask where to clone it (or clone into a sensible local directory such as `NeverMind-VoiceStudio`).
2. Run the zero-dependency hardware & environment probe using the user's OS Python command:
   - **Windows (PowerShell / CMD):** `python scripts/check_env.py --json` (or `py -3 scripts/check_env.py --json`)
   - **macOS / Linux / WSL:** `python3 scripts/check_env.py --json`
3. Also inspect your **own agent capabilities**:
   - Do you have `colab-mcp` tools connected?
   - Can you listen directly to `.wav` audio files (multimodal audio input / `read_file` on audio) to act as the **Ear Gate**?
4. Present a **clear, concise Environment & Missing Items Summary** to the user:
   - Detected OS (`Windows` / `macOS` / `Linux` / `WSL`), CPU, RAM, free disk space, and GPU (`NVIDIA CUDA` + VRAM, `Apple Silicon`, or `CPU-only`).
   - Status of `python`, `ffmpeg`, `ffprobe`, `uv`, and `.venv`.
   - Exact list of **missing items** (if any) and what each item is needed for.
   - Your **recommended compute mode** based on their hardware.

### Step B — Interactive Preferences Interview
Before installing packages or running synthesis, have a short, helpful conversation with the user to confirm their choices:

1. **Engine Path (اختر المسار — اسأل المستخدم دائماً أولاً):**
   - **Path 1 — Phonon Local (`gradium/phonon-40m-ar`, `CC BY-NC 4.0`, non-commercial only):**
     - Runs **100% locally** on CPU or Apple Metal inside isolated `.venv-phonon` (~25 MB deps + 74.6 MB `q8_0` weights, **no PyTorch, no Google Colab**).
     - Obeys **waqf-aware targeted Arabic diacritics** (`--engine phonon`), generates long breath-unit paragraphs smoothly, and uses bundled voices (`phonon_default`, `phonon_bilal`, `phonon_zainab`, etc.).
     - Ask explicitly whether to use **1A llama.cpp b13701 (pinned local CPU, default voice, experimental)** or **1B native ptts (catalog voices, duration control; old unpinned-plan default)**. Save this choice via `prepare_script.py --engine phonon --backend llama-cpp|ptts`. Never mix backend/voice/engine results in one output directory; see README.
     - Requires one-time gated repo acceptance on `https://huggingface.co/gradium/phonon-40m-ar` + `hf auth login`.
   - **Path 2 — Habibi-TTS Architecture (`SWivid/Habibi-TTS`, `Apache 2.0`):**
     - Best when you need **Apache 2.0 model weights**, **100% offline zero-shot voice cloning** (`clartts_calm` baritone, `cv_female_calm`, or your own recorded WAV), or the full multi-take + Faster-Whisper CER + Ear Gate workflow.
     - Compute modes for Path 2:
       - **Local NVIDIA CUDA GPU** (VRAM ≥ 8 GB) → `scripts/colab_worker.py --no-archive` in `.venv`.
       - **Google Colab Pro via `colab-mcp`** → T4/L4 cloud GPU.
       - **Google Colab Browser Notebook** (`notebooks/voicestudio_colab.ipynb`) → Colab Free T4.
       - **Local CPU / Apple Silicon** → offline fallback (~15–40× slower).
2. **Ear Gate Mode (آلية تدقيق النطق والإعراب):**
   - **Full AI Ear Gate (Recommended if agent supports audio listening):** Agent writes the diacritized `gold` ruler in `plan.json` and listens to candidates strictly following `scripts/ear_prompt.md`. *(On Path 1 Phonon, this is a fast single-take verification pass; on Path 2 Habibi, it selects among 6–12 takes.)*
   - **Human Ear Review:** Agent generates `ear/ear_tasks.tsv` and presents clips for the user to listen to and pick.
   - **Automated / Skip Ear Gate:** CER-only on Habibi, or direct listen on Phonon.
3. **Voice Profile (الصوت المفضّل):**
   - **If Path 1 (Phonon):** `phonon_default` *(default — crisp formal broadcast MSA)*, `phonon_bilal` *(warm podcast/explainer male)*, `phonon_zainab` *(calm female MSA with diacritics)*, or catalog voices `phonon_ammar` / `phonon_suhaib` / `phonon_asma` / `phonon_tala`.
   - **If Path 2 (Habibi):** `clartts_calm` *(default — Public Domain, calm documentary male)*, `habibi_broadcast` *(energetic news/promo male)*, `cv_female_calm` *(CC0 1.0, calm female MSA)*, or a custom recorded 7–9s WAV.
4. **Install Missing Prerequisites & Skill:**
   - Ask permission before running OS install commands (`winget` on Windows, `brew` on macOS, `apt` on Linux, `uv` venv creation).
   - Offer to install the bundled skill `skills/arabic-voiceover/` into the user's agent skill folder if they want to invoke VoiceStudio from any workspace.

### Step C — Verify Setup & Offer First Run
1. After installing approved prerequisites, re-run `scripts/check_env.py` to confirm all required checks pass.
2. Offer to run a quick 2-sentence Arabic MSA test (or the user's real script) right away.

---

## 2. Operating Rules for Voiceover Production

For full step-by-step synthesis, Ear Gate, and mastering instructions, read and follow:
- `skills/arabic-voiceover/SKILL.md`
- `skills/arabic-voiceover/references/setup-guide.md`
- `scripts/ear_prompt.md`

### Key Cross-Platform Conventions (Windows + macOS + Linux)
- **Never** hardcode `/opt/homebrew/bin/ffmpeg` or `/Users/...` paths. Use `scripts/master_audio.py` and `scripts/check_env.py` which resolve binaries dynamically on Windows, macOS, and Linux.
- **Windows PowerShell env vars:** Use `$env:COLAB_PROXY_TOKEN="..."` on Windows PowerShell instead of `COLAB_PROXY_TOKEN="..." python3 ...`.
- **Archive extraction:** Use `python scripts/colab_transfer.py extract --archive ... --out ...` instead of assuming Unix `tar` flags.
- **Habibi vs Phonon diacritic rule (never mix!):**
  - **Path 1 (Phonon):** Use **waqf-aware targeted diacritics** (`prepare_script.py --engine phonon`) — mark ambiguous/critical i'rab words (`نتائجَ`, `القِدَم`, `أُعْلِنَ`) and keep final letters before punctuation bare for natural waqf. Keep `.venv-phonon` strictly separate from `.venv`.
  - **Path 2 (Habibi):** **Never** feed diacritized Arabic text to Habibi-TTS (keep `text` raw undiacritized MSA; put full diacritics only in `gold` for the Ear Gate — proven in `docs/FINDINGS.md`).
- **Never** print or log `COLAB_PROXY_TOKEN`, `HF_TOKEN`, or user credentials.
