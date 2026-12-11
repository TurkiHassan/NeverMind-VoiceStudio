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

1. **Compute Mode (بيئة التشغيل):**
   - **Local NVIDIA CUDA GPU** — *Best & fastest if NVIDIA GPU with ≥ 8 GB VRAM is detected (very common on Windows/Linux PCs).* Runs `scripts/colab_worker.py --no-archive` directly in a local `.venv`.
   - **Google Colab Pro via `colab-mcp`** — *Best if no local NVIDIA GPU and `colab-mcp` is connected.* Zero browser tabs, T4/L4 cloud GPU.
   - **Google Colab Browser Notebook (`notebooks/voicestudio_colab.ipynb`)** — *Best if no local NVIDIA GPU and no `colab-mcp` (works on Colab Free T4).*
   - **Local CPU / Apple Silicon** — *Offline fallback; works without GPU but is ~15–40× slower.*
2. **Ear Gate Mode (آلية تدقيق النطق والإعراب):**
   - **Full AI Ear Gate (Recommended if agent supports audio listening):** Agent writes the diacritized `gold` ruler in `plan.json` and listens to candidates strictly following `scripts/ear_prompt.md`.
   - **Human Ear Review:** Agent generates `ear/ear_tasks.tsv` and presents top CER-passing takes for the user to listen to and pick.
   - **Whisper CER-Only (Fastest):** Automated transcription filter only (note: Whisper ignores Arabic harakat/i'rab).
3. **Voice Profile (الصوت المفضّل):**
   - `clartts_calm` *(default — Public Domain, calm documentary male)*
   - `habibi_broadcast` *(energetic news/promo male)*
   - `cv_female_calm` *(CC0 1.0, calm female MSA)*
   - **Custom Voice:** Guide the user to record 7–9 seconds of clean MSA and normalize it with FFmpeg into `references/<voice_id>.wav` + `.txt` (see `skills/arabic-voiceover/references/setup-guide.md`).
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
- **Never** feed diacritized Arabic text to Habibi-TTS (keep `text` raw undiacritized MSA; put full diacritics only in `gold` for the Ear Gate — proven in `docs/FINDINGS.md`).
- **Never** print or log `COLAB_PROXY_TOKEN` or user credentials.
