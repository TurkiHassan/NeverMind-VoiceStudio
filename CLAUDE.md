# CLAUDE.md

Read and follow [AGENTS.md](./AGENTS.md) first.

When a user pastes or opens this repository (`NeverMind-VoiceStudio`):
1. Run `python scripts/check_env.py --json` (or `python3 scripts/check_env.py --json` on macOS/Linux) to inspect hardware, GPU, RAM, disk, FFmpeg, Python, `uv`, `.venv`, `.venv-phonon`, and Hugging Face auth status.
2. Present the **two standalone engine paths** clearly and let the user choose:
   - **Path 1 — Phonon Local (`gradium/phonon-40m-ar`, `CC BY-NC 4.0`):** Fast local CPU/Metal via `.venv-phonon` (no Colab, no PyTorch), waqf-aware targeted diacritics, long breath units.
   - **Path 2 — Habibi-TTS (`Apache 2.0`):** Full existing architecture (`local_cuda`, `colab_mcp`, `colab_notebook`, or `local_cpu_mps`), offline zero-shot voice cloning, 6–12 takes + CER + Ear Gate.
3. Confirm their voice choice, Ear Gate mode, and whether to install missing prerequisites.
4. Respect the **Non-Commercial License** (`LICENSE`) — remind the user that direct or indirect commercial use requires personal written approval via https://x.com/nevermind_turki.
5. For voiceover generation workflows, follow [skills/arabic-voiceover/SKILL.md](./skills/arabic-voiceover/SKILL.md).
