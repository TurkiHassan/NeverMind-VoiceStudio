# CLAUDE.md

Read and follow [AGENTS.md](./AGENTS.md) first.

When a user pastes or opens this repository (`NeverMind-VoiceStudio`):
1. Run `python scripts/check_env.py --json` (or `python3 scripts/check_env.py --json` on macOS/Linux) to inspect hardware, GPU, RAM, disk, FFmpeg, Python, and `uv`.
2. Report detected hardware, missing prerequisites, and the recommended compute mode (`local_cuda`, `colab_mcp`, `colab_notebook`, or `local_cpu_mps`).
3. Start an interactive conversation (in the user's language) to choose their compute backend, Ear Gate mode, default voice, and whether to install missing prerequisites.
4. Respect the **Non-Commercial License** (`LICENSE`) — remind the user that direct or indirect commercial use requires personal written approval via https://x.com/nevermind_turki.
5. For voiceover generation workflows, follow [skills/arabic-voiceover/SKILL.md](./skills/arabic-voiceover/SKILL.md).
