# NeverMind-VoiceStudio — Cross-Platform Setup & Troubleshooting Guide

This guide covers setting up **NeverMind-VoiceStudio** on **Windows**, **macOS**, and **Linux** across all supported compute modes.

---

## 1. Prerequisites by Operating System

Always start by running:
```bash
python scripts/check_env.py
# or on macOS / Linux:
python3 scripts/check_env.py
```

### Windows 10 / 11 (PowerShell)
1. **Python 3.12:** `winget install Python.Python.3.12`
2. **FFmpeg (includes `ffprobe`):** `winget install Gyan.FFmpeg` *(restart terminal after installing so PATH refreshes)*
3. **uv (recommended for local synthesis):**
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
4. **UTF-8 Terminal Tip:** All VoiceStudio Python scripts auto-configure UTF-8 output, and PowerShell 7+ displays Arabic cleanly.

### macOS (Apple Silicon & Intel)
1. **FFmpeg:** `brew install ffmpeg`
2. **uv:** `curl -LsSf https://astral.sh/uv/install.sh | sh`
3. **Python 3.12 (if needed):** `brew install python@3.12`

### Linux (Ubuntu / Debian / WSL2)
1. **FFmpeg & Python:**
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg python3 python3-venv git
   ```
2. **uv:** `curl -LsSf https://astral.sh/uv/install.sh | sh`

---

## 2. Engine Path Setup

### Path 1: Phonon Local (`gradium/phonon-40m-ar`, `CC BY-NC 4.0` — Fast Local CPU / Apple Metal)

Creates a tiny isolated `.venv-phonon` (~25 MB deps, **no PyTorch**, never conflicts with Habibi's `.venv`):

#### macOS / Linux
```bash
uv venv .venv-phonon --python 3.12
uv pip install --python .venv-phonon/bin/python ptts huggingface-hub soundfile numpy
```

#### Windows (PowerShell)
```powershell
uv venv .venv-phonon --python 3.12
uv pip install --python .venv-phonon\Scripts\python.exe ptts huggingface-hub soundfile numpy
```

**One-time Hugging Face Gated Model Access (automatic approval):**
1. Visit https://huggingface.co/gradium/phonon-40m-ar and click **Agree and access repository**.
2. Authenticate locally:
   ```bash
   hf auth login
   ```
3. Verify readiness: `python3 scripts/check_env.py` should show `Path 1 — Phonon Local : READY`.

---

## 3. Path 2 — Habibi-TTS Compute Mode Setup

### Mode A: Local NVIDIA CUDA GPU (Windows / Linux — Recommended if ≥ 8 GB VRAM)

Creates an isolated `.venv` inside the repository folder with pinned PyTorch CUDA 12.8:

#### Windows (PowerShell)
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe habibi-tts faster-whisper jiwer soundfile
```
*(Note: If `torchaudio` requires `torchcodec` on your setup and Windows wheel installation fails, verify `soundfile` is installed and set `TORCHAUDIO_USE_BACKEND_DISPATCHER=1`, or test with `uv pip install --python .venv\Scripts\python.exe torchcodec`.)*

#### Linux / WSL2
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python habibi-tts torchcodec faster-whisper jiwer soundfile
```

Verify CUDA:
```bash
.venv/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

---

### Mode B: Hosted Google Colab via `colab-mcp`

1. Connect the official Google Colab MCP server (`https://colaboratory.googleapis.com/mcp`) in your agent's MCP configuration using your own Google account.
2. Run this isolated setup cell on the Colab GPU runtime (`/tmp/habibi_venv`). Colab's base image ships bleeding-edge PyTorch (`cu130`) that conflicts with PyPI `torchaudio`, so `/tmp/habibi_venv` avoids ABI mismatches:

```python
import os, subprocess

if not os.path.exists("/tmp/habibi_venv/bin/python"):
    subprocess.run("pip install -q uv", shell=True, check=True)
    subprocess.run("uv venv /tmp/habibi_venv --python 3.12", shell=True, check=True)
    subprocess.run(
        "uv pip install --python /tmp/habibi_venv/bin/python "
        "torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 "
        "--index-url https://download.pytorch.org/whl/cu128",
        shell=True,
        check=True,
    )
    subprocess.run(
        "uv pip install --python /tmp/habibi_venv/bin/python "
        "habibi-tts torchcodec faster-whisper jiwer soundfile",
        shell=True,
        check=True,
    )
    print("Installed /tmp/habibi_venv successfully.")
else:
    print("Reusing existing /tmp/habibi_venv.")
```

*(First-time install on a fresh runtime takes ~90 seconds; subsequent runs on a reused runtime take <1 second.)*

**Transferring files securely (PowerShell vs Bash):**
- **macOS / Linux:**
  ```bash
  COLAB_PROXY_TOKEN="<token>" python3 scripts/colab_transfer.py upload \
    --url "<runtime_url>" --local projects/<slug>/plan.json --remote content/voicestudio/plan.json
  ```
- **Windows (PowerShell):**
  ```powershell
  $env:COLAB_PROXY_TOKEN="<token>"
  python scripts/colab_transfer.py upload --url "<runtime_url>" --local projects/<slug>/plan.json --remote content/voicestudio/plan.json
  ```

---

### Mode C: Google Colab Browser Notebook (Free or Pro — No MCP Required)

1. Open [notebooks/voicestudio_colab.ipynb](../../../notebooks/voicestudio_colab.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or L4).
3. Run cells 1–4, upload your local `plan.json`, and download `report.json` + `takes.tar.gz` into `projects/<slug>/`.
4. Extract locally:
   ```bash
   python scripts/colab_transfer.py extract --archive projects/<slug>/takes.tar.gz --out projects/<slug>
   ```

---

### Mode D: Local CPU / Apple Silicon Mac (Slow Fallback)

If you have no NVIDIA GPU and prefer staying 100% offline:
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0
uv pip install --python .venv/bin/python habibi-tts faster-whisper jiwer soundfile
```
Run `scripts/colab_worker.py` with `--no-archive` (and optionally `--device mps` on Apple Silicon; Faster-Whisper automatically runs on CPU `int8`). Expect significantly slower generation than CUDA GPUs — start with 2–3 seeds (`--seeds 101,202,303`) for quick tests.

---

## 3. Known Pitfalls & Exact Fixes

| Issue | Root Cause | Fix |
| :--- | :--- | :--- |
| `create_runtime` fails with `Precondition check failed` | Passing custom `runtimeId` | Omit `runtimeId` so Colab auto-generates `runtimes/r-...` |
| `create_runtime` fails across all GPUs despite compute units | Creating & deleting runtimes rapidly triggers ~10–15 min cooldown | Reuse one runtime per session (`list_runtimes` first); use `delete_session` between jobs |
| `OSError: undefined symbol: torch_library_impl` | Colab default `torch cu130` vs PyPI `torchaudio` | Always run inside isolated Python 3.12 venv with pinned `torch==2.8.0` + `cu128` |
| `matplotlib_inline.backend_inline` import error | Jupyter sets `MPLBACKEND` globally | Pass `MPLBACKEND=Agg` to subprocess env |
| `faster-whisper`: `TypeError: open() got an unexpected keyword argument 'metadata_errors'` | PyAV version mismatch | `colab_worker.py` loads via `soundfile` + resamples via `torchaudio` in memory |
| Hard-clipped crackle on loud syllables | Habibi/Vocos overshoots full scale before PCM_16 write | `colab_worker.py` applies fixed `-6 dB` headroom; `master_audio.py` verifies flat-top runs |
| Audible guttural artifacts or dropped words | Diacritics, `؛`, `—`, or long segments (>15 words) | Always run `prepare_script.py` first and keep input `text` 100% raw undiacritized MSA |

---

## 4. Adding Your Own Voice (or Another Consented Voice)

1. Record **7–9 seconds** of calm, clear MSA in a quiet room (minimal echo, no music, natural pace).
2. Normalize to 24kHz mono 16-bit PCM WAV using FFmpeg:
   ```bash
   ffmpeg -y -i raw_recording.m4a \
     -af "highpass=f=75,loudnorm=I=-18:TP=-1.5:LRA=9" \
     -ar 24000 -ac 1 -c:a pcm_s16le \
     references/my_voice.wav
   ```
3. Save the **exact raw undiacritized MSA transcript** of what was spoken into `references/my_voice.txt`.
4. Add a new entry in `voices.json` pointing to `references/my_voice.wav` and `references/my_voice.txt` (`neural_speed: 0.88`, `sentence_pause_ms: 680`, `clause_pause_ms: 320`, `max_words: 15`).
5. Run a 2-sentence test script and audit by ear before using it on full projects.

### Optional llama.cpp Arabic sentence splitting

Use the pinned b13701 experimental backend documented in the repository README. Keep local binaries and converted gated model assets under the ignored `.local/phonon-llama-b13701/` folder. No new global tool installation or implicit model download. Use the default voice, CPU, duration_delta=0; keep ptts as fallback.
