#!/usr/bin/env python3
"""Zero-dependency hardware & environment probe for NeverMind-VoiceStudio.

Designed to be run first by an AI agent (or user) on Windows, macOS, or Linux
right after cloning the repository. Inspects hardware, GPU, RAM, disk, FFmpeg,
Python, uv, and any local synthesis virtualenv, then reports what is missing
and recommends the best execution mode.

Usage:
  python scripts/check_env.py
  python scripts/check_env.py --json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def detect_os() -> dict:
    system = platform.system()
    machine = platform.machine().lower()
    is_wsl = False
    if system == "Linux":
        try:
            ver = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
            is_wsl = "microsoft" in ver or "wsl" in ver
        except OSError:
            pass
    is_apple_silicon = system == "Darwin" and machine in ("arm64", "aarch64")
    shell_hint = "powershell" if system == "Windows" else "bash/zsh"
    return {
        "system": system,
        "release": platform.release(),
        "machine": machine,
        "is_windows": system == "Windows",
        "is_macos": system == "Darwin",
        "is_linux": system == "Linux",
        "is_wsl": is_wsl,
        "is_apple_silicon": is_apple_silicon,
        "shell_hint": shell_hint,
        "cpu_count": os.cpu_count() or 1,
    }


def get_ram_gb() -> float | None:
    system = platform.system()
    try:
        if system == "Windows":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 1)
        elif system == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
            return round(int(out) / (1024**3), 1)
        elif system == "Linux":
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
    except Exception:
        return None
    return None


def get_free_disk_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024**3), 1)


def find_executable(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    system = platform.system()
    candidates: list[Path] = []
    if system == "Darwin":
        candidates = [Path("/opt/homebrew/bin") / name, Path("/usr/local/bin") / name]
    elif system == "Windows":
        exe = f"{name}.exe"
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        user_profile = Path(os.environ.get("USERPROFILE", ""))
        candidates = [
            local_app / "Microsoft" / "WinGet" / "Links" / exe,
            user_profile / ".local" / "bin" / exe,
            user_profile / ".cargo" / "bin" / exe,
            prog_files / "ffmpeg" / "bin" / exe,
            Path(r"C:\ffmpeg\bin") / exe,
        ]
        if name == "nvidia-smi":
            sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
            candidates.insert(0, sys_root / "System32" / exe)
            candidates.append(prog_files / "NVIDIA Corporation" / "NVSMI" / exe)
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def detect_nvidia_gpus() -> list[dict]:
    smi = find_executable("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    gpus: list[dict] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                vram_gb = round(float(parts[1]) / 1024.0, 1)
            except ValueError:
                vram_gb = None
            gpus.append({"name": parts[0], "vram_gb": vram_gb, "driver": parts[2]})
    return gpus


def check_local_venv() -> dict:
    system = platform.system()
    venv_dir = ROOT / ".venv"
    py = venv_dir / ("Scripts/python.exe" if system == "Windows" else "bin/python")
    if not py.is_file():
        return {"exists": False, "python": None, "packages": {}, "torch_cuda": False, "torch_mps": False}

    probe_code = (
        "import importlib.util, json\n"
        "pkgs = ['torch', 'torchaudio', 'f5_tts', 'faster_whisper', 'jiwer', 'soundfile']\n"
        "found = {p: (importlib.util.find_spec(p) is not None) for p in pkgs}\n"
        "cuda = mps = False\n"
        "if found['torch']:\n"
        "  import torch\n"
        "  cuda = bool(torch.cuda.is_available())\n"
        "  mps = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())\n"
        "print(json.dumps({'packages': found, 'torch_cuda': cuda, 'torch_mps': mps}))\n"
    )
    try:
        out = subprocess.check_output(
            [str(py), "-c", probe_code],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            stderr=subprocess.DEVNULL,
        ).strip()
        info = json.loads(out)
        return {"exists": True, "python": str(py), **info}
    except Exception:
        return {"exists": True, "python": str(py), "packages": {}, "torch_cuda": False, "torch_mps": False}


def check_phonon_venv(root: Path = ROOT) -> dict:
    system = platform.system()
    venv_dir = root / ".venv-phonon"
    py = venv_dir / ("Scripts/python.exe" if system == "Windows" else "bin/python")
    if not py.is_file():
        return {"exists": False, "python": None, "packages": {}, "devices": []}

    probe_code = (
        "import importlib.util, json\n"
        "pkgs = ['ptts', 'huggingface_hub', 'soundfile', 'numpy']\n"
        "found = {p: (importlib.util.find_spec(p) is not None) for p in pkgs}\n"
        "devices = []\n"
        "if found['ptts']:\n"
        "  import ptts\n"
        "  devices = list(ptts.available_devices())\n"
        "print(json.dumps({'packages': found, 'devices': devices}))\n"
    )
    try:
        out = subprocess.check_output(
            [str(py), "-c", probe_code],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            stderr=subprocess.DEVNULL,
        ).strip()
        info = json.loads(out)
        return {"exists": True, "python": str(py), **info}
    except Exception:
        return {"exists": True, "python": str(py), "packages": {}, "devices": []}


def check_hf_auth() -> dict:
    """Check whether Hugging Face credentials appear configured without reading secret contents."""
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return {"logged_in": True, "source": "env"}
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    token_file = hf_home / "token"
    if token_file.is_file() and token_file.stat().st_size > 0:
        return {"logged_in": True, "source": "token_file"}
    stored = hf_home / "stored_tokens"
    if stored.is_file() and stored.stat().st_size > 0:
        return {"logged_in": True, "source": "stored_tokens"}
    return {"logged_in": False, "source": None}


def install_hint(tool: str, os_info: dict) -> str:
    if os_info["is_windows"]:
        hints = {
            "ffmpeg": "winget install Gyan.FFmpeg",
            "uv": 'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"',
            "git": "winget install Git.Git",
            "python": "winget install Python.Python.3.12",
        }
    elif os_info["is_macos"]:
        hints = {
            "ffmpeg": "brew install ffmpeg",
            "uv": "curl -LsSf https://astral.sh/uv/install.sh | sh",
            "git": "xcode-select --install",
            "python": "brew install python@3.12",
        }
    else:
        hints = {
            "ffmpeg": "sudo apt-get update && sudo apt-get install -y ffmpeg",
            "uv": "curl -LsSf https://astral.sh/uv/install.sh | sh",
            "git": "sudo apt-get install -y git",
            "python": "sudo apt-get install -y python3.12",
        }
    return hints.get(tool, "")


def evaluate(
    os_info: dict,
    ram_gb: float | None,
    disk_gb: float,
    gpus: list[dict],
    tools: dict,
    venv: dict,
    phonon_venv: dict | None = None,
    hf_auth: dict | None = None,
) -> dict:
    phonon_venv = phonon_venv or {"exists": False, "python": None, "packages": {}, "devices": []}
    hf_auth = hf_auth or {"logged_in": False, "source": None}
    missing: list[dict] = []
    warnings: list[str] = []

    py_ver = sys.version_info
    if (py_ver.major, py_ver.minor) < (3, 10):
        missing.append({
            "item": "python>=3.10",
            "required_for": "all scripts (3.12 recommended for Habibi-TTS)",
            "install": install_hint("python", os_info),
        })

    if not tools["ffmpeg"] or not tools["ffprobe"]:
        missing.append({
            "item": "ffmpeg + ffprobe",
            "required_for": "local audio mastering (WAV/MP3/SRT/timeline)",
            "install": install_hint("ffmpeg", os_info),
        })

    if not tools["uv"]:
        missing.append({
            "item": "uv (recommended)",
            "required_for": "fast isolated Python 3.12 venv for local synthesis",
            "install": install_hint("uv", os_info),
        })

    max_vram = max((g["vram_gb"] or 0.0 for g in gpus), default=0.0)
    has_strong_cuda = bool(gpus) and max_vram >= 7.5
    has_small_cuda = bool(gpus) and 0 < max_vram < 7.5

    if has_strong_cuda:
        recommended_mode = "local_cuda"
        reason = f"NVIDIA GPU detected ({gpus[0]['name']}, {max_vram} GB VRAM) — fast local synthesis without Colab."
        if disk_gb < 15.0:
            warnings.append(f"Low free disk space ({disk_gb} GB). Local mode needs ~12-15 GB for PyTorch + Habibi-TTS + Whisper weights.")
    else:
        recommended_mode = "colab"
        if has_small_cuda:
            reason = f"NVIDIA GPU has {max_vram} GB VRAM (< 8 GB recommended for Habibi-TTS + Whisper large-v3-turbo). Google Colab GPU (T4/L4) is recommended."
        elif os_info["is_apple_silicon"]:
            reason = "Apple Silicon Mac detected (no NVIDIA CUDA). Google Colab GPU (colab-mcp or Colab Notebook) is recommended for speed; local CPU/MPS is available as a slower fallback."
        else:
            reason = "No NVIDIA CUDA GPU detected. Google Colab GPU (colab-mcp or Colab Notebook) is recommended; local CPU is available as a slower fallback."

    if ram_gb is not None and ram_gb < 8.0:
        warnings.append(f"System RAM is {ram_gb} GB; prefer Google Colab for synthesis.")

    if recommended_mode == "local_cuda":
        pkgs = venv.get("packages", {})
        if not venv["exists"] or not all(pkgs.get(k) for k in ("torch", "f5_tts", "faster_whisper", "jiwer", "soundfile")):
            missing.append({
                "item": "local .venv (Habibi-TTS + PyTorch CUDA + Faster-Whisper)",
                "required_for": "local GPU synthesis",
                "install": "See AGENTS.md / skills/arabic-voiceover/references/setup-guide.md for exact uv setup commands.",
            })

    phonon_pkgs = phonon_venv.get("packages", {})
    phonon_deps_ok = bool(phonon_venv.get("exists")) and all(
        phonon_pkgs.get(k) for k in ("ptts", "huggingface_hub", "soundfile", "numpy")
    )
    phonon_missing: list[str] = []
    if not phonon_deps_ok:
        phonon_missing.append(".venv-phonon (ptts + huggingface-hub + soundfile + numpy)")
    if not hf_auth.get("logged_in"):
        phonon_missing.append("Hugging Face auth (accept gradium/phonon-40m-ar + run `hf auth login`)")
    phonon_ready = phonon_deps_ok and bool(hf_auth.get("logged_in"))

    return {
        "recommended_mode": recommended_mode,
        "recommendation_reason": reason,
        "available_engines": {
            "phonon": {
                "label": "Path 1 — Gradium Phonon 40M Arabic (Local CPU/Metal, no Colab)",
                "license": "CC BY-NC 4.0",
                "ready": phonon_ready,
                "missing_items": phonon_missing,
                "notes": "Fast local on-device TTS (~12x RT on M1, 74.6 MB q8), obeys waqf-targeted diacritics, non-commercial only.",
            },
            "habibi": {
                "label": "Path 2 — Habibi-TTS Specialized MSA (CUDA / Colab / Local)",
                "license": "Apache 2.0",
                "recommended_compute_mode": recommended_mode,
                "notes": "Supports offline zero-shot voice cloning (clartts_calm, custom voices) and Apache 2.0 model weights.",
            },
        },
        "available_modes": [
            {"id": "phonon_local", "ready_hardware": (ram_gb or 8) >= 4.0, "label": "Phonon 40M Local CPU / Metal (.venv-phonon, CC BY-NC 4.0)"},
            {"id": "local_cuda", "ready_hardware": has_strong_cuda, "label": "Habibi — Local NVIDIA CUDA GPU"},
            {"id": "colab_mcp", "ready_hardware": True, "label": "Habibi — Google Colab Pro via colab-mcp (agent checks MCP availability)"},
            {"id": "colab_notebook", "ready_hardware": True, "label": "Habibi — Google Colab via browser notebook (notebooks/voicestudio_colab.ipynb)"},
            {"id": "local_cpu_mps", "ready_hardware": (ram_gb or 16) >= 8.0, "label": "Habibi — Local CPU / Apple Silicon (slow fallback, ~15-40x slower than GPU)"},
        ],
        "missing": missing,
        "warnings": warnings,
    }


def main() -> None:
    ensure_utf8_console()
    ap = argparse.ArgumentParser(description="Inspect hardware & environment for NeverMind-VoiceStudio")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = ap.parse_args()

    os_info = detect_os()
    ram_gb = get_ram_gb()
    disk_gb = get_free_disk_gb(ROOT)
    gpus = detect_nvidia_gpus()
    tools = {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "ffmpeg": find_executable("ffmpeg"),
        "ffprobe": find_executable("ffprobe"),
        "uv": find_executable("uv"),
        "git": find_executable("git"),
    }
    venv = check_local_venv()
    phonon_venv = check_phonon_venv()
    hf_auth = check_hf_auth()
    summary = evaluate(os_info, ram_gb, disk_gb, gpus, tools, venv, phonon_venv, hf_auth)

    payload = {
        "repo_root": str(ROOT),
        "os": os_info,
        "hardware": {
            "ram_gb": ram_gb,
            "free_disk_gb": disk_gb,
            "nvidia_gpus": gpus,
        },
        "tools": tools,
        "local_venv": venv,
        "phonon_venv": phonon_venv,
        "hf_auth": hf_auth,
        "summary": summary,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    print("=== NeverMind-VoiceStudio Environment Check ===")
    os_label = f"{os_info['system']} {os_info['release']} ({os_info['machine']})"
    if os_info["is_wsl"]:
        os_label += " [WSL]"
    elif os_info["is_apple_silicon"]:
        os_label += " [Apple Silicon]"
    print(f"OS         : {os_label} | Shell: {os_info['shell_hint']}")
    print(f"CPU / RAM  : {os_info['cpu_count']} cores | RAM: {ram_gb if ram_gb is not None else 'unknown'} GB | Free Disk: {disk_gb} GB")
    if gpus:
        gpu_str = ", ".join(f"{g['name']} ({g['vram_gb']} GB VRAM, driver {g['driver']})" for g in gpus)
    else:
        gpu_str = "None detected"
    print(f"NVIDIA GPU : {gpu_str}")
    print(f"Python     : {tools['python_version']} ({tools['python']})")
    print(f"FFmpeg     : {tools['ffmpeg'] or 'MISSING'}")
    print(f"FFprobe    : {tools['ffprobe'] or 'MISSING'}")
    print(f"uv         : {tools['uv'] or 'MISSING'}")
    print(f"Habibi .venv  : {'Found' if venv['exists'] else 'Not created'}")
    print(f"Phonon .venv  : {'Found' if phonon_venv['exists'] else 'Not created'} (.venv-phonon)")
    print(f"HF Auth       : {'Configured (' + str(hf_auth['source']) + ')' if hf_auth['logged_in'] else 'Not logged in (needed for gated phonon-40m-ar)'}")
    print()
    ph = summary["available_engines"]["phonon"]
    print(f"Path 1 — Phonon Local : {'READY' if ph['ready'] else 'Needs setup'} ({ph['license']})")
    if ph["missing_items"]:
        for item in ph["missing_items"]:
            print(f"  - Missing: {item}")
    print(f"Path 2 — Habibi Mode  : {summary['recommended_mode']} ({summary['recommendation_reason']})")
    if summary["missing"]:
        print("\nMissing / Recommended to Install:")
        for m in summary["missing"]:
            print(f"  - {m['item']} ({m['required_for']})")
            if m["install"]:
                print(f"    Install: {m['install']}")
    else:
        print("\nMissing Items: None (all local prerequisites found!)")
    if summary["warnings"]:
        print("\nWarnings:")
        for w in summary["warnings"]:
            print(f"  ! {w}")


if __name__ == "__main__":
    main()
