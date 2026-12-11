# Third-Party Notices

**NeverMind-VoiceStudio** orchestrates and references several third-party open-source projects, models, and reference audio datasets. Each third-party component remains subject to its own license:

## Models & Software Dependencies (Downloaded / Installed Separately)

1. **Habibi-TTS (`SWivid/Habibi-TTS`) & F5-TTS**
   - Source: https://github.com/SWivid/Habibi-TTS · https://huggingface.co/SWivid/Habibi-TTS
   - License: Apache License 2.0 (model weights & code)
2. **Faster-Whisper (`SYSTRAN/faster-whisper`) & `deepdml/faster-whisper-large-v3-turbo-ct2`**
   - Source: https://github.com/SYSTRAN/faster-whisper
   - License: MIT License (Whisper model weights under MIT)
3. **FFmpeg / FFprobe**
   - Source: https://ffmpeg.org/
   - License: LGPL v2.1+ / GPL v2+ (depending on system build)
4. **PyTorch / TorchAudio / JiWER / SoundFile / uv**
   - Subject to their respective open-source licenses (BSD-3-Clause, Apache 2.0, MIT).

## Bundled Reference Audio Clips (`references/`)

1. **`references/clartts_msa_1.wav` + `.txt` (`clartts_calm`)**
   - Source: MBZUAI ClArTTS / LibriVox Arabic readings
   - License: Public Domain
2. **`references/cv_female_msa_2.wav` + `.txt` (`cv_female_calm`)**
   - Source: Mozilla Common Voice Arabic 17.0 (`common_voice_ar_24101230` + `24156279`)
   - License: CC0 1.0 Universal (Public Domain Dedication)
3. **`references/habibi_msa.wav` + `.txt` (`habibi_broadcast`)**
   - Source: Reference sample from `SWivid/Habibi-TTS`
   - License: Distributed with upstream `SWivid/Habibi-TTS` (Apache 2.0 repository). Note: Marked `commercial_safe: false` in `voices.json` as an additional precaution.
