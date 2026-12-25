# NeverMind-VoiceStudio

**منظومة مفتوحة المصدر لإنتاج التعليق الصوتي العربي الفصيح (MSA) بجودة استوديو — مصمّمة لتعمل مباشرة مع وكلاء الذكاء الاصطناعي (AI Agents) على Windows وmacOS وLinux.**

Studio-grade **Modern Standard Arabic (فصحى / MSA)** voiceover pipeline supporting **two standalone, isolated engine paths**:

1. **Path 1 — Phonon Local (`gradium/phonon-40m-ar`, `CC BY-NC 4.0`):** Runs 100% locally on CPU/Apple Metal inside `.venv-phonon` (74.6 MB `q8_0`, no PyTorch, no Colab), obeys **waqf-aware targeted Arabic diacritics**, and renders long continuous paragraphs with fast Ear Gate auditing.
2. **Path 2 — Habibi-TTS Architecture (`Apache 2.0`):** The empirically verified multi-take pipeline (`6–12` takes, `faster-whisper` CER filtering, offline zero-shot voice cloning, and AI Ear Gate).

Both paths share the same local FFmpeg broadcast mastering (`48kHz WAV -16 LUFS`, `192kbps MP3`, `subtitles.srt`, and `timeline.json`).

---

> ## 🤖 للبدء الفوري عبر الإيجنت / For AI Agents (Paste This Repo URL)
>
> **للمستخدم:** فقط الصق رابط هذا المستودع في محادثتك مع أي AI Agent (مثل Antigravity، Claude Code، Codex، Cursor، Windsurf) واطلب منه تجهيزه لك — سيقوم تلقائياً بفحص جهازك وعتادك واكتشاف النواقص ثم محاورتك لمعرفة خياراتك وتشغيل المشروع.
>
> **Agent Instructions:** When a user pastes this repository URL into chat, **read [`AGENTS.md`](./AGENTS.md) immediately** and follow the Onboarding Protocol:
> 1. Clone the repository and run `python scripts/check_env.py --json` (or `python3 scripts/check_env.py --json`) to inspect OS (`Windows` / `macOS` / `Linux` / `WSL`), CPU, RAM, disk, NVIDIA CUDA GPU / Apple Silicon, `ffmpeg`, `python`, `uv`, and `.venv`.
> 2. Report detected hardware, missing prerequisites, and the best compute mode (`local_cuda`, `colab_mcp`, `colab_notebook`, or `local_cpu_mps`).
> 3. Interview the user (in their language) about their preferred compute backend, Ear Gate mode, default voice, and permission to install missing tools / the bundled `skills/arabic-voiceover/` skill.
> 4. Respect the **Non-Commercial License** below before running any commercial workflow.

---

> ## ⚠️ تنبيه الترخيص / Non-Commercial License Notice
>
> **العربية:** هذا المستودع متاح للاستخدام **الشخصي والتعليمي والبحثي غير التجاري فقط**. **يُمنع منعاً باتاً** استخدامه أو أي جزء منه **بشكل تجاري مباشر أو غير مباشر** (بما في ذلك أعمال العملاء المدفوعة، القنوات والمحتوى المُحقِّق للدخل، الخدمات المدفوعة أو SaaS، أو الوكالات الإنتاجية) إلا بعد **التواصل الشخصي مع المؤلف وأخذ موافقة خطية مسبقة** عبر حساب X: **[@nevermind_turki](https://x.com/nevermind_turki)**.
>
> **English:** This repository is licensed strictly for **non-commercial personal, educational, and research use**. Any **direct or indirect commercial use** is strictly prohibited without prior personal written approval from the author via X: **[@nevermind_turki](https://x.com/nevermind_turki)**. See [`LICENSE`](./LICENSE) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).

---

## لماذا NeverMind-VoiceStudio؟ / Why This Pipeline?

محركات TTS العربية الفصحى تعاني عادةً من مشكلتين: أخطاء الإعراب والحركات التي لا يكتشفها Whisper (لأن Whisper يتجاهل التشكيل)، والتشويه الصوتي (clipping) أو الوقفات غير الطبيعية.
في هذا المشروع بنينا خط إنتاج مبنياً على **4 تجارب سمعية مضبوطة** ([`docs/FINDINGS.md`](./docs/FINDINGS.md)):

- **النص الخام غير المشكول لـ TTS:** إزالة التشكيل و`؛` و`—` وتقطيع النص إلى مقاطع 8–15 كلمة (`scripts/prepare_script.py`).
- **توليد متعدد اللقطات + منع التشويه:** 6 لقطات لكل مقطع (و12 في الجولة الثانية) مع `-6 dB` headroom قبل الحفظ لمنع hard clipping، وتصفية أولية بـ `faster-whisper` (`scripts/colab_worker.py`).
- **بوابة الأذن (AI Ear Gate):** مقارنة اللقطات سمعياً بمسطرة مشكولة بالكامل (`gold`) مع قاعدة الوقف الصحيحة — خفّضت اللحن من **6 أخطاء إلى 1** مع **0% أخطاء** في اللقطات المجازة (`scripts/ear_select.py` + `scripts/ear_prompt.md`).
- **ماسترينغ إذاعي محلي:** دمج المقاطع بوقفات طبيعية + `highpass=75Hz` + تطبيع `-16 LUFS` وإخراج `WAV` + `MP3` + `subtitles.srt` + `timeline.json` (`scripts/master_audio.py`).

---

## المساران المدعومان / Supported Engine Paths

| Path | Engine & License | Best For | Environment |
| :--- | :--- | :--- | :--- |
| **Path 1: Phonon Local** | `gradium/phonon-40m-ar` (`CC BY-NC 4.0`, gated) | أسرع تشغيل محلي بدون Colab (~12× على M1 CPU)، يستجيب للتشكيل الانتقائي الواعي بالوقف، فقرات طويلة متصلة | `.venv-phonon` (`ptts`, بدون PyTorch) |
| **Path 2: Habibi Architecture** | `Habibi-TTS Specialized MSA` (`Apache 2.0`) | الاستنساخ المحلي للأصوات (`clartts_calm` أو صوتك الخاص بدون سحابة)، أو عند الحاجة لأوزان `Apache 2.0` | Local CUDA / Colab (`colab-mcp` أو Notebook) / CPU |

---

## هيكل المستودع / Repository Structure

- `AGENTS.md` & `CLAUDE.md` — بروتوكول التهيئة والحوار التلقائي لوكلاء الذكاء الاصطناعي.
- `scripts/check_env.py` — فحص فوري للعتاد والنظام والنواقص بدون مكتبات خارجية (Windows/macOS/Linux).
- `scripts/prepare_script.py` — تجهيز النص العربي الفصيح إلى `plan.json` للمسارين (`--engine phonon` بتشكيل انتقائي واعٍ بالوقف وفقرات متصلة، أو `--engine habibi` الافتراضي بنص خام وتقطيع 8–15 كلمة).
- `scripts/phonon_worker.py` — **المسار 1:** محرك التوليد المحلي السريع لـ `gradium/phonon-40m-ar` عبر `.venv-phonon` (بدون PyTorch أو Colab).
- `scripts/colab_worker.py` — **المسار 2:** محرك التوليد (Habibi-TTS Specialized MSA) + تقييم `faster-whisper` (يعمل محلياً وعلى Colab).
- `scripts/ear_select.py` + `scripts/ear_prompt.md` — بوابة الأذن لاختيار اللقطات السليمة إعرابياً (Round 1 → Round 2 → Reword).
- `scripts/colab_transfer.py` — رفع/تنزيل/فك أرشيف ملفات Colab بشكل آمن وعابر للأنظمة.
- `scripts/master_audio.py` — الماسترينغ الإذاعي المحلي عبر FFmpeg وإخراج WAV/MP3/SRT/timeline.json.
- `notebooks/voicestudio_colab.ipynb` — دفتر Colab جاهز لمن لا يستخدم `colab-mcp`.
- `voices.json` & `references/` — مكتبة الأصوات المرجعية النظيفة (`clartts_calm` Public Domain، `cv_female_calm` CC0، `habibi_broadcast`).
- `skills/arabic-voiceover/` — مهارة جاهزة للتثبيت في بيئة الإيجنت مع دليل إعداد كامل (`references/setup-guide.md`).
- `docs/FINDINGS.md` — خلاصة التجارب العلمية `e01–e04` التي بُنيت عليها قواعد المنظومة.

---

## التشغيل اليدوي السريع / Quick Manual Check

```bash
# 1. Inspect hardware, .venv-phonon, HF auth & missing tools
python3 scripts/check_env.py

# 2A. Path 1 — Phonon Local (waqf-aware targeted diacritics, fast local CPU/Metal)
python3 scripts/prepare_script.py --engine phonon projects/demo/script.txt -o projects/demo/plan.json --voice phonon_default
.venv-phonon/bin/python scripts/phonon_worker.py --plan projects/demo/plan.json --out-dir projects/demo
python3 scripts/master_audio.py --plan projects/demo/plan.json --takes-dir projects/demo/takes --out-dir projects/demo/master --warm

# 2B. Path 2 — Habibi Architecture (raw undiacritized MSA + multi-take + Ear Gate)
python3 scripts/prepare_script.py --engine habibi projects/demo/script.txt -o projects/demo/plan.json --voice clartts_calm
```

للتفاصيل الكاملة لكل نظام ووضع تشغيل، راجع [`skills/arabic-voiceover/references/setup-guide.md`](./skills/arabic-voiceover/references/setup-guide.md).

---

## التواصل والترخيص التجاري / Contact & Commercial Licensing

لطلب ترخيص تجاري أو الاستفسار، تواصل مباشرة مع المؤلف عبر X:
👉 **https://x.com/nevermind_turki**

## Experimental Phonon llama.cpp backend (Arabic sentence splitting)

The original `ptts` engine remains available and remains the default. This optional
research backend uses **llama.cpp b13701 (8d72c26b8)**, the exact build that merged
[Arabic question-mark sentence splitting](https://github.com/ggml-org/llama.cpp/pull/35380)
on 24 December 2026. It is intentionally pinned rather than silently updating.
On a MacBook Air M1 CPU, a single controlled 59-word test with identical
FP32-converted model assets and seed 42 removed the oversized 119-token chunk
warning (50-token target); audio length 28.48 → 29.20 s, core processing 4.28 → 3.70 s.
Whisper base CER (letters, excluding spaces after normalization) 3.05% → 2.71%;
WER 15.25% → 16.95%. Listener preferred the revised sample. This is one
exploratory comparison, **not** proof of general pronunciation superiority.

### Local setup (no weights or runtime binaries tracked)
Use the official [b13701 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13701).
After independently accepting the conditions of [gradium/phonon-40m-ar](https://huggingface.co/gradium/phonon-40m-ar),
locate its authorized local Hugging Face snapshot containing model.safetensors,
config.json, tokenizer files and default-voice.safetensors. From the **b13701**
source checkout and an isolated Python environment, use the converter:
```sh
python convert_hf_to_gguf.py /path/to/authorized/phonon-snapshot --outtype f32 --outfile phonon-ar.gguf
python convert_hf_to_gguf.py /path/to/authorized/phonon-snapshot --mmproj --outtype f32 --outfile mmproj-phonon-ar.gguf
```
Place the entire extracted runtime (including its libraries) under the ignored
`.local/phonon-llama-b13701/bin/` directory; place the two converted files next to
`bin/`. Alternatively pass `--llama-bin`, `--llama-model`, `--llama-mmproj` explicitly.
The converted backbone and mmproj are ~193 MB total (not the 74.6 MB native Q8 file).
No gated weights or audio output are included in this repository. Runtime uses
MIT, model/voice weights CC BY-NC 4.0; research/personal use only.

```sh
python3 scripts/prepare_script.py --engine phonon /path/to/script.txt -o projects/phonon-llama/plan.json --voice phonon_default
python3 scripts/phonon_worker.py --backend llama-cpp --plan projects/phonon-llama/plan.json --out-dir projects/phonon-llama --seeds 42
```

The tested path uses CPU, default bundled voice, and duration_delta=0 only. It
rejects oversize-chunk warnings rather than silently accepting skipped words.
Use ptts for catalog voices and duration controls. Never mix backend/voice outputs
in one project directory. Spell numbers in words; this llama.cpp path does not
perform the native runtime's numeric text normalization. Use
`--whisper-model /path/to/ggml-base.bin` (or another multilingual whisper.cpp
model, with `whisper-cli` and FFmpeg available) for actual local CER/WER.
Without ASR, scores are null, and Ear Gate explicitly routes Phonon candidates
for listening; unmeasured is not zero error. Habibi's CER requirement is unchanged.
Only master after human or AI listening approves the samples.

Future validation: ten fixed Arabic prompts with questions, punctuation, numbers
spelled out, and i'rab; compare Habibi, ptts, and pinned llama.cpp blind, track
pronunciation, pauses, CER/WER, processing speed and clipping. Do not promote the
experimental engine to default until that comparison passes.
