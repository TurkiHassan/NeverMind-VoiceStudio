# NeverMind-VoiceStudio

**منظومة مفتوحة المصدر لإنتاج التعليق الصوتي العربي الفصيح (MSA) بجودة استوديو — مصمّمة لتعمل مباشرة مع وكلاء الذكاء الاصطناعي (AI Agents) على Windows وmacOS وLinux.**

Studio-grade **Modern Standard Arabic (فصحى / MSA)** voiceover pipeline.

## اختر المسار المناسب / Choose your engine

| المسار | الاستخدام | الأمر | التشغيل |
| :--- | :--- | :--- | :--- |
| **1A — Phonon Local · llama.cpp** | التعليق الفصيح السريع على الماك، تحسين الوقفات العربية، الصوت الافتراضي | `--engine phonon --backend llama-cpp` | CPU، إصدار b13701 مثبت؛ تجريبي |
| **1B — Phonon Local · ptts** | أصوات Phonon المتعددة وضبط سرعة الإلقاء | `--engine phonon --backend ptts` | CPU/Metal، بيئة `.venv-phonon` |
| **2 — Habibi Studio** | استنساخ صوت مرجعي، 6–12 لقطة لكل مقطع، تدقيق الإعراب المتعمق | `--engine habibi` | CUDA / Colab / CPU، بيئة `.venv` |

**على M1:** اختر 1A عند توفر الملفات المحلية المثبتة إن رغبت في الوقفات المجربة،
أو 1B للأصوات المتعددة. اختر Habibi للاستنساخ الصوتي والمراجعة متعددة اللقطات.
لا تحول من مسار إلى آخر بصمت. استخدم مجلد مشروع مختلفًا لكل محرك/Backend.
الأوزان العربية Phonon تحت CC BY-NC 4.0؛ أوزان Habibi Apache 2.0، لكن
ترخيص هذا المستودع نفسه غير تجاري. See the detailed [llama.cpp setup](#experimental-phonon-llamacpp-backend-arabic-sentence-splitting).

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
في مسار Habibi بنينا خط إنتاج مبنياً على **4 تجارب سمعية مضبوطة** ([`docs/FINDINGS.md`](./docs/FINDINGS.md)):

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

## التشغيل اليدوي السريع / Quick Start

**1A — Phonon / llama.cpp** (local, pinned backend; see setup below):

```bash
python3 scripts/prepare_script.py --engine phonon --backend llama-cpp --voice phonon_default script.txt -o projects/demo-phonon-llama/plan.json
python3 scripts/phonon_worker.py --plan projects/demo-phonon-llama/plan.json --out-dir projects/demo-phonon-llama --seeds 42
```

**1B — Phonon / ptts** (native runtime, catalog voices):

```bash
python3 scripts/prepare_script.py --engine phonon --backend ptts --voice phonon_bilal script.txt -o projects/demo-phonon-ptts/plan.json
.venv-phonon/bin/python scripts/phonon_worker.py --plan projects/demo-phonon-ptts/plan.json --out-dir projects/demo-phonon-ptts
```

**2 — Habibi Studio** (separate environment, reference voice, multi-take):

```bash
python3 scripts/prepare_script.py --engine habibi --voice clartts_calm script.txt -o projects/demo-habibi/plan.json
.venv/bin/python scripts/colab_worker.py --plan projects/demo-habibi/plan.json --ref-audio references/clartts_msa_1.wav --ref-text references/clartts_msa_1.txt --out-dir projects/demo-habibi --no-archive
```

The outputs of each route feed **the same Ear Gate and mastering**. Do not reuse
a directory across engine/backend/voice changes. Review takes by ear before:
```bash
python3 scripts/master_audio.py --plan projects/demo-phonon-llama/plan.json --takes-dir projects/demo-phonon-llama/takes --out-dir projects/demo-phonon-llama/master
```
Use `python3 scripts/check_env.py --json` to inspect prerequisites. See
`skills/arabic-voiceover/references/setup-guide.md` for Windows/Colab.

للتفاصيل الكاملة لكل نظام ووضع تشغيل، راجع [`skills/arabic-voiceover/references/setup-guide.md`](./skills/arabic-voiceover/references/setup-guide.md).

---

## التواصل والترخيص التجاري / Contact & Commercial Licensing

لطلب ترخيص تجاري أو الاستفسار، تواصل مباشرة مع المؤلف عبر X:
👉 **https://x.com/nevermind_turki**

## Experimental Phonon llama.cpp backend (Arabic sentence splitting)

The original `ptts` backend remains available and is the backward-compatible default for unpinned plans. This optional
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
python3 scripts/prepare_script.py --engine phonon --backend llama-cpp /path/to/script.txt -o projects/phonon-llama/plan.json --voice phonon_default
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
