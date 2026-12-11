# NeverMind-VoiceStudio

**منظومة مفتوحة المصدر لإنتاج التعليق الصوتي العربي الفصيح (MSA) بجودة استوديو — مصمّمة لتعمل مباشرة مع وكلاء الذكاء الاصطناعي (AI Agents) على Windows وmacOS وLinux.**

Studio-grade **Modern Standard Arabic (فصحى / MSA)** voiceover pipeline powered by **Habibi-TTS Specialized MSA (`Apache 2.0`)**, multi-take sampling, `faster-whisper` CER filtering, an empirically verified **AI Ear Gate** for Arabic *i'rab* (الإعراب) accuracy, and local FFmpeg broadcast mastering (`48kHz WAV -16 LUFS`, `192kbps MP3`, `subtitles.srt`, and `timeline.json`).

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

## أوضاع التشغيل المدعومة / Supported Compute Modes

| Mode | Best For | Platform |
| :--- | :--- | :--- |
| **1. Local NVIDIA CUDA GPU** | أسرع تشغيل محلي بدون سحابة (VRAM ≥ 8 GB) | Windows / Linux / WSL2 |
| **2. Google Colab Pro (`colab-mcp`)** | تشغيل آلي بالكامل عبر الإيجنت بدون متصفح (T4/L4) | Windows / macOS / Linux |
| **3. Google Colab Notebook** | تشغيل عبر المتصفح (يدعم Colab Free T4) — [`notebooks/voicestudio_colab.ipynb`](./notebooks/voicestudio_colab.ipynb) | Any OS |
| **4. Local CPU / Apple Silicon** | تشغيل محلي 100% بدون GPU (أبطأ من CUDA) | macOS / Windows / Linux |

---

## هيكل المستودع / Repository Structure

- `AGENTS.md` & `CLAUDE.md` — بروتوكول التهيئة والحوار التلقائي لوكلاء الذكاء الاصطناعي.
- `scripts/check_env.py` — فحص فوري للعتاد والنظام والنواقص بدون مكتبات خارجية (Windows/macOS/Linux).
- `scripts/prepare_script.py` — تنظيف النص العربي الفصيح وتقطيعه إلى `plan.json` مع تحذيرات الأرقام والرموز اللاتينية.
- `scripts/colab_worker.py` — محرك التوليد (Habibi-TTS Specialized MSA) + تقييم `faster-whisper` (يعمل محلياً وعلى Colab).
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
# 1. Inspect hardware & missing tools
python scripts/check_env.py          # Windows
python3 scripts/check_env.py         # macOS / Linux

# 2. Prepare a script into plan.json
python scripts/prepare_script.py projects/demo/script.txt -o projects/demo/plan.json --voice clartts_calm
```

للتفاصيل الكاملة لكل نظام ووضع تشغيل، راجع [`skills/arabic-voiceover/references/setup-guide.md`](./skills/arabic-voiceover/references/setup-guide.md).

---

## التواصل والترخيص التجاري / Contact & Commercial Licensing

لطلب ترخيص تجاري أو الاستفسار، تواصل مباشرة مع المؤلف عبر X:
👉 **https://x.com/nevermind_turki**
