# Empirical Findings (Experiments e01–e04)

NeverMind-VoiceStudio's pipeline rules are not guesswork — they come from four controlled listening experiments on **Habibi-TTS Specialized MSA** judged blindly by a native Arabic human listener and cross-checked against a multimodal AI "Ear" judge.

---

## Executive Summary of Pipeline Rules

1. **Always feed raw, undiacritized MSA text to Habibi-TTS** (`e01`).
2. **Never rely on Whisper CER alone** — CER drops diacritics and misses grammatical case-ending errors (*lahn* / اللحن) (`e02`).
3. **Use the AI Ear Gate** against a fully diacritized `gold` ruler, with an explicit *waqf* (الوقف) rule (`e01`, `e02`).
4. **Cap retries at 12 takes (6 in Round 1 + 6 in Round 2), then reword** — hard words that fail 0/12 do not recover even at 36 takes (`e04`).
5. **Mix winning seeds freely across segments** — a single fixed seed does *not* preserve a single "performance colour" (`e03`).
6. **Apply `-6 dB` headroom before 16-bit PCM write** — Habibi/Vocos overshoots full scale on loud syllables and hard-clips without headroom.

---

## Experiment e01 — Diacritics vs. Bare Text & Calibrating the Ear (112 clips)

| Question | Observed Result | Decision |
| :--- | :--- | :--- |
| **Single diacritic mark to steer a vowel?** | Helped in only **1/6** sentences (`المعرفةَ`); actively hurt `المهندسُ` (`3/8 → 0/8`) and `والكفاءةِ` (`7/8 → 2/8`). | **Ruled out.** Unreliable and can degrade pronunciation. |
| **Dense / full diacritics?** | Word error jumped to **118%**; speech degraded severely. | **Ruled out** without model fine-tuning (vowel embeddings are untrained). |
| **Does bare text produce a "vowel lottery"?** | In **7/8** sentences, at least 1 of 8 seeds pronounced the target word correctly. | **Confirmed.** Multi-take sampling + ear selection solves most i'rab errors. |
| **Why does ClArTTS sound warmer/darker?** | The reference audio is band-limited around 6–7 kHz and Habibi copies the reference spectrum. | Driven by the **reference clip**, not Vocos. |

**Ear Judge Calibration (Gemini vs. Blind Human Reference):**
- Overall agreement: **81%** (`89/110`)
- Error detection: **89% recall**, **83% precision**
- Key prompt fix discovered: without an explicit **waqf rule**, the ear falsely rejected valid pauses ending in *sukun* (`يوميةً` had 5 valid takes, 4 via natural pause). Adding the explicit waqf rule fixed this systematic flaw.
- Out-of-scope finding: errors occur on *unanticipated* words too (e.g., `أُعلِنَ` failed `0/16` at sentence start; `القِدَم` came out `القَدَم`). The ear must audit the **entire sentence**, not just a single flagged word.

---

## Experiment e02 — Ear Gate vs. CER-Only Selection

| Measure (Blind Human Reference) | CER-Only Method | Ear Gate Method |
| :--- | :---: | :---: |
| Sentences with *lahn* (errors) | 3 | **1** |
| Total *lahn* count in full paragraph | 6 | **1** |
| Errors found in takes the Ear marked `pass` | — | **0 / 5 (0%)** |

- **Takeaway:** The Ear Gate cut grammatical pronunciation errors in the paragraph from **6 down to 1**, with **0% false passes** on human-reviewed takes.

---

## Experiment e03 — Single Fixed Seed vs. Mixed Ear Picks

To test whether mixing different seeds across sentences harms paragraph consistency, the exact same `mix` (ear picks) and `seed101` (CER picks) paragraph files were evaluated blindly alongside single-seed paragraphs (`seed404`, `seed808`):

| Paragraph | Lahn Count | Consistency (1–5) | Naturalness (1–5) | Overall Rank |
| :--- | :---: | :---: | :---: | :---: |
| **Mix (Ear Gate picks)** | **1** | **4** | **5** | **1st** |
| `seed808` | 4 | 3 | 3 | 2nd |
| `seed404` | 3 | 2 | 3 | 3rd |
| `seed101` (CER-only) | 6 | 3 | 3 | 4th |

- **Takeaway:** A fixed seed does **not** lock in a consistent performance style (average consistency 2.7 vs. 4 for Ear Mix). Mixing the best ear-passed seed per segment won on *lahn*, consistency, and naturalness.

---

## Experiment e04 — More Takes (36 seeds) vs. Rewording Hard Words

| Hard Sentence | Ear Passes (Original, 36 takes) | Ear Passes (Reworded, 12 takes) | Human Verification |
| :--- | :---: | :---: | :--- |
| `s3` (`نتائجَ / البشريُّ`) | 1 / 36 (3%) | **4 / 12 (33%)** | Clean, naturalness 2 → **4** |
| `s5` (`كلَّ جمعة`) | 9 / 36 (25%) | **7 / 12 (58%)** | Clean, naturalness 5 / 4 |
| `s7` (`القِدَم`) | **0 / 36 (0%)** | **5 / 12 (42%)** | Original had *lahn* (`القَدَم`); reworded clean (naturalness **4**) |

- **Takeaway (Production Policy implemented in `scripts/ear_select.py`):**
  1. **Round 1:** Generate **6 takes** (`101..606`) and run the Ear Gate.
  2. **Round 2:** For segments with 0 passes, generate **6 more takes** (`707..1212` via `--only ... --append`).
  3. **Reword:** If a segment still has **0/12 passes**, stop burning GPU compute — propose a natural rewording that avoids the stubborn word (`القِدَم`, sentence-initial passive `أُعلِنَ`, etc.), get user approval, and regenerate Round 1.
  4. **Alternative valid readings (`accept`):** Listing valid Arabic variants (e.g., `جُمْعَةٍ` alongside `جُمُعَةٍ`) prevents the ear from over-rejecting valid speech.
