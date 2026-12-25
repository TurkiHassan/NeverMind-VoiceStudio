import tempfile
import unittest
import wave
import subprocess
from unittest.mock import patch
from pathlib import Path

from scripts import ear_select as es
from scripts import phonon_worker as pw


class FakeTTS:
    sample_rate = 24000

    def __init__(self):
        self.calls = []
        self.conditions = None

    def add_voice(self, name, path):
        pass

    def set_conditions(self, conds):
        self.conditions = conds

    def synth(self, text, *, voice=None, seed=None):
        self.calls.append((text, voice, seed))
        return [0.0] * 2400


class TestPhononWorker(unittest.TestCase):
    def test_synthesis_outputs_ear_compatible_report_and_append(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            plan = {
                "engine": "phonon-40m-ar",
                "voice_id": "phonon_default",
                "phonon_voice": "default",
                "duration_delta": 0.0,
                "segments": [
                    {
                        "id": "s1",
                        "text": "نصل إلى نتائجَ استثنائية.",
                        "gold": "نَصِلُ إِلَى نَتَائِجَ اسْتِثْنَائِيَّةٍ.",
                        "accept": [],
                    }
                ],
            }
            fake = FakeTTS()
            rep = pw.run_synthesis(
                plan,
                proj,
                lambda: fake,
                seeds=[101],
                only_ids=None,
                append=False,
                voice_override=None,
                duration_delta_override=None,
            )
            self.assertTrue((proj / "takes/s1.wav").exists())
            self.assertTrue((proj / "takes/cand/s1__s101.wav").exists())
            self.assertIsNone(rep["segments"][0]["candidates"][0]["cer"])
            self.assertEqual(rep["segments"][0]["candidates"][0]["asr_status"], "not_measured")
            self.assertEqual(fake.calls[0], ("نصل إلى نتائجَ استثنائية.", "default", 101))

            # Verify direct compatibility with ear_select.py
            es.tasks(proj, gate=0.04)
            tsv = (proj / "ear/ear_tasks.tsv").read_text(encoding="utf-8")
            self.assertIn("s1__s101.wav", tsv)

            # Append second seed cleanly without wiping seed 101
            rep2 = pw.run_synthesis(
                plan,
                proj,
                lambda: fake,
                seeds=[202],
                only_ids={"s1"},
                append=True,
                voice_override=None,
                duration_delta_override=None,
            )
            self.assertEqual([c["seed"] for c in rep2["segments"][0]["candidates"]], [101, 202])

    def test_llama_pinned_backend_and_local_wav(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            files = [base / name for name in ("llama-tts", "model.gguf", "proj.gguf")]
            for f in files:
                f.touch()

            def mock_run(cmd, **kwargs):
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "build 13701, commit 8d72c26b8", "")
                self.assertIn("هل نفهم السؤال؟", cmd)
                self.assertIn("42", cmd)
                wav = cmd[cmd.index("-o") + 1]
                with wave.open(wav, "wb") as out:
                    out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                    out.writeframes(b"\x00\x01" * 20)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            with patch.object(pw.subprocess, "run", side_effect=mock_run):
                model = pw.LlamaPhonon(*files)
                self.assertEqual(len(model.synth("هل نفهم السؤال؟", voice="default", seed=42)), 20)
                with self.assertRaises(SystemExit):
                    model.set_conditions({"duration_delta": 0.05})
                with self.assertRaises(SystemExit):
                    model.synth("نص", voice="bilal", seed=42)
            with patch.object(pw.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "build 13700", "")):
                with self.assertRaises(SystemExit):
                    pw.LlamaPhonon(*files)

    def test_llama_rejects_oversized_chunks(self):
        with tempfile.TemporaryDirectory() as td:
            files = [Path(td) / name for name in ("llama-tts", "model.gguf", "proj.gguf")]
            for f in files:
                f.touch()
            results = [subprocess.CompletedProcess([], 0, "build 13701, commit 8d72c26b8", ""),
                       subprocess.CompletedProcess([], 0, "", "chunk of 119 tokens exceeds the 50 token budget")]
            with patch.object(pw.subprocess, "run", side_effect=results):
                model = pw.LlamaPhonon(*files)
                with self.assertRaises(ValueError):
                    model.synth("نص طويل", voice="default", seed=42)

    def test_ear_gate_preserves_habibi_requirement(self):
        missing = {"cer": None, "asr_status": "not_measured"}
        self.assertTrue(es.qualifies(missing, "phonon-40m-ar", .04))
        self.assertFalse(es.qualifies(missing, "habibi-tts-specialized-msa", .04))
        self.assertFalse(es.qualifies({"cer": .09}, "phonon-40m-ar", .04))
        self.assertTrue(es.qualifies({"cer": .03}, "habibi-tts-specialized-msa", .04))

    def test_score_normalization_and_distance(self):
        self.assertEqual(pw.normalized_arabic("أهلاً، كيف الحال؟"), "اهلا كيف الحال")
        self.assertEqual(pw.edit_distance(["اهلا", "كيف"], ["اهلا", "أين"]), 1)

    def test_gated_error_message_is_actionable_without_secrets(self):
        msg = pw.format_hf_auth_error(Exception("403 Forbidden: gated repo"))
        self.assertIn("huggingface.co/gradium/phonon-40m-ar", msg)
        self.assertIn("hf auth login", msg)

    def test_resolve_device_quant_defaults_metal_to_f32_and_rejects_metal_q8(self):
        self.assertEqual(pw.resolve_device_quant("cpu", None), ("cpu", "q8_0"))
        self.assertEqual(pw.resolve_device_quant("metal", None), ("metal", "f32"))
        self.assertEqual(pw.resolve_device_quant("metal", "f32"), ("metal", "f32"))
        with self.assertRaises(SystemExit):
            pw.resolve_device_quant("metal", "q8_0")

    def test_only_preserves_report_gold_and_append_drops_stale_text_and_keeps_take(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp)
            plan = {
                "engine": "phonon-40m-ar",
                "voice_id": "phonon_default",
                "phonon_voice": "default",
                "duration_delta": 0.0,
                "segments": [
                    {"id": "s1", "text": "جملة أولى.", "gold": "جُمْلَةٌ أُولَى.", "accept": []},
                    {"id": "s2", "text": "جملة ثانية.", "gold": "جُمْلَةٌ ثَانِيَةٌ.", "accept": []},
                ],
            }
            fake = FakeTTS()
            pw.run_synthesis(plan, proj, lambda: fake, seeds=[101], only_ids=None, append=False, voice_override=None, duration_delta_override=None)

            # Simulate user adding gold in report.json while plan.json has empty gold for s1,
            # and selecting a custom marker take for s2
            (proj / "takes/s2.wav").write_bytes(b"EAR_PICKED_MARKER")
            plan_empty_gold = {
                **plan,
                "segments": [
                    {"id": "s1", "text": "جملة أولى.", "gold": "", "accept": []},
                    {"id": "s2", "text": "جملة ثانية.", "gold": "جُمْلَةٌ ثَانِيَةٌ.", "accept": []},
                ],
            }
            rep_app = pw.run_synthesis(plan_empty_gold, proj, lambda: fake, seeds=[202], only_ids={"s2"}, append=True, voice_override=None, duration_delta_override=None)
            # Non-only segment s1 must preserve prior report gold
            self.assertEqual(rep_app["segments"][0]["gold"], "جُمْلَةٌ أُولَى.")
            # Append must NOT overwrite already-existing takes/s2.wav
            self.assertEqual((proj / "takes/s2.wav").read_bytes(), b"EAR_PICKED_MARKER")

            # Editing text/diacritics + --append must NOT mix old-text candidates
            plan_edited = {
                **plan,
                "segments": [
                    {"id": "s1", "text": "جملة أولى.", "gold": "جُمْلَةٌ أُولَى.", "accept": []},
                    {"id": "s2", "text": "جملةٌ ثانية.", "gold": "جُمْلَةٌ ثَانِيَةٌ.", "accept": []},
                ],
            }
            rep_edit = pw.run_synthesis(plan_edited, proj, lambda: fake, seeds=[202], only_ids={"s2"}, append=True, voice_override=None, duration_delta_override=None)
            self.assertEqual([c["seed"] for c in rep_edit["segments"][1]["candidates"]], [202])


if __name__ == "__main__":
    unittest.main()
