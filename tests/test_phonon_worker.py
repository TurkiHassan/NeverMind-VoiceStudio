import tempfile
import unittest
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
            self.assertEqual(rep["segments"][0]["candidates"][0]["cer"], 0.0)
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

    def test_gated_error_message_is_actionable_without_secrets(self):
        msg = pw.format_hf_auth_error(Exception("403 Forbidden: gated repo"))
        self.assertIn("huggingface.co/gradium/phonon-40m-ar", msg)
        self.assertIn("hf auth login", msg)


if __name__ == "__main__":
    unittest.main()
