import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from scripts import colab_worker as habibi, phonon_worker as phonon

ROOT = Path(__file__).resolve().parent.parent

class TestEngineRoutes(unittest.TestCase):
    def test_phonon_explicit_plan_backend(self):
        self.assertEqual(phonon.resolve_backend({"engine":"phonon-40m-ar","backend":"llama-cpp"},None),"llama-cpp")
        self.assertEqual(phonon.resolve_backend({"engine":"phonon-40m-ar"},None),"ptts")
        with self.assertRaises(SystemExit):
            phonon.resolve_backend({"engine":"phonon-40m-ar","backend":"llama-cpp"},"ptts")
        with self.assertRaises(SystemExit):
            phonon.resolve_backend({"engine":"habibi-tts-specialized-msa"},None)

    def test_habibi_rejects_wrong_engine_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            plan={"engine":"habibi-tts-specialized-msa"}
            habibi.validate_habibi_plan(plan,d)
            with self.assertRaises(SystemExit):
                habibi.validate_habibi_plan({"engine":"phonon-40m-ar"},d)
            (d/"report.json").write_text(json.dumps({"engine":"phonon-40m-ar"}))
            with self.assertRaises(SystemExit):
                habibi.validate_habibi_plan(plan,d)
            (d/"report.json").write_text(json.dumps({"cer_threshold":.04}))
            habibi.validate_habibi_plan(plan,d)

    def test_prepare_cli_pins_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            loc=Path(tmp)/"plan.json"
            cmd=[sys.executable,str(ROOT/"scripts/prepare_script.py"),"-","--engine","phonon","--backend","llama-cpp","--voice","phonon_default","-o",str(loc)]
            subprocess.run(cmd,input="هل نبدأ؟",text=True,check=True,capture_output=True)
            plan=json.loads(loc.read_text())
            self.assertEqual(plan["backend"],"llama-cpp")
            self.assertEqual(plan["engine"],"phonon-40m-ar")

if __name__=="__main__":
    unittest.main()
