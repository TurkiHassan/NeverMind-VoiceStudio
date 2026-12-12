import unittest

from scripts import check_env as ce


class TestCheckEnvDualEngine(unittest.TestCase):
    def test_evaluate_reports_both_phonon_and_habibi_engines(self):
        os_info = {
            "system": "Darwin",
            "release": "24",
            "machine": "arm64",
            "is_windows": False,
            "is_macos": True,
            "is_linux": False,
            "is_wsl": False,
            "is_apple_silicon": True,
            "shell_hint": "bash/zsh",
            "cpu_count": 8,
        }
        tools = {
            "python": "python3",
            "python_version": "3.12.0",
            "ffmpeg": "/usr/bin/ffmpeg",
            "ffprobe": "/usr/bin/ffprobe",
            "uv": "/usr/bin/uv",
            "git": "/usr/bin/git",
        }
        venv = {"exists": False, "python": None, "packages": {}, "torch_cuda": False, "torch_mps": False}
        pvenv = {
            "exists": True,
            "python": ".venv-phonon/bin/python",
            "packages": {"ptts": True, "huggingface_hub": True, "soundfile": True, "numpy": True},
        }
        hf_auth = {"logged_in": True, "source": "token_file"}

        summary = ce.evaluate(os_info, 8.0, 50.0, [], tools, venv, pvenv, hf_auth)
        self.assertIn("phonon", summary["available_engines"])
        self.assertIn("habibi", summary["available_engines"])
        self.assertTrue(summary["available_engines"]["phonon"]["ready"])
        self.assertEqual(summary["available_engines"]["phonon"]["license"], "CC BY-NC 4.0")
        self.assertEqual(summary["available_engines"]["habibi"]["license"], "Apache 2.0")

    def test_evaluate_flags_phonon_not_ready_without_hf_auth(self):
        os_info = {
            "system": "Darwin",
            "release": "24",
            "machine": "arm64",
            "is_windows": False,
            "is_macos": True,
            "is_linux": False,
            "is_wsl": False,
            "is_apple_silicon": True,
            "shell_hint": "bash/zsh",
            "cpu_count": 8,
        }
        tools = {
            "python": "python3",
            "python_version": "3.12.0",
            "ffmpeg": "/usr/bin/ffmpeg",
            "ffprobe": "/usr/bin/ffprobe",
            "uv": "/usr/bin/uv",
            "git": "/usr/bin/git",
        }
        venv = {"exists": False, "python": None, "packages": {}, "torch_cuda": False, "torch_mps": False}
        pvenv = {
            "exists": True,
            "python": ".venv-phonon/bin/python",
            "packages": {"ptts": True, "huggingface_hub": True, "soundfile": True, "numpy": True},
        }
        hf_auth = {"logged_in": False, "source": None}
        summary = ce.evaluate(os_info, 8.0, 50.0, [], tools, venv, pvenv, hf_auth)
        self.assertFalse(summary["available_engines"]["phonon"]["ready"])
        self.assertTrue(summary["available_engines"]["phonon"]["missing_items"])


if __name__ == "__main__":
    unittest.main()
