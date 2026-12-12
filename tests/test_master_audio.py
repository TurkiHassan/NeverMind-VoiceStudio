import unittest

from scripts import master_audio as ma


class TestMasterAudioFilters(unittest.TestCase):
    def test_phonon_uses_gentle_trim_and_optional_warmth(self):
        self.assertEqual(ma.default_trim_threshold({"engine": "phonon-40m-ar"}), -58)
        self.assertEqual(ma.default_trim_threshold({"engine": "habibi-tts-specialized-msa"}), -45)
        self.assertEqual(ma.default_trim_threshold({}), -45)

        f_phonon = ma.build_segment_filters(no_trim=False, trim_threshold_db=-58, atempo_filter="")
        self.assertTrue(any("-58dB" in f for f in f_phonon))
        f_notrim = ma.build_segment_filters(no_trim=True, trim_threshold_db=-58, atempo_filter="")
        self.assertFalse(any("silenceremove" in f for f in f_notrim))

        self.assertIn("equalizer=f=160", ma.build_master_filter(-16.0, warm=True))
        self.assertNotIn("equalizer=f=160", ma.build_master_filter(-16.0, warm=False))


if __name__ == "__main__":
    unittest.main()
