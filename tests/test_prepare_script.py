import unittest
from scripts import prepare_script as ps


class TestPrepareScriptDualEngine(unittest.TestCase):
    def test_strip_waqf_diacritics_preserves_internal_and_non_waqf(self):
        self.assertEqual(ps.strip_waqf_diacritics("مُنْذُ الْقِدَمِ،"), "مُنْذُ الْقِدَم،")
        self.assertEqual(ps.strip_waqf_diacritics("إلى نتائجَ استثنائيةٍ."), "إلى نتائجَ استثنائية.")
        self.assertEqual(ps.strip_waqf_diacritics("منذ قرونٍ."), "منذ قرون.")
        self.assertEqual(ps.strip_waqf_diacritics("وحسنِ التَّوْجِيهِ."), "وحسنِ التَّوْجِيه.")
        self.assertEqual(ps.strip_waqf_diacritics("في كل مشروعٍ"), "في كل مشروع")

    def test_strip_waqf_preserves_shadda_and_handles_tanween_before_alef(self):
        # Important #1: preserve consonant shadda on final geminated letter in both Unicode orders
        self.assertEqual(ps.strip_waqf_diacritics("الإبداعُ البشري\u0651\u064f."), "الإبداعُ البشري\u0651.")
        self.assertEqual(ps.strip_waqf_diacritics("الإبداعُ البشري\u064f\u0651."), "الإبداعُ البشري\u0651.")
        self.assertEqual(ps.strip_waqf_diacritics("أمرٌ مُهِم\u0651\u064c."), "أمرٌ مُهِم\u0651.")
        # Important #2: drop accusative tanween before silent final alef / alef maqsura at waqf, keep mid-sentence
        self.assertEqual(ps.strip_waqf_diacritics("تفتح له أبوابًا."), "تفتح له أبوابا.")
        self.assertEqual(ps.strip_waqf_diacritics("كان فتًى."), "كان فتى.")
        self.assertEqual(ps.strip_waqf_diacritics("تفتح له أبوابًا جديدةً."), "تفتح له أبوابًا جديدة.")

    def test_phonon_plan_keeps_targeted_diacritics_and_breath_units(self):
        vid, vcfg = ps.load_voice("phonon_default")
        raw = "الذكاء الاصطناعي لم يعد فكرةً بعيدةً في كتب الخيال، بل أصبح أداةً يوميةً. ونصل إلى نتائجَ استثنائيةٍ."
        plan = ps.build_plan(raw, vid, vcfg, engine="phonon")
        self.assertEqual(plan["engine"], "phonon-40m-ar")
        self.assertEqual(plan["phonon_voice"], "default")
        self.assertEqual(len(plan["segments"]), 1)
        self.assertIn("فكرةً", plan["segments"][0]["text"])
        self.assertIn("نتائجَ", plan["segments"][0]["text"])
        self.assertTrue(plan["segments"][0]["text"].endswith("استثنائية."))

    def test_habibi_plan_unchanged_strips_diacritics_and_chunks_short(self):
        vid, vcfg = ps.load_voice("clartts_calm")
        raw = "الذَّكَاءُ الاصْطِنَاعِيُّ لم يعد فكرة بعيدة في كتب الخيال، بل أصبح أداة يومية نصنع بها أعمالنا بسرعة ودقة أكبر."
        plan = ps.build_plan(raw, vid, vcfg, engine="habibi")
        self.assertEqual(plan["engine"], "habibi-tts-specialized-msa")
        self.assertNotIn("\u064e", plan["segments"][0]["text"])
        self.assertGreaterEqual(len(plan["segments"]), 2)

    def test_engine_voice_inference_and_mismatch(self):
        _, pcfg = ps.load_voice("phonon_default")
        self.assertEqual(ps.resolve_engine(None, pcfg), "phonon")
        with self.assertRaises(SystemExit):
            ps.resolve_engine("habibi", pcfg)

        _, hcfg = ps.load_voice("clartts_calm")
        self.assertEqual(ps.resolve_engine(None, hcfg), "habibi")
        with self.assertRaises(SystemExit):
            ps.resolve_engine("phonon", hcfg)


if __name__ == "__main__":
    unittest.main()
