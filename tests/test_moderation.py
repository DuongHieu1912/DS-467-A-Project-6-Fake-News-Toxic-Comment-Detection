import unittest

import numpy as np

from src import moderation


class FakeDistilBert:
    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, texts):
        return self._probs[: len(texts)]


class FakeBaseline:
    def __init__(self, probs):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, texts):
        p = self._probs[: len(texts)]
        return np.column_stack([1.0 - p, p])


class ModerationTests(unittest.TestCase):
    def test_classify_risk_three_tiers(self):
        self.assertEqual(moderation.classify_risk(0.10, 0.4, 0.75)[0], "safe")
        self.assertEqual(moderation.classify_risk(0.40, 0.4, 0.75)[0], "review")
        self.assertEqual(moderation.classify_risk(0.75, 0.4, 0.75)[0], "block")
        # Swapped thresholds still work sensibly
        self.assertEqual(moderation.classify_risk(0.50, 0.8, 0.3)[0], "review")

    def test_detect_identity_groups_whole_word(self):
        self.assertIn("muslim/islam", moderation.detect_identity_groups("The Muslim community center"))
        self.assertIn("gay/lesbian/bisexual", moderation.detect_identity_groups("Debate on gay rights"))
        self.assertEqual(moderation.detect_identity_groups("Good morning everyone"), [])

    def test_highlight_text_escapes_html_and_marks_tokens(self):
        out = moderation.highlight_text_html(
            "<b>you idiot</b> talking about muslim history",
            trigger_terms=["idiot"],
            identity_groups=["muslim/islam"],
        )
        self.assertIn("&lt;b&gt;", out)
        self.assertIn("tok-toxic", out)
        self.assertIn("tok-identity", out)

    def test_engine_compare_mode_and_bias_watch(self):
        eng = moderation.ModerationEngine(
            distilbert=FakeDistilBert([0.12, 0.55, 0.91]),
            baseline=FakeBaseline([0.20, 0.80, 0.88]),
        )
        results = eng.predict_batch(
            [
                "Thanks for the helpful edit!",
                "This muslim history article is controversial",
                "You are an idiot, shut up!",
            ],
            mode="compare",
            review_threshold=0.40,
            block_threshold=0.75,
        )
        self.assertEqual([r.risk_level for r in results], ["safe", "review", "block"])
        self.assertFalse(results[0].bias_watch)
        self.assertTrue(results[1].bias_watch)
        self.assertAlmostEqual(results[1].distilbert_prob, 0.55)
        self.assertAlmostEqual(results[1].baseline_prob, 0.80)
        self.assertIn("idiot", results[2].trigger_terms)

    def test_engine_demo_fallback(self):
        eng = moderation.ModerationEngine(allow_demo_fallback=True)
        self.assertTrue(eng.is_demo_mode)
        res = eng.predict_batch(["Thank you!", "You are a stupid idiot!"])
        self.assertLess(res[0].p_toxic, res[1].p_toxic)
        self.assertEqual(res[0].model_used, "demo")


if __name__ == "__main__":
    unittest.main()
