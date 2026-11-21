"""Streamlit app tested with a stub `streamlit` module (real streamlit may not be installed)."""
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def make_stub(button_clicked=False, text=""):
    st = types.ModuleType("streamlit")
    st.calls = []

    def rec(name):
        def f(*a, **k):
            st.calls.append((name, a, k))
            return None
        return f

    for n in ("set_page_config", "title", "caption", "error", "info", "success", "warning", "progress"):
        setattr(st, n, rec(n))
    st.text_area = lambda *a, **k: text
    st.button = lambda *a, **k: button_clicked
    st.cache_resource = lambda *a, **k: (lambda fn: fn)
    return st


class AppTests(unittest.TestCase):
    def run_app(self, stub, model_dir):
        with mock.patch.dict(sys.modules, {"streamlit": stub}), \
                mock.patch("src.config.DISTILBERT_DIR", Path(model_dir)):
            runpy.run_path(str(ROOT / "app.py"))

    def test_missing_model_shows_helpful_error(self):
        stub = make_stub()
        with tempfile.TemporaryDirectory() as tmp:
            self.run_app(stub, Path(tmp) / "none")
        errors = [c for c in stub.calls if c[0] == "error"]
        self.assertEqual(len(errors), 1)
        self.assertIn("src.train_distilbert", errors[0][1][0])
        self.assertNotIn("text_area", [c[0] for c in stub.calls])

    def test_loaded_model_flow_with_fake_classifier(self):
        class Fake:
            def predict_proba(self, texts):
                return [0.92]
        stub = make_stub(button_clicked=True, text="you idiot")
        with mock.patch("src.inference.DistilBertClassifier", return_value=Fake()):
            self.run_app(stub, ROOT)
        msgs = [c[1][0] for c in stub.calls if c[0] == "error"]
        self.assertTrue(any("Toxic" in m and "92.0%" in m for m in msgs), msgs)

    def test_non_toxic_result(self):
        class Fake:
            def predict_proba(self, texts):
                return [0.10]
        stub = make_stub(button_clicked=True, text="thanks!")
        with mock.patch("src.inference.DistilBertClassifier", return_value=Fake()):
            self.run_app(stub, ROOT)
        msgs = [c[1][0] for c in stub.calls if c[0] == "success"]
        self.assertTrue(any("Non-toxic" in m and "90.0%" in m for m in msgs), msgs)


if __name__ == "__main__":
    unittest.main()
