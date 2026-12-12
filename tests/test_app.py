"""Streamlit proactive dashboard tested with a stub `streamlit` module."""
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


class _Ctx:
    def __init__(self, st, name="ctx"):
        self._st = st
        self._name = name

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


def make_stub():
    st = types.ModuleType("streamlit")
    st.calls = []
    st.session_state = {}
    st.sidebar = _Ctx(st, "sidebar")

    def rec(name, ret=None):
        def f(*a, **k):
            st.calls.append((name, a, k))
            return ret
        return f

    for n in (
        "set_page_config", "title", "subheader", "caption", "markdown", "error",
        "info", "success", "warning", "progress", "divider", "metric", "toast",
        "bar_chart", "dataframe", "image", "json", "download_button", "rerun",
    ):
        setattr(st, n, rec(n))

    st.text_input = lambda *a, **k: ""
    st.text_area = lambda *a, **k: ""
    st.number_input = lambda *a, value=25, **k: value
    st.button = lambda *a, **k: False
    st.form_submit_button = lambda *a, **k: False
    st.checkbox = lambda *a, value=False, **k: value
    st.slider = lambda *a, value=0.5, **k: value
    st.selectbox = lambda label, options=(), **k: options[0] if options else None
    st.multiselect = lambda label, options=(), default=None, **k: list(default or [])
    st.file_uploader = lambda *a, **k: None
    st.form = lambda *a, **k: _Ctx(st, "form")
    st.spinner = lambda *a, **k: _Ctx(st, "spinner")
    st.expander = lambda *a, **k: _Ctx(st, "expander")
    st.tabs = lambda labels: [_Ctx(st, f"tab:{lbl}") for lbl in labels]
    st.columns = lambda spec: [_Ctx(st, "col") for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.cache_resource = lambda *a, **k: (lambda fn: fn)
    return st


class AppTests(unittest.TestCase):
    def run_app(self, stub, model_dir, baseline_path, results_dir):
        with mock.patch.dict(sys.modules, {"streamlit": stub}), \
                mock.patch("src.config.DISTILBERT_DIR", Path(model_dir)), \
                mock.patch("src.config.BASELINE_PATH", Path(baseline_path)), \
                mock.patch("src.config.RESULTS_DIR", Path(results_dir)):
            runpy.run_path(str(ROOT / "app.py"))

    def test_demo_mode_renders_all_tabs_without_models(self):
        stub = make_stub()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            self.run_app(stub, t / "no_bert", t / "no_base.joblib", t / "no_results")
        markdowns = " ".join(str(c[1][0]) for c in stub.calls if c[0] == "markdown" and c[1])
        self.assertIn("AI Content Moderation Hub", markdowns)
        self.assertIn("Demo Heuristic Mode", markdowns)
        warnings = [c[1][0] for c in stub.calls if c[0] == "warning"]
        self.assertTrue(any("Demo Heuristic" in w for w in warnings), warnings)


if __name__ == "__main__":
    unittest.main()
