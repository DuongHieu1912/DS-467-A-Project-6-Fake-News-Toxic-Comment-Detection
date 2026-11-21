"""End-to-end pipeline on synthetic data (baseline path) + consistency of README commands with the CLIs."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src import config, download_data, evaluate, preprocess, train_baseline
from tests.helpers import make_raw_df

ROOT = Path(__file__).resolve().parents[1]


class IntegrationTests(unittest.TestCase):
    def test_full_baseline_pipeline_via_cli_entrypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw, proc = tmp / "raw" / "train.csv", tmp / "processed"
            model, results = tmp / "models" / "tfidf_logreg.joblib", tmp / "results"
            raw.parent.mkdir(parents=True)
            make_raw_df(500, toxic_rate=0.2).to_csv(raw, index=False)

            self.assertEqual(download_data.main(["--out", str(raw)]), 0)  # present -> validate only
            self.assertEqual(preprocess.main(["--raw", str(raw), "--out-dir", str(proc)]), 0)
            self.assertEqual(train_baseline.main(["--data-dir", str(proc), "--out", str(model)]), 0)
            # DistilBERT dir intentionally absent: evaluate must warn and continue with the baseline only
            rc = evaluate.main(["--data-dir", str(proc), "--baseline-path", str(model),
                                "--distilbert-dir", str(tmp / "no_such_dir"), "--results-dir", str(results)])
            self.assertEqual(rc, 0)
            comp = pd.read_csv(results / "comparison.csv")
            self.assertEqual(comp["model"].tolist(), ["baseline"])
            self.assertGreater(comp.loc[0, "macro_f1"], 0.8)
            self.assertTrue((results / "errors" / "baseline_misclassified.csv").exists())

    def test_cli_errors_when_inputs_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.assertEqual(preprocess.main(["--raw", str(tmp / "x.csv"), "--out-dir", str(tmp)]), 1)
            self.assertEqual(train_baseline.main(["--data-dir", str(tmp)]), 1)
            self.assertEqual(evaluate.main(["--data-dir", str(tmp), "--results-dir", str(tmp / "r")]), 1)

    def test_default_paths_are_consistent(self):
        self.assertEqual(config.PROCESSED_DIR.parent, config.RAW_PATH.parent.parent)
        self.assertEqual(config.BASELINE_PATH.suffix, ".joblib")
        for p in (config.RAW_PATH, config.PROCESSED_DIR, config.BASELINE_PATH, config.DISTILBERT_DIR,
                  config.RESULTS_DIR):
            self.assertTrue(str(p).startswith(str(config.ROOT)))

    def test_readme_commands_match_real_clis(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        commands = [ln.strip() for ln in readme.splitlines()
                    if ln.strip().startswith(("python -m src.", "streamlit run"))]
        self.assertGreaterEqual(len(commands), 5)
        for cmd in commands:
            if cmd.startswith("streamlit run"):
                self.assertTrue((ROOT / cmd.split()[2]).exists(), cmd)
                continue
            module = cmd.split()[2]
            out = subprocess.run([sys.executable, "-m", module, "--help"], cwd=ROOT,
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, f"{cmd}\n{out.stderr}")
            for flag in re.findall(r"(--[a-z][a-z-]*)", cmd):
                self.assertIn(flag, out.stdout, f"{flag} not supported by {module}")


if __name__ == "__main__":
    unittest.main()
