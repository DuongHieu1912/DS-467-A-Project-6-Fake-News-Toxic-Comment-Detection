import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

from src import download_data
from src.config import DATASET_URL
from tests.helpers import make_raw_df


class FakeResponse:
    def __init__(self, payload: bytes, fail=False):
        self.payload, self.fail = payload, fail

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self.fail:
            raise requests.HTTPError("404")

    def iter_content(self, chunk_size=0):
        yield self.payload[:100]
        yield self.payload[100:]


class DownloadTests(unittest.TestCase):
    def test_url_points_to_verified_mirror(self):
        self.assertIn("jhan21/jigsaw-toxic-comment-classification", DATASET_URL)
        self.assertTrue(DATASET_URL.endswith("/train.csv"))

    def test_validate_raw_ok_and_bad_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.csv"
            make_raw_df(30).to_csv(good, index=False)
            self.assertEqual(download_data.validate_raw(good, expected_rows=30)["rows"], 30)
            bad = Path(tmp) / "bad.csv"
            make_raw_df(30).drop(columns=["threat"]).to_csv(bad, index=False)
            with self.assertRaises(ValueError):
                download_data.validate_raw(bad)

    def test_download_with_mocked_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "raw" / "train.csv"
            payload = make_raw_df(40).to_csv(index=False).encode()
            with mock.patch("requests.get", return_value=FakeResponse(payload)) as m:
                download_data.ensure_raw_data(dest)
            m.assert_called_once()
            self.assertTrue(dest.exists())
            self.assertFalse(dest.with_suffix(".csv.part").exists())

    def test_http_error_gives_helpful_message_and_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "train.csv"
            with mock.patch("requests.get", return_value=FakeResponse(b"", fail=True)):
                with self.assertRaises(RuntimeError) as ctx:
                    download_data.ensure_raw_data(dest)
            self.assertIn("--from-file", str(ctx.exception))
            self.assertFalse(dest.exists())

    def test_from_file_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "kaggle.csv"
            make_raw_df(20).to_csv(src, index=False)
            dest = Path(tmp) / "data" / "train.csv"
            self.assertEqual(download_data.main(["--from-file", str(src), "--out", str(dest)]), 0)
            self.assertTrue(dest.exists())


if __name__ == "__main__":
    unittest.main()
