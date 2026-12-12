import io
import unittest

from src.comment_fetcher import SAMPLE_ARTICLES
from src.moderation import ModerationEngine
from web_app import create_app


class WebAppTests(unittest.TestCase):
    def setUp(self):
        self.engine = ModerationEngine(allow_demo_fallback=True)
        self.app = create_app(engine=self.engine, load_notes=["demo"])
        self.client = self.app.test_client()

    def test_index_and_status(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Sentinel AI", r.data)

        st = self.client.get("/api/status").get_json()
        self.assertTrue(st["is_demo_mode"])
        self.assertEqual(len(st["samples"]), len(SAMPLE_ARTICLES))

    def test_sample_url_scan_enqueues_flagged(self):
        sample_id = next(iter(SAMPLE_ARTICLES))
        resp = self.client.post("/api/scan-url", json={"sample_id": sample_id, "review_threshold": 0.4, "block_threshold": 0.75})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertGreater(data["summary"]["total"], 0)
        self.assertGreater(data["enqueued"], 0)

        q = self.client.get("/api/queue").get_json()
        first_id = q["queue"][0]["id"]
        dec = self.client.post(f"/api/queue/{first_id}/decide", json={"decision": "approve"})
        self.assertEqual(dec.status_code, 200)
        self.assertEqual(len(dec.get_json()["history"]), 1)

    def test_analyze_text_and_stream_batch(self):
        r1 = self.client.post("/api/analyze-text", json={"text": "You are an idiot!"})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.get_json()["item"]["risk_level"], "review")

        r2 = self.client.post("/api/analyze-text", json={"text": "Thanks for the helpful post!"})
        self.assertEqual(r2.get_json()["item"]["risk_level"], "safe")

        r3 = self.client.post("/api/stream-batch", json={"count": 3})
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(len(r3.get_json()["items"]), 3)

    def test_scan_csv_and_evaluation(self):
        csv_bytes = b"comment_text\nGreat article!\nYou are a stupid idiot moron!\n"
        resp = self.client.post(
            "/api/scan-csv",
            data={"file": (io.BytesIO(csv_bytes), "test.csv"), "max_rows": "10"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["summary"]["total"], 2)
        self.assertEqual(data["text_column"], "comment_text")

        ev = self.client.get("/api/evaluation")
        self.assertEqual(ev.status_code, 200)
        self.assertGreaterEqual(len(ev.get_json()["metrics"]), 1)


if __name__ == "__main__":
    unittest.main()
