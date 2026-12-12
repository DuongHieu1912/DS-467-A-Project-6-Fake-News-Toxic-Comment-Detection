import unittest
from unittest import mock

import requests

from src import comment_fetcher as cf


class _MockResp:
    def __init__(self, status_code=200, text="", json_data=None, content_type="application/json"):
        self.status_code = status_code
        self.text = text
        self._json = json_data
        self.content = text.encode("utf-8") if text else b"{}"
        self.headers = {"content-type": content_type}

    def json(self):
        return self._json


class CommentFetcherTests(unittest.TestCase):
    def test_validate_url_and_detect_platform(self):
        with self.assertRaises(cf.CommentFetchError):
            cf.validate_url("ftp://example.com/file")
        with self.assertRaises(cf.CommentFetchError):
            cf.validate_url("")
        self.assertEqual(cf.detect_platform("https://news.ycombinator.com/item?id=12345"), "hacker_news")
        self.assertEqual(cf.detect_platform("https://www.reddit.com/r/python/comments/abc/title/"), "reddit")
        self.assertEqual(cf.detect_platform("https://en.wikipedia.org/wiki/Talk:Python"), "wikipedia_talk")
        self.assertEqual(cf.detect_platform("https://example.com/article"), "generic_html")

    def test_fetch_hacker_news(self):
        payload = {
            "title": "Show HN: Demo",
            "children": [
                {"author": "alice", "text": "<p>Great project, really clean code!</p>", "children": []},
                {"author": "bob", "text": "You are an idiot if you disagree.", "children": []},
            ],
        }
        with mock.patch("src.comment_fetcher.requests.get", return_value=_MockResp(json_data=payload)):
            res = cf.extract_comments_from_url("https://news.ycombinator.com/item?id=999")
        self.assertEqual(res.source_type, "hacker_news")
        self.assertEqual(len(res.comments), 2)
        self.assertEqual(res.comments[0].author, "alice")
        self.assertNotIn("<p>", res.comments[0].text)

    def test_fetch_reddit(self):
        payload = [
            {"data": {"children": [{"data": {"title": "Reddit Thread"}}]}},
            {
                "data": {
                    "children": [
                        {"kind": "t1", "data": {"author": "u1", "body": "Helpful comment here!", "replies": ""}},
                        {"kind": "t1", "data": {"author": "u2", "body": "[deleted]", "replies": ""}},
                    ]
                }
            },
        ]
        with mock.patch("src.comment_fetcher.requests.get", return_value=_MockResp(json_data=payload)):
            res = cf.extract_comments_from_url("https://www.reddit.com/r/ml/comments/xyz/test/")
        self.assertEqual(res.source_type, "reddit")
        self.assertEqual(len(res.comments), 1)
        self.assertEqual(res.comments[0].text, "Helpful comment here!")

    def test_fetch_generic_html_comment_blocks(self):
        html_doc = """
        <html><head><title>Blog Post</title></head><body>
          <div class="comment-body">This is a very thoughtful discussion about AI safety.</div>
          <div class="comment-body">Stop posting garbage you stupid troll!</div>
          <p>Short unrelated paragraph text inside the main blog post.</p>
        </body></html>
        """
        resp = _MockResp(text=html_doc, content_type="text/html; charset=utf-8")
        with mock.patch("src.comment_fetcher.requests.get", return_value=resp):
            res = cf.extract_comments_from_url("https://example.com/blog/ai")
        self.assertEqual(res.source_type, "html_comments")
        self.assertEqual(res.title, "Blog Post")
        self.assertEqual(len(res.comments), 2)

    def test_blocks_and_captcha_raise_clean_error(self):
        with mock.patch("src.comment_fetcher.requests.get", return_value=_MockResp(status_code=403, text="Forbidden")):
            with self.assertRaises(cf.CommentFetchError) as ctx:
                cf.extract_comments_from_url("https://example.com/private")
        self.assertIn("403", str(ctx.exception))

        captcha_html = "<html><body>Please verify you are human (g-recaptcha)</body></html>"
        resp = _MockResp(text=captcha_html, content_type="text/html")
        with mock.patch("src.comment_fetcher.requests.get", return_value=resp):
            with self.assertRaises(cf.CommentFetchError) as ctx2:
                cf.extract_comments_from_url("https://example.com/gated")
        self.assertIn("CAPTCHA", str(ctx2.exception))

    def test_network_error_wrapped(self):
        with mock.patch("src.comment_fetcher.requests.get", side_effect=requests.ConnectionError("boom")):
            with self.assertRaises(cf.CommentFetchError):
                cf.extract_comments_from_url("https://example.com/down")

    def test_sample_articles_available(self):
        self.assertGreaterEqual(len(cf.SAMPLE_ARTICLES), 3)
        for info in cf.SAMPLE_ARTICLES.values():
            self.assertGreater(len(info["comments"]), 0)


if __name__ == "__main__":
    unittest.main()
