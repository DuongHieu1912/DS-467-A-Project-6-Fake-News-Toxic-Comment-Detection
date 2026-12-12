"""Extract comments from public article / discussion URLs for proactive moderation.

Supported sources (using clean, documented public endpoints — never bypassing
authentication, CAPTCHAs, or anti-bot restrictions):
  * Hacker News item URLs (https://news.ycombinator.com/item?id=...)
  * Reddit post URLs (https://www.reddit.com/r/.../comments/...)
  * Wikipedia Talk page URLs (https://en.wikipedia.org/wiki/Talk:...)
  * Generic HTML article pages (comment-like blocks, falling back to paragraphs)
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote, urlparse

import requests

USER_AGENT = "DS467A-ToxicCommentModeration/1.0 (Academic Course Project)"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB cap to keep UI responsive


@dataclass
class FetchedComment:
    """A single comment extracted from an article or discussion URL."""

    text: str
    author: str = "Anonymous"
    source_meta: str = ""


@dataclass
class FetchResult:
    """Structured result returned by `extract_comments_from_url`."""

    url: str
    title: str
    source_type: str  # "hacker_news" | "reddit" | "wikipedia_talk" | "html_comments" | "html_article" | "sample"
    comments: list[FetchedComment] = field(default_factory=list)
    note: str = ""


class CommentFetchError(RuntimeError):
    """Raised when comments cannot be retrieved safely from a URL."""


# Pre-loaded sample article threads so demos work reliably even offline.
SAMPLE_ARTICLES: dict[str, dict] = {
    "Tech News: AI Moderation Debate": {
        "url": "https://news.ycombinator.com/item?id=sample-ai-mod",
        "title": "Should social platforms deploy automated AI comment moderation?",
        "source_type": "sample",
        "comments": [
            FetchedComment("Great article! Human-in-the-loop review seems far safer than blind auto-banning.", "alex_dev"),
            FetchedComment("You are an idiot if you think censorship solves anything, shut up you moron!", "angry_anon"),
            FetchedComment("The muslim community center hosted a really constructive digital safety workshop last week.", "sara_k"),
            FetchedComment("People discussing gay rights in online forums often get unfairly flagged by naive filters.", "m_chen"),
            FetchedComment("This proposal is absolute garbage and the authors are pathetic losers.", "troll_99"),
            FetchedComment("I disagree with the main thesis, mainly because smaller platforms lack moderation budgets.", "linh_ng"),
            FetchedComment("Go to hell you stupid fool, nobody wants your useless opinion here!", "rage_bot"),
            FetchedComment("Could you share the benchmark dataset link mentioned in paragraph three?", "wiki_reader"),
            FetchedComment("There is a controversial problem with how some filters misclassify black and white phrasing.", "research_jo"),
            FetchedComment("Thanks for publishing a balanced comparison of precision and recall trade-offs.", "dr_taylor"),
        ],
    },
    "Wikipedia Talk: History Article Edit": {
        "url": "https://en.wikipedia.org/wiki/Talk:Sample_History_Article",
        "title": "Talk: Neutral Point of View dispute on section 2",
        "source_type": "sample",
        "comments": [
            FetchedComment("Please cite a reliable secondary source before reverting the paragraph.", "Editor_Jane"),
            FetchedComment("Stop vandalizing this page you dumb jerk, I hate you and your edits!", "HotHead42"),
            FetchedComment("I added references covering both jewish and christian historical perspectives from 1950.", "Historian_B"),
            FetchedComment("Thank you for checking the archive links and fixing the formatting.", "CleanUpBot"),
            FetchedComment("What a disgusting useless idiot, go die in a hole!", "BannedUserX"),
            FetchedComment("I think the tone in paragraph 4 still sounds slightly biased against women in science.", "Reviewer_M"),
            FetchedComment("Agreed, let's keep the wording strictly encyclopedic and neutral.", "Admin_Sam"),
        ],
    },
    "Community Forum: Open Source Release": {
        "url": "https://www.reddit.com/r/opensource/comments/sample_release/",
        "title": "We just released v2.0 of our lightweight NLP moderation toolkit!",
        "source_type": "sample",
        "comments": [
            FetchedComment("Congrats on the release! The dynamic batching speedup looks awesome.", "py_fan"),
            FetchedComment("This code is trash and you are a complete fraud who stole everything.", "hater_01"),
            FetchedComment("Have you tested latency on CPU-only machines for classroom demos?", "student_vn"),
            FetchedComment("I strongly recommend adding threshold calibration on the validation split.", "ml_lead"),
            FetchedComment("Damn, you people are stupid clowns if you call this production ready.", "snarky_joe"),
            FetchedComment("Love that you included bias auditing instead of reporting accuracy alone.", "ethics_lab"),
        ],
    },
}


def validate_url(url: str) -> str:
    """Validate and normalize an http/https URL."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise CommentFetchError("Vui lòng nhập đường dẫn bài viết (http:// hoặc https://).")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise CommentFetchError("URL không hợp lệ. Vui lòng nhập link đầy đủ bắt đầu bằng http:// hoặc https://.")
    return cleaned


def _strip_tags(raw_html: str) -> str:
    """Remove HTML tags and decode entities into clean single-line text."""
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw_html)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def detect_platform(url: str) -> str:
    """Identify supported public platforms from a URL."""
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("old.")
    if host == "news.ycombinator.com" and "/item" in parsed.path:
        return "hacker_news"
    if host.endswith("reddit.com") and "/comments/" in parsed.path:
        return "reddit"
    if host.endswith("wikipedia.org") and ("/wiki/talk:" in parsed.path.lower() or "talk:" in parsed.query.lower()):
        return "wikipedia_talk"
    return "generic_html"


def _fetch_hacker_news(url: str, max_comments: int, timeout: int) -> FetchResult:
    qs = parse_qs(urlparse(url).query)
    item_id = (qs.get("id") or [None])[0]
    if not item_id or not item_id.isdigit():
        raise CommentFetchError("Link Hacker News không có tham số `id` hợp lệ.")
    api_url = f"https://hn.algolia.com/api/v1/items/{item_id}"
    resp = _safe_get(api_url, timeout=timeout)
    data = resp.json()
    title = data.get("title") or f"Hacker News Item #{item_id}"
    comments: list[FetchedComment] = []

    def _walk(node: dict) -> None:
        if len(comments) >= max_comments:
            return
        for child in node.get("children") or []:
            if len(comments) >= max_comments:
                break
            raw_text = child.get("text") or ""
            clean = _strip_tags(raw_text)
            if len(clean) >= 8:
                comments.append(FetchedComment(text=clean, author=child.get("author") or "hn_user"))
            _walk(child)

    _walk(data)
    return FetchResult(
        url=url,
        title=title,
        source_type="hacker_news",
        comments=comments,
        note="Lấy qua Hacker News Algolia Public API.",
    )


def _fetch_reddit(url: str, max_comments: int, timeout: int) -> FetchResult:
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    json_url = f"https://www.reddit.com{path}.json?limit={max_comments}"
    resp = _safe_get(json_url, timeout=timeout)
    payload = resp.json()
    if not isinstance(payload, list) or len(payload) < 2:
        raise CommentFetchError("Phản hồi từ Reddit không đúng định dạng bài viết.")

    post_data = payload[0].get("data", {}).get("children", [{}])[0].get("data", {})
    title = post_data.get("title") or "Reddit Post"
    comments: list[FetchedComment] = []

    def _walk_listing(children: list[dict]) -> None:
        for child in children:
            if len(comments) >= max_comments:
                break
            if child.get("kind") != "t1":
                continue
            cdata = child.get("data", {})
            body = re.sub(r"\s+", " ", (cdata.get("body") or "").strip())
            if body and body not in ("[deleted]", "[removed]") and len(body) >= 5:
                comments.append(FetchedComment(text=body, author=cdata.get("author") or "redditor"))
            replies = cdata.get("replies")
            if isinstance(replies, dict):
                _walk_listing(replies.get("data", {}).get("children", []))

    _walk_listing(payload[1].get("data", {}).get("children", []))
    return FetchResult(
        url=url,
        title=title,
        source_type="reddit",
        comments=comments,
        note="Lấy qua endpoint JSON công khai của Reddit.",
    )


def _fetch_wikipedia_talk(url: str, max_comments: int, timeout: int) -> FetchResult:
    parsed = urlparse(url)
    host = parsed.netloc
    if parsed.path.startswith("/wiki/"):
        page_title = parsed.path.removeprefix("/wiki/")
    else:
        page_title = (parse_qs(parsed.query).get("title") or [""])[0]
    if not page_title:
        raise CommentFetchError("Không xác định được tên trang Wikipedia Talk từ URL.")

    api_url = f"https://{host}/w/api.php?action=parse&page={quote(page_title)}&prop=text&format=json"
    resp = _safe_get(api_url, timeout=timeout)
    data = resp.json()
    if "error" in data:
        raise CommentFetchError(f"Wikipedia API báo lỗi: {data['error'].get('info', 'unknown error')}")

    raw_html = data.get("parse", {}).get("text", {}).get("*", "")
    title = data.get("parse", {}).get("title") or page_title
    extracted = _extract_html_blocks(raw_html, prefer_comments=False, max_items=max_comments)
    comments = [FetchedComment(text=t, author="wiki_editor") for t in extracted]
    return FetchResult(
        url=url,
        title=title,
        source_type="wikipedia_talk",
        comments=comments,
        note="Lấy qua MediaWiki Public API (cùng domain với bộ dữ liệu Jigsaw).",
    )


class _CommentHTMLParser(HTMLParser):
    """Lightweight HTML parser that captures text from comment containers and paragraphs."""

    COMMENT_HINTS = ("comment", "reply", "review", "message", "discussion", "feedback")
    SKIP_TAGS = {"script", "style", "noscript", "svg", "header", "footer", "nav"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self._capture_stack: list[tuple[str, bool]] = []  # (tag, is_comment_block)
        self._current_parts: list[str] = []
        self.comment_blocks: list[str] = []
        self.paragraph_blocks: list[str] = []

    def _is_comment_attr(self, attrs: list[tuple[str, str | None]]) -> bool:
        for k, v in attrs:
            if k in ("class", "id", "data-testid") and v:
                low = v.lower()
                if any(hint in low for hint in self.COMMENT_HINTS):
                    return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag == "title":
            self._in_title = True
        if tag in ("p", "li", "div", "article", "blockquote"):
            is_comment = self._is_comment_attr(attrs)
            if is_comment or tag in ("p", "blockquote"):
                if not self._capture_stack:
                    self._current_parts = []
                self._capture_stack.append((tag, is_comment))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tag == "title":
            self._in_title = False
        if self._capture_stack and self._capture_stack[-1][0] == tag:
            _, is_comment = self._capture_stack.pop()
            if not self._capture_stack:
                text = re.sub(r"\s+", " ", " ".join(self._current_parts)).strip()
                if 20 <= len(text) <= 1500:
                    if is_comment:
                        self.comment_blocks.append(text)
                    else:
                        self.paragraph_blocks.append(text)
                self._current_parts = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._capture_stack:
            self._current_parts.append(data)


def _extract_html_blocks(raw_html: str, prefer_comments: bool = True, max_items: int = 30) -> list[str]:
    parser = _CommentHTMLParser()
    parser.feed(raw_html)
    candidates = parser.comment_blocks if (prefer_comments and len(parser.comment_blocks) >= 2) else parser.paragraph_blocks
    seen: set[str] = set()
    unique: list[str] = []
    for txt in candidates:
        key = txt.lower()
        if key not in seen:
            seen.add(key)
            unique.append(txt)
        if len(unique) >= max_items:
            break
    return unique


def _fetch_generic_html(url: str, max_comments: int, timeout: int) -> FetchResult:
    resp = _safe_get(url, timeout=timeout)
    content_type = resp.headers.get("content-type", "").lower()
    if "html" not in content_type and "text" not in content_type:
        raise CommentFetchError(f"Đường dẫn không phải trang HTML/văn bản ({content_type or 'unknown'}).")

    raw_html = resp.text
    # Detect obvious bot/CAPTCHA pages without attempting to bypass them.
    low = raw_html[:5000].lower()
    if any(marker in low for marker in ("cf-browser-verification", "captcha-delivery", "verify you are human", "g-recaptcha")):
        raise CommentFetchError(
            "Trang web đang bật kiểm tra chống bot / CAPTCHA. "
            "Hệ thống không vượt qua rào chắn này — vui lòng sao chép bình luận hoặc tải file CSV để quét."
        )

    parser = _CommentHTMLParser()
    parser.feed(raw_html)
    title = re.sub(r"\s+", " ", " ".join(parser.title_parts)).strip() or urlparse(url).netloc

    if len(parser.comment_blocks) >= 2:
        items = _dedupe(parser.comment_blocks, max_comments)
        source_type = "html_comments"
        note = "Phát hiện tự động các khối bình luận trong HTML."
    else:
        items = _dedupe(parser.paragraph_blocks, max_comments)
        source_type = "html_article"
        note = (
            "Không tìm thấy khu vực bình luận tĩnh (có thể trang tải bằng JavaScript). "
            "Đã trích xuất các đoạn văn chính của bài viết để quét minh họa."
        )

    return FetchResult(
        url=url,
        title=title,
        source_type=source_type,
        comments=[FetchedComment(text=t, author="web_user") for t in items],
        note=note,
    )


def _dedupe(items: list[str], max_items: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
        if len(out) >= max_items:
            break
    return out


def _safe_get(url: str, timeout: int = 15) -> requests.Response:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json,text/html;q=0.9,*/*;q=0.5"}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        raise CommentFetchError(
            f"Không thể kết nối tới URL ({exc}). Bạn có thể thử bài viết mẫu hoặc dán bình luận / upload CSV."
        ) from exc

    if resp.status_code in (401, 403, 429):
        raise CommentFetchError(
            f"Trang web từ chối truy cập tự động (HTTP {resp.status_code}). "
            "Vui lòng dán bình luận thủ công hoặc tải file CSV để quét."
        )
    if resp.status_code >= 400:
        raise CommentFetchError(f"Không tải được bài viết (HTTP {resp.status_code}).")
    if len(resp.content) > MAX_RESPONSE_BYTES:
        raise CommentFetchError("Trang web quá lớn (>2 MB), vui lòng chọn bài viết ngắn hơn hoặc dùng CSV.")
    return resp


def extract_comments_from_url(url: str, max_comments: int = 30, timeout: int = 15) -> FetchResult:
    """Validate URL, dispatch to the right extractor, and return extracted comments."""
    cleaned = validate_url(url)
    platform = detect_platform(cleaned)
    if platform == "hacker_news":
        result = _fetch_hacker_news(cleaned, max_comments=max_comments, timeout=timeout)
    elif platform == "reddit":
        result = _fetch_reddit(cleaned, max_comments=max_comments, timeout=timeout)
    elif platform == "wikipedia_talk":
        result = _fetch_wikipedia_talk(cleaned, max_comments=max_comments, timeout=timeout)
    else:
        result = _fetch_generic_html(cleaned, max_comments=max_comments, timeout=timeout)

    if not result.comments:
        raise CommentFetchError(
            "Không trích xuất được bình luận nào từ đường dẫn này (trang có thể tải nội dung bằng JavaScript). "
            "Hãy thử link Hacker News / Wikipedia Talk / Reddit công khai, hoặc dán text / upload CSV."
        )
    return result
