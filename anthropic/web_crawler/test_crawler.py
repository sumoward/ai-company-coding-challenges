import threading
import time
import unittest
from collections import Counter

from crawler import crawl_concurrent, crawl_sync, normalize_url


class TestWebCrawler(unittest.TestCase):
    def setUp(self):
        self.graph = {
            "https://example.com/": [
                "https://example.com/a#section1",
                "https://EXAMPLE.COM/b",
                "/c",
                "https://other.com/external",
                "mailto:test@example.com",
            ],
            "https://example.com/a": [
                "https://example.com/a#section2",
                "https://example.com/d",
                "https://sub.example.com/nope",
            ],
            "https://example.com/b": ["https://example.com/d", "https://example.com/broken"],
            "https://example.com/c": ["https://example.com/"],
            "https://example.com/d": ["https://example.com/e"],
            "https://example.com/e": [],
        }

    def _make_fetcher(self, delay: float = 0.0):
        lock = threading.Lock()
        calls: Counter[str] = Counter()

        def get_urls(url: str) -> list[str]:
            if delay:
                time.sleep(delay)
            with lock:
                calls[url] += 1
            if url.endswith("/broken"):
                raise RuntimeError("HTTP 500")
            return self.graph.get(url, [])

        return get_urls, calls

    def test_normalize_url(self):
        self.assertEqual(
            normalize_url("HTTPS://Example.COM/foo#bar"),
            "https://example.com/foo",
        )
        self.assertEqual(
            normalize_url("/rel", base_url="https://example.com/a/b"),
            "https://example.com/rel",
        )
        self.assertIsNone(normalize_url("javascript:void(0)"))

    def test_sync_crawler(self):
        get_urls, calls = self._make_fetcher()
        result = crawl_sync("https://example.com", get_urls)
        expected = {
            "https://example.com/",
            "https://example.com/a",
            "https://example.com/b",
            "https://example.com/c",
            "https://example.com/d",
            "https://example.com/e",
            "https://example.com/broken",
        }
        self.assertEqual(result, expected)
        self.assertTrue(all(count == 1 for count in calls.values()))

    def test_concurrent_crawler_no_duplicate_fetches(self):
        get_urls, calls = self._make_fetcher(delay=0.01)
        result = crawl_concurrent("https://example.com", get_urls, max_workers=4)
        expected = {
            "https://example.com/",
            "https://example.com/a",
            "https://example.com/b",
            "https://example.com/c",
            "https://example.com/d",
            "https://example.com/e",
            "https://example.com/broken",
        }
        self.assertEqual(result, expected)
        self.assertTrue(all(count == 1 for count in calls.values()))

    def test_max_pages_limit(self):
        get_urls, _ = self._make_fetcher()
        result = crawl_concurrent("https://example.com", get_urls, max_workers=4, max_pages=3)
        self.assertEqual(len(result), 3)


if __name__ == "__main__":
    unittest.main()
