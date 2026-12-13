# Anthropic — Same-Domain Web Crawler (Sync & Concurrent)

- **Source**: Publicly reported Anthropic SWE live coding challenge
- **Code**: `anthropic/web_crawler/crawler.py`
- **Tests**: `anthropic/web_crawler/test_crawler.py` (4/4 passing)

---

## Problem Summary

Given a `start_url` and a `get_urls(url)` fetcher, discover all reachable pages on the **exact same hostname**, normalizing URLs (stripping `#fragment`, resolving relative links, case-normalizing scheme/host), never fetching any URL more than once, and scaling from synchronous BFS to a bounded concurrent thread pool.

---

## Solution Architecture

- `normalize_url(url, base_url)`: Resolves relative URLs with `urljoin`, strips fragments via `urldefrag`, filters to `http`/`https`, lowercases scheme and hostname, and normalizes empty paths to `/`.
- `crawl_sync`: Standard BFS with `deque` and a `visited` set (marking URLs visited **on enqueue**, not on dequeue).
- `crawl_concurrent`: Uses `ThreadPoolExecutor` with a single coordinator loop calling `concurrent.futures.wait(..., return_when=FIRST_COMPLETED)`. Because only the coordinator thread mutates `visited` and submits new futures, deduplication is race-free without fine-grained locking, and failed fetches are caught without aborting the crawl.

---

## Engineering Lessons Learned

- **Mark visited on enqueue, not on completion**: Marking on completion allows duplicate concurrent fetches of the same URL when two pages link to it simultaneously.
- **Coordinator-owned state simplifies concurrency**: Keeping `visited` owned exclusively by the main event/wait loop eliminates lock contention and subtle check-then-act race conditions while workers perform blocking I/O in parallel.
- **Subdomain vs exact hostname**: `sub.example.com` is *not* the same hostname as `example.com`; comparing `urlparse(u).hostname.lower()` enforces exact hostname matching.

---

## Using AI & Agents on This Problem

- **Verify concurrency invariants with instrumentation**: In tests, wrapping `get_urls` with a thread-safe `Counter` and artificial `time.sleep(0.01)` delay proves that no URL is fetched more than once even under overlapping in-flight requests.
- **Edge-case checklist**: AI agents can overlook non-HTTP schemes (`mailto:`, `javascript:`), uppercase hostnames (`EXAMPLE.COM`), and `#fragment` duplicates unless explicitly included in the test graph.
