"""
Anthropic SWE Coding Challenge: Same-Domain Web Crawler (Sync & Concurrent)

Features:
- Breadth-first traversal starting from a seed URL
- Exact same-hostname restriction (case-insensitive)
- URL normalization (strips #fragment, normalizes scheme/host case)
- Thread-safe deduplication so no URL is ever fetched more than once
- Bounded concurrency via ThreadPoolExecutor with graceful error handling
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Callable, Iterable, Optional
from urllib.parse import urljoin, urldefrag, urlparse


def normalize_url(url: str, base_url: Optional[str] = None) -> Optional[str]:
    """Resolve relative links, strip fragments, and normalize scheme/hostname."""
    resolved = urljoin(base_url, url) if base_url else url
    clean, _ = urldefrag(resolved.strip())
    parsed = urlparse(clean)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        return None
    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower()
    netloc = f"{host}:{parsed.port}" if parsed.port else host
    path = parsed.path or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{scheme}://{netloc}{path}{query}"


def same_hostname(url_a: str, url_b: str) -> bool:
    ha = urlparse(url_a).hostname
    hb = urlparse(url_b).hostname
    return bool(ha and hb and ha.lower() == hb.lower())


def crawl_sync(
    start_url: str,
    get_urls: Callable[[str], Iterable[str]],
    max_pages: Optional[int] = None,
) -> set[str]:
    """Single-threaded BFS same-domain web crawler."""
    seed = normalize_url(start_url)
    if seed is None:
        return set()

    visited: set[str] = {seed}
    queue: deque[str] = deque([seed])

    while queue:
        current = queue.popleft()
        try:
            links = get_urls(current)
        except Exception:
            continue

        for raw_link in links:
            if max_pages is not None and len(visited) >= max_pages:
                return visited
            norm = normalize_url(raw_link, base_url=current)
            if norm and norm not in visited and same_hostname(seed, norm):
                visited.add(norm)
                queue.append(norm)

    return visited


def crawl_concurrent(
    start_url: str,
    get_urls: Callable[[str], Iterable[str]],
    max_workers: int = 8,
    max_pages: Optional[int] = None,
) -> set[str]:
    """Multi-threaded same-domain web crawler guaranteeing each URL is fetched at most once."""
    seed = normalize_url(start_url)
    if seed is None:
        return set()

    visited: set[str] = {seed}
    in_flight: dict[Future[Iterable[str]], str] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        in_flight[pool.submit(get_urls, seed)] = seed

        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                parent_url = in_flight.pop(fut)
                try:
                    links = fut.result()
                except Exception:
                    continue

                for raw_link in links:
                    if max_pages is not None and len(visited) >= max_pages:
                        break
                    norm = normalize_url(raw_link, base_url=parent_url)
                    if norm and norm not in visited and same_hostname(seed, norm):
                        visited.add(norm)
                        in_flight[pool.submit(get_urls, norm)] = norm

    return visited
