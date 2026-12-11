"""
OpenAI SWE Coding Challenge: Unix `cd` Command with Symlink Resolution & Cycle Detection

Supports:
- Absolute paths (/a/b) and relative paths (a/b, ., ..)
- Home directory shorthand (~ and ~/sub)
- Symlink dictionary resolution (including chained symlinks and longest-prefix matching)
- Symlink cycle detection raising SymlinkLoopError
"""

from __future__ import annotations

from typing import Mapping, Optional


class SymlinkLoopError(RuntimeError):
    """Raised when symlink resolution encounters a cycle."""


def _normalize_path(path: str) -> str:
    """Resolve `.`, `..`, and redundant slashes in an absolute POSIX path."""
    parts: list[str] = []
    for seg in path.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            if parts:
                parts.pop()
        else:
            parts.append(seg)
    return "/" + "/".join(parts)


def cd(
    current_dir: str,
    new_dir: str,
    symlinks: Optional[Mapping[str, str]] = None,
    home_dir: str = "/home/user",
) -> str:
    """
    Compute the resulting absolute path of `cd <new_dir>` from `current_dir`,
    resolving symlinks and detecting cycles.
    """
    if not new_dir or new_dir == "~":
        raw = home_dir
    elif new_dir.startswith("~/"):
        raw = home_dir.rstrip("/") + "/" + new_dir[2:]
    elif new_dir.startswith("/"):
        raw = new_dir
    else:
        raw = current_dir.rstrip("/") + "/" + new_dir

    path = _normalize_path(raw)
    if not symlinks:
        return path

    # Normalize symlink keys for consistent prefix matching
    norm_links = {_normalize_path(k): v for k, v in symlinks.items()}
    # Sort keys longest-first so most specific symlink prefix wins
    sorted_keys = sorted(norm_links.keys(), key=len, reverse=True)

    visited: set[str] = {path}
    while True:
        matched_key = None
        for key in sorted_keys:
            if path == key or (key != "/" and path.startswith(key + "/")):
                matched_key = key
                break
        if matched_key is None:
            return path

        target = norm_links[matched_key]
        remainder = path[len(matched_key) :]  # "" or "/rest/of/path"
        if target.startswith("/"):
            next_raw = target.rstrip("/") + remainder
        else:
            # Relative symlink target is resolved relative to symlink's parent directory
            parent = matched_key.rsplit("/", 1)[0] or "/"
            next_raw = parent.rstrip("/") + "/" + target.rstrip("/") + remainder

        path = _normalize_path(next_raw)
        if path in visited:
            raise SymlinkLoopError(f"Symlink cycle detected involving '{path}'")
        visited.add(path)
