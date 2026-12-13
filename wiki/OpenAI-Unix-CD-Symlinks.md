# OpenAI — Unix `cd` with Symlink Resolution & Cycle Detection

- **Source**: Publicly reported OpenAI SWE coding challenge
- **Code**: `openai/unix_cd_symlinks/unix_cd.py`
- **Tests**: `openai/unix_cd_symlinks/test_unix_cd.py` (5/5 passing)

---

## Problem Summary

Implement `cd(current_dir, new_dir, symlinks=None, home_dir="/home/user")` handling:
- Absolute paths (`/a/b`), relative paths (`a/b`, `.`, `..`), repeated slashes, and root clamping (`..` at `/` stays `/`)
- Home directory expansion (`~`, `~/sub`, empty `new_dir`)
- Symlink resolution with longest-prefix matching, chained symlinks, and relative symlink targets
- Cycle detection raising `SymlinkLoopError`

---

## Solution Architecture

1. **Path composition & normalization**: Expands `~` / relative paths against `home_dir` or `current_dir`, then collapses `.`, `..`, and duplicate slashes via a stack in `_normalize_path`.
2. **Longest-prefix symlink matching**: Normalizes symlink keys and sorts them longest-first so `/foo/bar/baz` takes precedence over `/foo/bar`, checking exact match or directory-boundary match (`path.startswith(key + "/")` so `/foo/bar2` never falsely matches `/foo/bar`).
3. **Relative symlink targets**: Resolves non-absolute targets relative to the symlink's parent directory.
4. **Cycle detection**: Tracks all visited normalized paths in a `set`; revisiting any path raises `SymlinkLoopError`.

---

## Engineering Lessons Learned

- **Directory-boundary matching**: Using `path.startswith(key)` without checking `path == key or path.startswith(key + "/")` is a classic bug that corrupts sibling directories sharing a name prefix (`/a/b` matching `/a/bar`).
- **Order of symlink rules**: Sorting symlink keys by length descending ensures the most specific symlink wins when nested symlinks exist.
- **Relative symlink targets resolve against the symlink's parent, not `current_dir`**: Matching POSIX semantics avoids subtle path-resolution mismatches.

---

## Using AI & Agents on This Problem

- **Enumerate tricky POSIX cases up front**: Asking the agent to test root overflow (`../../..`), chained symlinks, overlapping symlink prefixes, relative symlink targets, and 3-node cycles (`a -> b -> c -> a`) ensures full spec coverage in a compact test file.
