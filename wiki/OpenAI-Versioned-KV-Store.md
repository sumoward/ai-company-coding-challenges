# OpenAI — Versioned Key-Value Store with Binary-Safe Serialization

- **Source**: Publicly reported OpenAI SWE coding challenge
- **Code**: `openai/versioned_kv_store/kv_store.py`
- **Tests**: `openai/versioned_kv_store/test_kv_store.py` (5/5 passing)

---

## Problem Summary

Implement a thread-safe versioned key-value store supporting `set(key, value, timestamp)` and `get(key, timestamp)` (returning the most recent value at or before `timestamp`), plus **custom binary-safe serialization and disk persistence without JSON or delimiter-based formats**.

---

## Solution Architecture

- **In-memory index**: Per-key parallel sorted lists `(timestamps, values)` queried in `O(log V)` via `bisect.bisect_right` and updated with `bisect_left` (supporting out-of-order timestamps and same-timestamp overwrites).
- **Custom length-prefix binary format** (`struct`, big-endian):
  - Header: `4B magic ("VKVS") | 1B version | 4B num_keys`
  - Per key: `4B key_byte_len | key_utf8_bytes | 4B num_versions`
  - Per version: `8B signed int64 timestamp | 4B val_byte_len | val_utf8_bytes`
- **Corruption validation**: Rejects bad magic headers, unsupported versions, truncated payloads, and unexpected trailing bytes with `CorruptedDataError`.
- **Atomic persistence**: `save_to_file` writes to a temp file in the target directory, calls `fsync`, and atomically swaps via `os.replace`.
- **Thread safety**: Protected by `threading.RLock`.

---

## Engineering Lessons Learned

- **Length-prefixing beats delimiter escaping**: Arbitrary keys/values can contain `\x00`, `\n`, commas, quotes, or malformed JSON. Prefixing every field with its exact UTF-8 byte length makes framing O(n), unambiguous, and immune to injection.
- **Use signed 64-bit timestamps (`>q`)**: Supports negative/pre-epoch timestamps and far-future timestamps without overflow.
- **Atomic file writes prevent half-written state**: Writing directly to the target file risks corruption on crash; temp-file + `fsync` + `os.replace` is atomic on POSIX filesystems.

---

## Using AI & Agents on This Problem

- **Adversarial round-trip inputs**: Prompting/testing with empty strings, null bytes (`\x00`), broken JSON strings, multi-byte UTF-8 emojis/CJK characters, and negative timestamps proves binary safety much better than `"foo"/"bar"` tests.
- **Negative testing for deserializers**: Testing truncated buffers, bad magic bytes, and trailing garbage ensures the parser fails loudly instead of silently returning partial state.
