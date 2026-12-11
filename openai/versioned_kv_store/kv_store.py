"""
OpenAI SWE Coding Challenge: Versioned Key-Value Store with Custom Binary Serialization

Features:
- Point-in-time reads: get(key, timestamp) returns latest value at or before timestamp via bisect
- Custom binary-safe serialization/deserialization using length-prefix framing
  (NO JSON or delimiter escaping; supports arbitrary bytes, nulls, newlines, unicode)
- Atomic file persistence (write to temp file + os.replace)
- Thread-safe concurrent access via RLock
"""

from __future__ import annotations

import bisect
import os
import struct
import tempfile
import threading
from typing import Optional

_MAGIC = b"VKVS"
_VERSION = 1


class CorruptedDataError(ValueError):
    """Raised when serialized KV store bytes are malformed or truncated."""


class VersionedKVStore:
    """Thread-safe versioned key-value store with binary-safe length-prefix serialization."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # key -> (sorted timestamps, corresponding values)
        self._store: dict[str, tuple[list[int], list[str]]] = {}

    def set(self, key: str, value: str, timestamp: int) -> None:
        """Store `value` for `key` at `timestamp`. Overwrites if same timestamp exists."""
        if not isinstance(timestamp, int):
            raise TypeError("timestamp must be an int")
        with self._lock:
            if key not in self._store:
                self._store[key] = ([timestamp], [value])
                return
            timestamps, values = self._store[key]
            idx = bisect.bisect_left(timestamps, timestamp)
            if idx < len(timestamps) and timestamps[idx] == timestamp:
                values[idx] = value
            else:
                timestamps.insert(idx, timestamp)
                values.insert(idx, value)

    def get(self, key: str, timestamp: Optional[int] = None) -> Optional[str]:
        """Return the value for `key` at or before `timestamp` (or latest if timestamp is None)."""
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None
            timestamps, values = entry
            if not timestamps:
                return None
            if timestamp is None:
                return values[-1]
            idx = bisect.bisect_right(timestamps, timestamp) - 1
            if idx < 0:
                return None
            return values[idx]

    def serialize(self) -> bytes:
        """
        Length-prefixed binary format (big-endian):
          Header:  4B magic ("VKVS") | 1B version | 4B num_keys
          Per key: 4B key_byte_len | key_utf8_bytes | 4B num_versions
          Per ver: 8B signed int64 timestamp | 4B val_byte_len | val_utf8_bytes
        """
        with self._lock:
            chunks: list[bytes] = [struct.pack(">4sBI", _MAGIC, _VERSION, len(self._store))]
            for key, (timestamps, values) in self._store.items():
                key_bytes = key.encode("utf-8")
                chunks.append(struct.pack(">I", len(key_bytes)))
                chunks.append(key_bytes)
                chunks.append(struct.pack(">I", len(timestamps)))
                for ts, val in zip(timestamps, values):
                    val_bytes = val.encode("utf-8")
                    chunks.append(struct.pack(">qI", ts, len(val_bytes)))
                    chunks.append(val_bytes)
            return b"".join(chunks)

    @classmethod
    def deserialize(cls, data: bytes) -> "VersionedKVStore":
        """Reconstruct a VersionedKVStore from length-prefixed binary bytes."""
        view = memoryview(data)
        pos = 0
        total = len(view)

        def read_exact(n: int) -> bytes:
            nonlocal pos
            if pos + n > total:
                raise CorruptedDataError("Unexpected end of stream")
            out = bytes(view[pos : pos + n])
            pos += n
            return out

        magic, version, num_keys = struct.unpack(">4sBI", read_exact(9))
        if magic != _MAGIC:
            raise CorruptedDataError(f"Invalid magic header: {magic!r}")
        if version != _VERSION:
            raise CorruptedDataError(f"Unsupported format version: {version}")

        kv = cls()
        for _ in range(num_keys):
            (key_len,) = struct.unpack(">I", read_exact(4))
            key = read_exact(key_len).decode("utf-8")
            (num_versions,) = struct.unpack(">I", read_exact(4))
            timestamps: list[int] = []
            values: list[str] = []
            for _ in range(num_versions):
                ts, val_len = struct.unpack(">qI", read_exact(12))
                val = read_exact(val_len).decode("utf-8")
                timestamps.append(ts)
                values.append(val)
            kv._store[key] = (timestamps, values)

        if pos != total:
            raise CorruptedDataError(f"Trailing bytes after payload: {total - pos}")
        return kv

    def save_to_file(self, path: str) -> None:
        """Atomically persist serialized store to disk."""
        payload = self.serialize()
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".vkvs_")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    @classmethod
    def load_from_file(cls, path: str) -> "VersionedKVStore":
        with open(path, "rb") as fh:
            return cls.deserialize(fh.read())
