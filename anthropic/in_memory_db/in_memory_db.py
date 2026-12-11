"""
Anthropic SWE Coding Challenge: In-Memory Database (4-Level CodeSignal Style)

Supports:
- Level 1: set, get, delete on (key, field, value)
- Level 2: scan(key), scan_by_prefix(key, prefix) sorted lexicographically
- Level 3: Timestamped operations with optional TTL expiration
- Level 4: Point-in-time backup & restore (preserving remaining TTLs) + nested transactions
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Optional


@dataclass
class _Entry:
    value: str
    expires_at: Optional[int] = None  # Exclusive expiration timestamp (None = never expires)

    def is_alive(self, timestamp: Optional[int]) -> bool:
        if self.expires_at is None or timestamp is None:
            return True
        return timestamp < self.expires_at


class InMemoryDB:
    """In-memory key-field-value store with TTL, backup/restore, and nested transactions."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, _Entry]] = {}
        self._backups: list[tuple[int, dict[str, dict[str, tuple[str, Optional[int]]]]]] = []
        self._tx_stack: list[dict[str, dict[str, _Entry]]] = []

    def _get_live_entry(
        self, key: str, field: str, timestamp: Optional[int]
    ) -> Optional[_Entry]:
        fields = self._data.get(key)
        if not fields:
            return None
        entry = fields.get(field)
        if entry is None:
            return None
        if not entry.is_alive(timestamp):
            del fields[field]
            if not fields:
                del self._data[key]
            return None
        return entry

    # --- Level 1: Basic CRUD ---

    def set(self, key: str, field: str, value: str) -> None:
        self._data.setdefault(key, {})[field] = _Entry(value=value, expires_at=None)

    def get(self, key: str, field: str) -> Optional[str]:
        entry = self._get_live_entry(key, field, timestamp=None)
        return entry.value if entry is not None else None

    def delete(self, key: str, field: str) -> bool:
        fields = self._data.get(key)
        if not fields or field not in fields:
            return False
        del fields[field]
        if not fields:
            del self._data[key]
        return True

    # --- Level 2: Scan & Prefix Scan ---

    def scan(self, key: str) -> list[str]:
        return self.scan_by_prefix(key, "")

    def scan_by_prefix(self, key: str, prefix: str) -> list[str]:
        fields = self._data.get(key)
        if not fields:
            return []
        return [
            f"{f}({fields[f].value})"
            for f in sorted(fields.keys())
            if f.startswith(prefix)
        ]

    # --- Level 3: Timestamped CRUD & TTL ---

    def set_at(self, key: str, field: str, value: str, timestamp: int) -> None:
        self._data.setdefault(key, {})[field] = _Entry(value=value, expires_at=None)

    def set_at_with_ttl(
        self, key: str, field: str, value: str, timestamp: int, ttl: int
    ) -> None:
        if ttl <= 0:
            self.delete_at(key, field, timestamp)
            return
        self._data.setdefault(key, {})[field] = _Entry(
            value=value, expires_at=timestamp + ttl
        )

    def get_at(self, key: str, field: str, timestamp: int) -> Optional[str]:
        entry = self._get_live_entry(key, field, timestamp=timestamp)
        return entry.value if entry is not None else None

    def delete_at(self, key: str, field: str, timestamp: int) -> bool:
        entry = self._get_live_entry(key, field, timestamp=timestamp)
        if entry is None:
            return False
        del self._data[key][field]
        if not self._data[key]:
            del self._data[key]
        return True

    def scan_at(self, key: str, timestamp: int) -> list[str]:
        return self.scan_by_prefix_at(key, "", timestamp)

    def scan_by_prefix_at(self, key: str, prefix: str, timestamp: int) -> list[str]:
        fields = self._data.get(key)
        if not fields:
            return []
        results: list[str] = []
        expired: list[str] = []
        for f in sorted(fields.keys()):
            if not fields[f].is_alive(timestamp):
                expired.append(f)
                continue
            if f.startswith(prefix):
                results.append(f"{f}({fields[f].value})")
        for f in expired:
            del fields[f]
        if not fields:
            del self._data[key]
        return results

    # --- Level 4a: Backup & Restore (preserving remaining TTL) ---

    def backup(self, timestamp: int) -> int:
        """Snapshot all live records and remaining TTLs. Returns count of non-empty keys."""
        snapshot: dict[str, dict[str, tuple[str, Optional[int]]]] = {}
        for key, fields in list(self._data.items()):
            live_fields: dict[str, tuple[str, Optional[int]]] = {}
            for field, entry in list(fields.items()):
                if entry.is_alive(timestamp):
                    remaining_ttl = (
                        None if entry.expires_at is None else entry.expires_at - timestamp
                    )
                    live_fields[field] = (entry.value, remaining_ttl)
            if live_fields:
                snapshot[key] = live_fields
        self._backups.append((timestamp, snapshot))
        return len(snapshot)

    def restore(self, timestamp: int, timestamp_to_restore: int) -> bool:
        """Restore latest backup taken at or before `timestamp_to_restore`."""
        chosen = None
        for b_ts, snapshot in self._backups:
            if b_ts <= timestamp_to_restore:
                chosen = snapshot
        if chosen is None:
            return False

        restored: dict[str, dict[str, _Entry]] = {}
        for key, fields in chosen.items():
            restored[key] = {
                field: _Entry(
                    value=val,
                    expires_at=None if rem_ttl is None else timestamp + rem_ttl,
                )
                for field, (val, rem_ttl) in fields.items()
            }
        self._data = restored
        return True

    # --- Level 4b: Nested Transactions ---

    def begin(self) -> None:
        self._tx_stack.append(deepcopy(self._data))

    def rollback(self) -> bool:
        if not self._tx_stack:
            return False
        self._data = self._tx_stack.pop()
        return True

    def commit(self) -> bool:
        if not self._tx_stack:
            return False
        self._tx_stack.pop()
        return True
