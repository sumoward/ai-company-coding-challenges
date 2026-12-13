# Anthropic — In-Memory Database (4-Level CodeSignal OA)

- **Source**: Publicly reported Anthropic SWE CodeSignal online assessment
- **Code**: `anthropic/in_memory_db/in_memory_db.py`
- **Tests**: `anthropic/in_memory_db/test_in_memory_db.py` (5/5 passing)

---

## Problem Summary

Build an in-memory `(key, field) -> value` store incrementally across four escalating levels:
1. **Level 1**: `set`, `get`, `delete`
2. **Level 2**: `scan(key)` and `scan_by_prefix(key, prefix)` formatted as `field(value)` sorted lexicographically
3. **Level 3**: Timestamped CRUD (`set_at`, `set_at_with_ttl`, `get_at`, `delete_at`, `scan_at`, `scan_by_prefix_at`) with exclusive TTL expiration (`alive iff timestamp < expires_at`)
4. **Level 4**: Point-in-time `backup(timestamp)` / `restore(timestamp, timestamp_to_restore)` preserving **remaining TTL**, plus nested transactions (`begin`, `commit`, `rollback`)

---

## Solution Architecture

- Every stored record uses a single `_Entry(value, expires_at=None)` dataclass from Level 1 onward, so Levels 1–4 share one unified storage structure.
- Lazy expiration (`_get_live_entry`) cleans up expired fields on access and removes empty keys automatically.
- `backup(ts)` snapshots only live records along with `remaining_ttl = expires_at - ts` (or `None` for non-expiring entries); `restore(now, target_ts)` reconstructs `expires_at = now + remaining_ttl`.
- Nested transactions push deep snapshots onto `_tx_stack` on `begin()`, pop-and-discard on `commit()`, and pop-and-restore on `rollback()`.

---

## Engineering Lessons Learned

- **Design state for future levels from line 1**: Storing `(value, expires_at)` from the start makes adding TTL and backup/restore additive rather than a rewrite.
- **Exclusive vs inclusive TTL boundaries**: Clarifying `timestamp < expires_at` (so `ttl=5` at `t=10` is alive at `t=14` and expired at `t=15`) prevents off-by-one bugs across `get_at`, `delete_at`, `scan_at`, and `backup`.
- **Remaining TTL vs absolute expiration on restore**: A classic trap is saving `expires_at` verbatim during `backup()`—which causes restored keys to expire immediately if restored later. Storing `remaining_ttl` avoids this completely.

---

## Using AI & Agents on This Problem

- **Level-by-level compatibility**: When prompting an AI to extend a stateful class across levels, always keep earlier-level tests running alongside new-level tests so changes to expiration or key cleanup don't regress Level 1–2 behavior.
- **Explicit boundary tests**: Asking the agent to test exact boundary timestamps (`t = expires_at - 1` and `t = expires_at`) catches TTL off-by-one errors immediately.
