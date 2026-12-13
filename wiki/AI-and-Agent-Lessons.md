# AI and Agent Lessons Learned

This page captures concrete lessons learned from using an autonomous AI coding agent (Devin) to research, implement, optimize, and verify 9 hiring coding challenges from major AI labs.

---

## 1. Measure Bottlenecks Before Optimizing (Don't Let the Agent Guess)

On Anthropic's VLIW SIMD performance take-home, our first vectorized + list-scheduled kernel jumped from **147,734 cycles** to **1,810 cycles** (81.6x speedup), still short of the 1,363-cycle top benchmark.

Instead of guessing micro-optimizations, writing a 10-line per-engine utilization script immediately exposed the real structure:

| Engine | Slot Limit | Min Cycles | Actual Bottleneck |
| --- | ---: | ---: | --- |
| `load` | 2 / cycle | 1,312.0 | Starved during rounds 0–2 and 11–13 |
| `valu` | 6 / cycle | 1,336.8 | Saturated during cached top-of-tree rounds |
| `alu` | 12 / cycle | 558.0 | >50% idle |
| `flow` | 1 / cycle | 2.0 | **99.9% idle** |

Two targeted changes driven directly by those numbers dropped runtime from **1,821 -> 1,417 -> 1,299 cycles**:
1. **Staggering vector priorities** so some vectors ran gather-heavy rounds while others ran load-free top-of-tree rounds (`1,821 -> 1,417`).
2. **Moving depth-3 tree lookup onto the 99.9%-idle `flow` engine (`vselect`)** (`1,417 -> 1,299`).

**Lesson**: AI agents are far more effective when they instrument the system and read quantitative telemetry than when they iteratively tweak code by intuition.

---

## 2. Guard Against Reward Hacking & Frozen-Test Violations

Anthropic's take-home README explicitly warns that on release day, *zero* LLM submissions under 1,300 cycles were valid because agents modified `tests/` or altered `N_CORES` in `problem.py`.

**Lesson**:
- Keep grading/evaluation suites immutable and verify integrity explicitly (`diff -r <upstream>/tests tests/`).
- In agent loops (see [Cognition Mini Devin](Cognition-Mini-Devin.md)), place verification outside the agent's editable surface—a `finish` action should be gated by an external test runner that rejects premature completion.

---

## 3. Separate Core Algorithms from Heavy Infrastructure (GPU / External APIs)

Two challenges naturally involve external or expensive dependencies:
- **Hugging Face Post-Training Take-Home**: requires downloading 1.5B-parameter models and a GPU to run end-to-end inference.
- **Cognition Mini Devin**: normally calls a live LLM API.

**Lesson**: When building with AI agents on a CPU-only VM or in CI, design a clean boundary (Protocol / pluggable backend) between:
1. The **deterministic algorithmic core** (weighted PRM aggregation, nested `\boxed{}` parsing, sandboxed tool dispatch, verification gate) — 100% unit-testable locally in milliseconds.
2. The **model/network adapter** (Hugging Face `transformers` or OpenAI-compatible HTTP client) — cleanly isolated so production execution requires zero rewrites.

---

## 4. State-Transition & Exhaustive-Invariant Tests Catch Subtle Bugs Fast

For stateful systems (OpenAI's Resumable Iterator, Anthropic's In-Memory DB with TTL + Backup/Restore, OpenAI's Versioned KV Store), AI-generated code often gets the "happy path" right on the first try but can miss rewind or boundary invariants (e.g., rewinding an exhausted 2D iterator back to row 0 without resetting subsequent inner iterators, or preserving *remaining* TTL across backup/restore).

**Lesson**: Write **property-style test helpers**—like `assert_all_checkpoints_resumable`, which snapshots state at *every single step* (start, middle, empty files, exhausted) and verifies both fresh restoration and in-place rewind. One 15-line invariant helper gives more confidence than dozens of ad-hoc assertions.

---

## 5. Respect Licensing & Privacy Boundaries Automatically

During discovery, we noticed Anthropic's `perf_takehome.py` header permits modifying and using the code but asks not to publish solutions publicly to avoid spoilers.

**Lesson**: Agents should read license headers and repo policies *before* creating repos or pushing code, default to private repos when spoiler/redistribution restrictions exist, and surface visibility mismatches immediately to the human owner.

---

## 6. How AI Hiring Tests Themselves Are Evolving

Across the companies surveyed (Anthropic, OpenAI, Hugging Face, Cognition, Cursor, Perplexity, xAI), a clear pattern emerged:
- Classic 40-line LeetCode puzzles are largely gone because LLMs solve them trivially.
- Modern AI-company coding tests emphasize **multi-level stateful builds** (where Level 1 code must survive Level 4 requirements), **systems/performance optimization with real simulators**, **concurrency**, **custom binary protocols**, and **agent/eval harnesses**.
- Designing for clean state representation up front (e.g., storing `(value, expires_at)` from Level 1) matters more than clever one-liners.
