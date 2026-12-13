# Anthropic — Stack Samples to Execution Trace Converter

- **Source**: Publicly reported Anthropic SWE / ML Engineer live coding challenge
- **Code**: `anthropic/stack_trace_converter/trace_converter.py`
- **Tests**: `anthropic/stack_trace_converter/test_trace_converter.py` (3/3 passing)

---

## Problem Summary

Convert a time-ordered stream of periodic profiler stack snapshots `StackSample(timestamp, stack=[root, ..., leaf])` into balanced execution trace events (`enter` / `exit`), and compute per-function inclusive time and self-time (correctly handling recursive calls).

---

## Solution Architecture

- `samples_to_trace(samples, close_at=None)`:
  - Compares each sample's stack against the previous stack to find the **longest common prefix** `common`.
  - Emits `exit` events in **LIFO** order for frames `prev_stack[common:]`.
  - Emits `enter` events in **FIFO** order for frames `curr[common:]`.
  - Optionally flushes remaining open frames at `close_at`.
- `compute_function_times(events)`:
  - Maintains an active call stack `(name, enter_ts, child_time)` and a `recursion_depth[name]` counter.
  - On `exit`, adds `dur - child_time` to `self_time[name]`, adds `dur` to the parent's `child_time`, and only adds `dur` to `inclusive[name]` when `recursion_depth[name]` drops to `0` (preventing double-counting recursive calls).

---

## Engineering Lessons Learned

- **LIFO exits before FIFO enters**: Exiting unmatched old frames from leaf-to-branch before entering new frames from branch-to-leaf guarantees a strictly well-nested trace (a requirement for Chrome Trace / Perfetto visualizers).
- **Recursion breaks naive inclusive-time sums**: If `f` calls `f` recursively, summing every frame's duration double-counts the inner call's time inside `f`'s inclusive total. Tracking `recursion_depth` solves this cleanly in `O(1)` per event.

---

## Using AI & Agents on This Problem

- **Include a recursive test case explicitly**: Simple non-recursive call trees pass even with buggy inclusive-time accounting; adding `("f",) -> ("f", "f") -> ("f",)` immediately verifies recursion handling.
- **Pair data transformation with a consumer**: Writing `compute_function_times` as a consumer of `samples_to_trace` acts as an extra structural invariant check (any misordered `enter`/`exit` raises `ValueError`).
