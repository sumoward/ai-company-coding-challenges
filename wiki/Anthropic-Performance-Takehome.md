# Anthropic — Original Performance Engineering Take-Home

- **Source**: [anthropics/original_performance_takehome](https://github.com/anthropics/original_performance_takehome)
- **Code**: `anthropic/original_performance_takehome/perf_takehome.py`
- **Result**: **1,299 cycles** (113.73x speedup over the 147,734-cycle baseline; **9/9** official `tests/submission_tests.py` pass with `tests/` untouched)

---

## Problem Summary

Optimize a parallel binary-tree traversal kernel running on a simulated single-core VLIW SIMD accelerator (`VLEN = 8`, `SCRATCH_SIZE = 1536` 32-bit words). Each cycle can execute up to:
- 12 scalar `alu` ops
- 6 vector `valu` ops
- 2 `load` ops
- 2 `store` ops
- 1 `flow` op (`select`, `vselect`, branches)

For `forest_height = 10` (`2,047` nodes), `batch_size = 256`, and `rounds = 16`, every batch item repeatedly XORs its value with `tree[idx]`, applies a 6-stage 32-bit hash, and branches left/right in the tree (wrapping to `0` at the leaves).

---

## Solution Architecture

1. **Full SIMD Residency**: All 256 `val` and 256 `idx` words (`512 / 1536` scratch words) stay resident in scratch across all 16 rounds—requiring only 32 `vload`s at start and 32 `vstore`s at end.
2. **Algebraic Hash Compression**: Hash stages 0, 2, and 4 have the form `(a + c1) + (a << k)`, which collapses algebraically to `a * (1 + 2^k) + c1`—a single VALU `multiply_add` instead of 3 ops (reducing hash cost from 18 to 12 VALU ops per vector).
3. **Top-of-Tree Caching (Depths 0–3)**:
   - Depth 0 (`tree[0]`): scalar ALU XOR (0 loads, 0 VALU).
   - Depth 1 (`tree[1..2]`): linear interpolation via `multiply_add`.
   - Depth 2 (`tree[3..6]`): 2-level arithmetic selection via `multiply_add`.
   - Depth 3 (`tree[7..14]`): 8-way `vselect` tree executed on the otherwise-idle `flow` engine with scalar ALU bit extraction (eliminates 512 gather loads = 256 load cycles).
4. **Exact Wrap Elimination**: Because all inputs start at depth 0 and advance 1 level per round, wrap-around occurs simultaneously after round `forest_height` (round 10), eliminating all per-element bounds checks.
5. **Dependency-Aware VLIW List Scheduler**: Models RAW (latency 1), WAW (latency 1), and WAR (latency 0, since all reads occur before end-of-cycle writes) with critical-path height + staggered per-vector priority boosts so load-heavy rounds overlap with load-free cached rounds.

---

## Benchmark Progression

| Iteration | Cycles | Speedup | Key Change |
| --- | ---: | ---: | --- |
| Baseline (`perf_takehome.py`) | 147,734 | 1.0x | Scalar, 1 slot/cycle |
| Vectorized + depths 0–2 cached + VLIW scheduler | 1,810 | 81.6x | Full SIMD + hash compression + list scheduling |
| Staggered vector priorities + ALU bit-and offload | 1,417 | 104.3x | Eliminated load-engine starvation across rounds 0–2 / 11–13 |
| Depth 3 `vselect` on idle `flow` engine | **1,299** | **113.7x** | Cut 256 load cycles using 99.9%-idle `flow` unit |

---

## Engineering Lessons Learned

- **Exploit every execution unit**: A VLIW machine's throughput is governed by `max(ops_i / width_i)`. Offloading work from saturated engines (`load`, `valu`) onto underutilized engines (`alu`, `flow`) yields huge wins even if the offloaded form uses slightly more total instructions.
- **Avoid serial init chains**: Computing 32 `val_ptrs` via `vp[i] = vp[i-1] + 8` created a hidden 32-cycle serial dependency at program start; a doubling tree (`+8, +16, +32, +64, +128`) reduced it to 5 cycles.
- **Watch scratchpad budgets carefully**: Register pressure (`1536` words) trades off directly against how many independent vectors can be in flight simultaneously.

---

## Using AI & Agents on This Problem

- **Quantitative profiling beat intuition**: Our first jump to 1,810 cycles left ~500 cycles on the table. Printing per-engine `min_cycles` and `full_cycles` immediately revealed both the round-boundary load bubble and the idle `flow` engine.
- **Strict anti-cheating verification**: Running `diff -r` against the upstream `tests/` directory guarantees the 1,299-cycle result is 100% legitimate with zero simulator/test edits.
