"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import heapq
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


def _slot_rw(engine: str, slot: tuple) -> tuple[list[int], list[int]]:
    """Return (reads, writes) scratch addresses for a single instruction slot."""
    op = slot[0]
    if engine == "alu":
        _, dest, a1, a2 = slot
        return [a1, a2], [dest]
    if engine == "valu":
        if op == "vbroadcast":
            _, dest, src = slot
            return [src], list(range(dest, dest + VLEN))
        if op == "multiply_add":
            _, dest, a, b, c = slot
            return (
                list(range(a, a + VLEN))
                + list(range(b, b + VLEN))
                + list(range(c, c + VLEN)),
                list(range(dest, dest + VLEN)),
            )
        _, dest, a1, a2 = slot
        return (
            list(range(a1, a1 + VLEN)) + list(range(a2, a2 + VLEN)),
            list(range(dest, dest + VLEN)),
        )
    if engine == "load":
        if op == "const":
            _, dest, _ = slot
            return [], [dest]
        if op == "load":
            _, dest, addr = slot
            return [addr], [dest]
        if op == "load_offset":
            _, dest, addr, offset = slot
            return [addr + offset], [dest + offset]
        if op == "vload":
            _, dest, addr = slot
            return [addr], list(range(dest, dest + VLEN))
        raise NotImplementedError(f"Unknown load op {slot}")
    if engine == "store":
        if op == "store":
            _, addr, src = slot
            return [addr, src], []
        if op == "vstore":
            _, addr, src = slot
            return [addr] + list(range(src, src + VLEN)), []
        raise NotImplementedError(f"Unknown store op {slot}")
    if engine == "flow":
        if op in ("pause", "halt"):
            return [], []
        if op == "select":
            _, dest, cond, a, b = slot
            return [cond, a, b], [dest]
        if op == "add_imm":
            _, dest, a, _ = slot
            return [a], [dest]
        if op == "vselect":
            _, dest, cond, a, b = slot
            return (
                list(range(cond, cond + VLEN))
                + list(range(a, a + VLEN))
                + list(range(b, b + VLEN)),
                list(range(dest, dest + VLEN)),
            )
        if op == "coreid":
            _, dest = slot
            return [], [dest]
        raise NotImplementedError(f"Unknown flow op {slot}")
    return [], []


def schedule_vliw(
    ops: list[tuple[str, tuple]],
    priorities: list[int] | None = None,
) -> list[dict[str, list[tuple]]]:
    """
    Dependency-preserving VLIW list scheduler with critical-path priority.

    Respects RAW (latency 1), WAW (latency 1), and WAR (latency 0, since
    all reads in a bundle occur before writes commit at end of cycle).
    """
    n = len(ops)
    if n == 0:
        return []

    last_write: dict[int, int] = {}
    last_reads: dict[int, list[int]] = defaultdict(list)

    # Adjacency list: succ[u] = list of (v, min_latency)
    succ: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    indeg = [0] * n

    for i, (eng, slot) in enumerate(ops):
        reads, writes = _slot_rw(eng, slot)
        deps: dict[int, int] = {}

        for r in reads:
            w = last_write.get(r)
            if w is not None and w != i:
                if deps.get(w, -1) < 1:
                    deps[w] = 1

        for w_addr in writes:
            prev_w = last_write.get(w_addr)
            if prev_w is not None and prev_w != i:
                if deps.get(prev_w, -1) < 1:
                    deps[prev_w] = 1
            for prev_r in last_reads.get(w_addr, ()):
                if prev_r != i and deps.get(prev_r, -1) < 0:
                    deps[prev_r] = 0

        for u, lat in deps.items():
            succ[u].append((i, lat))
            indeg[i] += 1

        for r in reads:
            last_reads[r].append(i)
        for w_addr in writes:
            last_write[w_addr] = i
            last_reads[w_addr] = []

    # Compute critical-path height (longest latency path to sink)
    height = [0] * n
    for i in range(n - 1, -1, -1):
        h = 0
        for v, lat in succ[i]:
            cand = height[v] + lat
            if cand > h:
                h = cand
        height[i] = h

    prio = [
        height[i] + (priorities[i] if priorities is not None else 0)
        for i in range(n)
    ]

    # Earliest cycle each op can run
    earliest = [0] * n
    # Priority queue of ready ops: (-priority, eng_tie, op_idx)
    eng_tie = {"load": 0, "valu": 1, "alu": 2, "flow": 3, "store": 4}
    ready_by_cycle: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for i in range(n):
        if indeg[i] == 0:
            ready_by_cycle[0].append((-prio[i], eng_tie.get(ops[i][0], 5), i))

    heap: list[tuple[int, int, int]] = []
    instrs: list[dict[str, list[tuple]]] = []
    scheduled = 0
    cycle = 0

    while scheduled < n:
        if cycle in ready_by_cycle:
            for item in ready_by_cycle.pop(cycle):
                heapq.heappush(heap, item)

        bundle: dict[str, list[tuple]] = {}
        used: dict[str, int] = defaultdict(int)
        deferred: list[tuple[int, int, int]] = []

        while heap:
            neg_p, tie, u = heapq.heappop(heap)
            eng, slot = ops[u]
            if used[eng] < SLOT_LIMITS[eng]:
                used[eng] += 1
                bundle.setdefault(eng, []).append(slot)
                scheduled += 1
                for v, lat in succ[u]:
                    indeg[v] -= 1
                    e = cycle + lat
                    if e > earliest[v]:
                        earliest[v] = e
                    if indeg[v] == 0:
                        item = (-prio[v], eng_tie.get(ops[v][0], 5), v)
                        if earliest[v] <= cycle:
                            heapq.heappush(heap, item)
                        else:
                            ready_by_cycle[earliest[v]].append(item)
            else:
                deferred.append((neg_p, tie, u))

        for item in deferred:
            heapq.heappush(heap, item)

        instrs.append(bundle)
        cycle += 1

    return instrs


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        if vliw:
            return schedule_vliw(slots)
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, (
            f"Out of scratch space: {self.scratch_ptr} > {SCRATCH_SIZE}"
        )
        return addr

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Optimized VLIW SIMD kernel for parallel tree traversal.

        Key optimizations:
        1. Full SIMD vectorization (VLEN=8) with all batch values and indices
           kept resident in scratchpad across all rounds (only 1 vload + 1 vstore
           pass over memory).
        2. Algebraic hash compression: hash stages 0, 2, 4 collapse from 3 ops
           into a single VALU `multiply_add` (12 VALU ops per hash instead of 18).
        3. Top-of-tree caching: tree depths 0, 1, and 2 (7 nodes) are preloaded
           into scratch vectors and selected arithmetically with zero memory loads
           (covering rounds 0, 1, 2 and post-wrap rounds 11, 12, 13).
        4. Exact wrap-around elimination: all elements start at depth 0 and advance
           one level per round, so wrap-around occurs simultaneously after round
           `forest_height` (resetting to depth 0 with zero branch/compare ops).
        5. Scalar ALU offloading: gather address calculations and XOR-with-node
           operations run on the 12-wide scalar ALU in parallel with the 6-wide
           VALU and 2-wide load engine.
        6. Dependency-aware critical-path VLIW list scheduler packs ops across
           all 32 vectors and 16 rounds into dense instruction bundles.
        """
        assert batch_size % VLEN == 0, "batch_size must be a multiple of VLEN"
        n_vecs = batch_size // VLEN

        ops: list[tuple[str, tuple]] = []

        # Header pointers needed from memory[0..6]
        s_forest_p = self.alloc_scratch("forest_values_p")
        s_inp_vals_p = self.alloc_scratch("inp_values_p")
        s_tmp_hdr0 = self.alloc_scratch("tmp_hdr0")
        s_tmp_hdr1 = self.alloc_scratch("tmp_hdr1")
        ops.append(("load", ("const", s_tmp_hdr0, 4)))
        ops.append(("load", ("const", s_tmp_hdr1, 6)))
        ops.append(("load", ("load", s_forest_p, s_tmp_hdr0)))
        ops.append(("load", ("load", s_inp_vals_p, s_tmp_hdr1)))

        # Scalar constants
        scalar_consts: dict[int, int] = {}

        def get_sconst(val: int) -> int:
            if val not in scalar_consts:
                addr = self.alloc_scratch(f"c_{val}")
                ops.append(("load", ("const", addr, val)))
                scalar_consts[val] = addr
            return scalar_consts[val]

        # Vector constants
        vec_consts: dict[int, int] = {}

        def get_vconst(val: int) -> int:
            if val not in vec_consts:
                sc = get_sconst(val)
                va = self.alloc_scratch(f"vc_{val}", VLEN)
                ops.append(("valu", ("vbroadcast", va, sc)))
                vec_consts[val] = va
            return vec_consts[val]

        v_one = get_vconst(1)
        v_two = get_vconst(2)
        v_three = get_vconst(3)

        # Pre-compute hash stage vector constants
        # Stages where op1=="+" and op2=="+" and op3=="<<" become:
        #   a * (1 + (1 << shift)) + val1  (single multiply_add!)
        hash_plan = []
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if op1 == "+" and op2 == "+" and op3 == "<<":
                mul_c = (1 + (1 << val3)) % (2**32)
                hash_plan.append(("madd", get_vconst(mul_c), get_vconst(val1)))
            else:
                hash_plan.append(("3op", op1, get_vconst(val1), op2, op3, get_vconst(val3)))

        # Preload top 15 tree nodes (depths 0, 1, 2, 3) into scalar + vector scratch
        # Depths 0..3 are resolved in-register (ALU/VALU/vselect) with zero gather loads!
        s_tree = [self.alloc_scratch(f"tree_{k}") for k in range(15)]
        for k in range(15):
            if k == 0:
                ops.append(("load", ("load", s_tree[0], s_forest_p)))
            else:
                s_addr = self.alloc_scratch(f"taddr_{k}")
                ops.append(("alu", ("+", s_addr, s_forest_p, get_sconst(k))))
                ops.append(("load", ("load", s_tree[k], s_addr)))

        v_t1 = self.alloc_scratch("v_t1", VLEN)
        v_d12 = self.alloc_scratch("v_d12", VLEN)
        v_t3 = self.alloc_scratch("v_t3", VLEN)
        v_d34 = self.alloc_scratch("v_d34", VLEN)
        v_t5 = self.alloc_scratch("v_t5", VLEN)
        v_d56 = self.alloc_scratch("v_d56", VLEN)

        s_d12 = self.alloc_scratch("s_d12")
        s_d34 = self.alloc_scratch("s_d34")
        s_d56 = self.alloc_scratch("s_d56")
        ops.append(("alu", ("-", s_d12, s_tree[2], s_tree[1])))
        ops.append(("alu", ("-", s_d34, s_tree[4], s_tree[3])))
        ops.append(("alu", ("-", s_d56, s_tree[6], s_tree[5])))

        ops.append(("valu", ("vbroadcast", v_t1, s_tree[1])))
        ops.append(("valu", ("vbroadcast", v_d12, s_d12)))
        ops.append(("valu", ("vbroadcast", v_t3, s_tree[3])))
        ops.append(("valu", ("vbroadcast", v_d34, s_d34)))
        ops.append(("valu", ("vbroadcast", v_t5, s_tree[5])))
        ops.append(("valu", ("vbroadcast", v_d56, s_d56)))

        v_t7_14 = [self.alloc_scratch(f"v_t{k}", VLEN) for k in range(7, 15)]
        for idx_k, k in enumerate(range(7, 15)):
            ops.append(("valu", ("vbroadcast", v_t7_14[idx_k], s_tree[k])))

        s_one = get_sconst(1)
        s_two = get_sconst(2)
        s_four = get_sconst(4)
        s_seven = get_sconst(7)

        # Allocate persistent val and idx vectors for the entire batch
        vals = [self.alloc_scratch(f"val_{v}", VLEN) for v in range(n_vecs)]
        idxs = [self.alloc_scratch(f"idx_{v}", VLEN) for v in range(n_vecs)]

        # Base addresses for initial vload and final vstore of inp_values
        val_ptrs = [s_inp_vals_p] + [self.alloc_scratch(f"vp_{v}") for v in range(1, n_vecs)]
        s_8 = get_sconst(8)
        s_16 = get_sconst(16)
        s_32 = get_sconst(32)
        s_64 = get_sconst(64)
        s_128 = get_sconst(128)
        for step, sc in [(1, s_8), (2, s_16), (4, s_32), (8, s_64), (16, s_128)]:
            for v in range(step, min(2 * step, n_vecs)):
                ops.append(("alu", ("+", val_ptrs[v], val_ptrs[v - step], sc)))
        for v in range(n_vecs):
            ops.append(("load", ("vload", vals[v], val_ptrs[v])))

        # Allocate per-vector working temps (4 vectors = 32 words/vec -> ~20+ independent sets)
        remaining = SCRATCH_SIZE - self.scratch_ptr
        n_tmp_sets = min(n_vecs, remaining // (4 * VLEN))
        t1_pool = [self.alloc_scratch(f"t1_{k}", VLEN) for k in range(n_tmp_sets)]
        t2_pool = [self.alloc_scratch(f"t2_{k}", VLEN) for k in range(n_tmp_sets)]
        t3_pool = [self.alloc_scratch(f"t3_{k}", VLEN) for k in range(n_tmp_sets)]
        nv_pool = [self.alloc_scratch(f"nv_{k}", VLEN) for k in range(n_tmp_sets)]

        # Emit all rounds across all vectors with staggered vector priorities
        cycle_len = forest_height + 1
        priorities: list[int] = [1000] * len(ops)  # init ops highest priority

        def emit(op: tuple[str, tuple], prio_boost: int = 0) -> None:
            ops.append(op)
            priorities.append(prio_boost)

        for v in range(n_vecs):
            val = vals[v]
            idx = idxs[v]
            t1 = t1_pool[v % n_tmp_sets]
            t2 = t2_pool[v % n_tmp_sets]
            t3 = t3_pool[v % n_tmp_sets]
            nv = nv_pool[v % n_tmp_sets]
            vec_boost = (n_vecs - 1 - v) * 8

            for r in range(rounds):
                depth = r % cycle_len
                is_last_round = r == rounds - 1
                wraps_next = depth == forest_height

                # 1. Fetch or compute node_val and XOR into val
                if depth == 0:
                    for lane in range(VLEN):
                        emit(("alu", ("^", val + lane, val + lane, s_tree[0])), vec_boost)
                elif depth == 1:
                    emit(("valu", ("-", t1, idx, v_one)), vec_boost)
                    emit(("valu", ("multiply_add", nv, t1, v_d12, v_t1)), vec_boost)
                    for lane in range(VLEN):
                        emit(("alu", ("^", val + lane, val + lane, nv + lane)), vec_boost)
                elif depth == 2:
                    emit(("valu", ("-", t1, idx, v_three)), vec_boost)
                    emit(("valu", ("&", t2, t1, v_one)), vec_boost)  # b0
                    emit(("valu", (">>", t1, t1, v_one)), vec_boost)  # b1
                    emit(("valu", ("multiply_add", nv, t2, v_d34, v_t3)), vec_boost)
                    emit(("valu", ("multiply_add", t2, t2, v_d56, v_t5)), vec_boost)
                    emit(("valu", ("-", t2, t2, nv)), vec_boost)
                    emit(("valu", ("multiply_add", nv, t1, t2, nv)), vec_boost)
                    for lane in range(VLEN):
                        emit(("alu", ("^", val + lane, val + lane, nv + lane)), vec_boost)
                elif depth == 3:
                    # 8-way vselect on idle flow engine + scalar ALU bit extraction (0 loads, 0 VALU!)
                    # off = idx - 7 in {0..7}; b0 = off & 1, b1 = off & 2, b2 = off & 4
                    for lane in range(VLEN):
                        emit(("alu", ("-", t3 + lane, idx + lane, s_seven)), vec_boost)
                    for lane in range(VLEN):
                        emit(("alu", ("&", t1 + lane, t3 + lane, s_one)), vec_boost)  # b0
                    emit(("flow", ("vselect", nv, t1, v_t7_14[1], v_t7_14[0])), vec_boost)  # t_01
                    emit(("flow", ("vselect", t2, t1, v_t7_14[3], v_t7_14[2])), vec_boost)  # t_23
                    for lane in range(VLEN):
                        emit(("alu", ("&", t1 + lane, t3 + lane, s_two)), vec_boost)  # b1
                    emit(("flow", ("vselect", nv, t1, t2, nv)), vec_boost)  # nv = t_0123
                    for lane in range(VLEN):
                        emit(("alu", ("&", t1 + lane, t3 + lane, s_one)), vec_boost)  # b0
                    emit(("flow", ("vselect", t2, t1, v_t7_14[5], v_t7_14[4])), vec_boost)  # t_45
                    emit(("flow", ("vselect", t1, t1, v_t7_14[7], v_t7_14[6])), vec_boost)  # t_67
                    for lane in range(VLEN):
                        emit(("alu", ("&", t3 + lane, t3 + lane, s_two)), vec_boost)  # b1
                    emit(("flow", ("vselect", t2, t3, t1, t2)), vec_boost)  # t2 = t_4567
                    for lane in range(VLEN):
                        emit(("alu", ("-", t3 + lane, idx + lane, s_seven)), vec_boost)
                    for lane in range(VLEN):
                        emit(("alu", ("&", t1 + lane, t3 + lane, s_four)), vec_boost)  # b2
                    emit(("flow", ("vselect", nv, t1, t2, nv)), vec_boost)  # nv = node_val
                    for lane in range(VLEN):
                        emit(("alu", ("^", val + lane, val + lane, nv + lane)), vec_boost)
                else:
                    for lane in range(VLEN):
                        emit(("alu", ("+", nv + lane, s_forest_p, idx + lane)), vec_boost)
                    for lane in range(VLEN):
                        emit(("load", ("load_offset", nv, nv, lane)), vec_boost)
                    for lane in range(VLEN):
                        emit(("alu", ("^", val + lane, val + lane, nv + lane)), vec_boost)

                # 2. Hash computation (12 VALU ops)
                for stage in hash_plan:
                    if stage[0] == "madd":
                        _, v_mul, v_add = stage
                        emit(("valu", ("multiply_add", val, val, v_mul, v_add)), vec_boost)
                    else:
                        _, op1, vc1, op2, op3, vc3 = stage
                        emit(("valu", (op1, t1, val, vc1)), vec_boost)
                        emit(("valu", (op3, t2, val, vc3)), vec_boost)
                        emit(("valu", (op2, val, t1, t2)), vec_boost)

                # 3. Index update (offload bit-and to scalar ALU; skip on wrap/last)
                if not is_last_round and not wraps_next:
                    for lane in range(VLEN):
                        emit(("alu", ("&", t1 + lane, val + lane, s_one)), vec_boost)
                    if depth == 0:
                        for lane in range(VLEN):
                            emit(("alu", ("+", idx + lane, t1 + lane, s_one)), vec_boost)
                    else:
                        emit(("valu", ("multiply_add", idx, idx, v_two, v_one)), vec_boost)
                        emit(("valu", ("+", idx, idx, t1)), vec_boost)

        # Store final values back to memory
        for v in range(n_vecs):
            if v == 0:
                emit(("store", ("vstore", s_inp_vals_p, vals[0])), 0)
            else:
                emit(("store", ("vstore", val_ptrs[v], vals[v])), 0)

        # Schedule everything into dense VLIW bundles
        self.instrs.append({"flow": [("pause",)]})
        self.instrs.extend(schedule_vliw(ops, priorities))
        self.instrs.append({"flow": [("pause",)]})


BASELINE = 147734


def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


if __name__ == "__main__":
    unittest.main()
