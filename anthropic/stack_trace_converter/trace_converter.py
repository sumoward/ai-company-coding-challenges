"""
Anthropic SWE/ML Coding Challenge: Stack Samples to Execution Trace Events

Given periodic profiler stack samples:
    Sample(timestamp, stack=[root_fn, ..., leaf_fn])
Convert them into ordered execution trace events:
    TraceEvent(kind="enter" | "exit", name=fn_name, timestamp=ts)

Follow-up included:
- Compute inclusive and self-time duration per function from the reconstructed trace.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, Sequence


@dataclass(frozen=True)
class StackSample:
    timestamp: float
    stack: tuple[str, ...]


@dataclass(frozen=True)
class TraceEvent:
    kind: Literal["enter", "exit"]
    name: str
    timestamp: float


def samples_to_trace(
    samples: Sequence[StackSample],
    close_at: float | None = None,
) -> list[TraceEvent]:
    """
    Reconstruct enter/exit trace events from periodic stack samples.

    At each sample, compare with the previous stack to find the longest common
    prefix: exit unmatched frames in LIFO order, then enter new frames in FIFO order.
    If `close_at` is provided, emit exit events for remaining open frames at that timestamp.
    """
    events: list[TraceEvent] = []
    prev_stack: tuple[str, ...] = ()

    for sample in samples:
        curr = sample.stack
        common = 0
        limit = min(len(prev_stack), len(curr))
        while common < limit and prev_stack[common] == curr[common]:
            common += 1

        # Exit frames that ended (LIFO)
        for idx in range(len(prev_stack) - 1, common - 1, -1):
            events.append(TraceEvent("exit", prev_stack[idx], sample.timestamp))

        # Enter new frames (FIFO)
        for idx in range(common, len(curr)):
            events.append(TraceEvent("enter", curr[idx], sample.timestamp))

        prev_stack = curr

    if close_at is not None:
        for idx in range(len(prev_stack) - 1, -1, -1):
            events.append(TraceEvent("exit", prev_stack[idx], close_at))

    return events


def compute_function_times(
    events: Sequence[TraceEvent],
) -> dict[str, dict[str, float]]:
    """
    Compute total inclusive and self-time per function from balanced trace events.
    Handles recursive calls cleanly (inclusive time counts outer-most span only).
    """
    active_stack: list[tuple[str, float, float]] = []  # (name, enter_ts, child_time)
    recursion_depth: dict[str, int] = defaultdict(int)
    inclusive: dict[str, float] = defaultdict(float)
    self_time: dict[str, float] = defaultdict(float)

    for ev in events:
        if ev.kind == "enter":
            active_stack.append((ev.name, ev.timestamp, 0.0))
            recursion_depth[ev.name] += 1
        else:
            if not active_stack or active_stack[-1][0] != ev.name:
                raise ValueError(f"Mismatched exit event: {ev}")
            name, start_ts, child_dur = active_stack.pop()
            dur = ev.timestamp - start_ts
            recursion_depth[name] -= 1
            if recursion_depth[name] == 0:
                inclusive[name] += dur
            self_time[name] += dur - child_dur
            if active_stack:
                p_name, p_start, p_child = active_stack[-1]
                active_stack[-1] = (p_name, p_start, p_child + dur)

    return {
        fn: {"inclusive": inclusive[fn], "self": self_time[fn]}
        for fn in sorted(self_time.keys())
    }
