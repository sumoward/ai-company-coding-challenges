# Cognition (Devin) — "Build Your Own Devin" Autonomous Coding Agent

- **Source**: Publicly reported Cognition SWE hiring challenge (Cognition has no public take-home repo)
- **Code**: `cognition_devin/mini_devin/agent.py`
- **Tests**: `cognition_devin/mini_devin/test_agent.py` (3/3 passing)

---

## Problem Summary

Build a working autonomous coding agent loop ("Mini Devin") that inspects a codebase, runs tests, diagnoses failures, edits files, re-runs tests, and iterates until the task succeeds—with a pluggable LLM backend and safety guardrails.

---

## Solution Architecture

- **`WorkspaceTools`**: Sandboxed file & shell interface (`list_files`, `read_file`, `write_file`, `edit_file`, `run_command` with subprocess timeout). Resolves all paths via `os.path.realpath` and raises `WorkspaceSecurityError` on any path-traversal escape (`../etc/passwd`).
- **`PolicyBackend` Protocol**: Clean abstraction decoupled from any specific vendor, with `OpenAICompatiblePolicy` for live LLM calls and deterministic policies for offline/CI testing.
- **`MiniDevinAgent`**: Runs an iterative `action -> tool dispatch -> observation` loop up to `max_steps`, recording full `StepRecord` trajectories.
- **External Verification Gate**: When the policy emits `finish`, the agent executes `verify_cmd` (e.g., `python -m unittest discover`). If verification fails, the agent rejects the premature `finish`, feeds the failing test output back into the trajectory, and forces continued iteration.

---

## Engineering Lessons Learned

- **A working loop early beats an elaborate design that never runs**: Keeping the tool set minimal (`list_files`, `read_file`, `edit_file`, `run_command`, `finish`) and structured JSON actions makes the agent reliable and easy to debug.
- **Never trust an agent's self-reported completion**: An external verification gate (`verify_cmd`) turns "I think I fixed it" into deterministic proof—and directly prevents premature stopping.
- **Exact-match `edit_file` (`count == 1`) prevents silent mis-edits**: Requiring `old_str` to match uniquely fails loudly instead of corrupting the wrong occurrence.
- **Sandbox path checks must use `os.path.realpath`**: Checking `realpath(full).startswith(root + os.sep)` defeats both `../` traversal and symlink escapes.

---

## Using AI & Agents on This Problem

- **Test the harness itself deterministically**: Pairing `MiniDevinAgent` with `_DeterministicBugfixPolicy` and `_PrematureFinishPolicy` against a real temporary broken Python repo tests the entire agent loop, subprocess runner, edit tool, sandbox, and verification gate with zero API keys and zero flakiness.
- **Meta-lesson**: Building a mini coding agent makes it immediately obvious why real agents (like Devin) rely heavily on tight feedback loops, immutable test gates, and structured observations rather than one-shot code generation.
