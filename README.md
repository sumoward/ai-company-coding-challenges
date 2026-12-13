# AI Company Hiring Coding Challenges — Solutions

Tested implementations of publicly available hiring coding challenges from major AI companies.

> **License note**: `anthropic/original_performance_takehome` is based on Anthropic's public take-home repo, whose header grants permission to modify and use while asking not to publish/redistribute solutions publicly. Keep this repository **private**.

## Wiki & AI Lessons Learned

Every challenge has a dedicated wiki page in [`wiki/`](wiki/Home.md) covering the solution architecture, **Engineering Lessons Learned**, and **Using AI & Agents on This Problem**:

- **[Wiki Home](wiki/Home.md)**
- **[AI and Agent Lessons](wiki/AI-and-Agent-Lessons.md)** — cross-cutting lessons from using AI & agents across all 9 challenges

## Challenges Included

| Company | Challenge | Source | Code | Wiki |
| --- | --- | --- | --- | --- |
| **Anthropic** | Original Performance Engineering Take-Home (VLIW SIMD kernel) | Official public repo ([anthropics/original_performance_takehome](https://github.com/anthropics/original_performance_takehome)) | `anthropic/original_performance_takehome/` | [Wiki](wiki/Anthropic-Performance-Takehome.md) |
| **Anthropic** | In-Memory DB (4-level CodeSignal OA: CRUD, prefix scan, TTL, backup/restore, nested transactions) | Publicly reported SWE OA | `anthropic/in_memory_db/` | [Wiki](wiki/Anthropic-In-Memory-DB.md) |
| **Anthropic** | Same-Domain Web Crawler (sync BFS + thread-pool concurrent deduplication) | Publicly reported SWE live coding | `anthropic/web_crawler/` | [Wiki](wiki/Anthropic-Web-Crawler.md) |
| **Anthropic** | Stack Samples to Execution Trace Events (+ inclusive/self-time profiler) | Publicly reported SWE/ML coding | `anthropic/stack_trace_converter/` | [Wiki](wiki/Anthropic-Stack-Trace-Converter.md) |
| **Hugging Face** | Post-Training Internship Take-Home (Best-of-N with weighted PRM selection on MATH-500) | Official public repo ([huggingface/post-training-takehome](https://github.com/huggingface/post-training-takehome)) | `huggingface/post_training_takehome/` | [Wiki](wiki/HuggingFace-Post-Training-Takehome.md) |
| **OpenAI** | Versioned KV Store with binary-safe length-prefix serialization & atomic persistence | Publicly reported SWE coding | `openai/versioned_kv_store/` | [Wiki](wiki/OpenAI-Versioned-KV-Store.md) |
| **OpenAI** | Resumable Iterator (`get_state`/`set_state` for lists, multi-file JSON, nested 2D) | Publicly reported SWE TDD coding | `openai/resumable_iterator/` | [Wiki](wiki/OpenAI-Resumable-Iterator.md) |
| **OpenAI** | Unix `cd` with symlink resolution & cycle detection | Publicly reported SWE coding | `openai/unix_cd_symlinks/` | [Wiki](wiki/OpenAI-Unix-CD-Symlinks.md) |
| **Cognition (Devin)** | "Build Your Own Devin" — sandboxed autonomous coding agent loop with test verification gate | Publicly reported SWE challenge (Cognition has no public repo) | `cognition_devin/mini_devin/` | [Wiki](wiki/Cognition-Mini-Devin.md) |

## Highlight: Anthropic Performance Take-Home Result

- **Baseline**: `147,734` cycles
- **Optimized kernel**: **`1,299` cycles** (**113.7x speedup**)
- Passes **all 9/9** official `tests/submission_tests.py` checks (including beating Claude Opus 4.5's improved-harness benchmark of `1,363` cycles) with `tests/` completely unmodified.

## Running All Tests

```bash
python3 anthropic/original_performance_takehome/tests/submission_tests.py
python3 -m unittest discover -s anthropic/in_memory_db
python3 -m unittest discover -s anthropic/web_crawler
python3 -m unittest discover -s anthropic/stack_trace_converter
python3 -m unittest discover -s huggingface/post_training_takehome
python3 -m unittest discover -s openai/versioned_kv_store
python3 -m unittest discover -s openai/resumable_iterator
python3 -m unittest discover -s openai/unix_cd_symlinks
python3 -m unittest discover -s cognition_devin/mini_devin
```
