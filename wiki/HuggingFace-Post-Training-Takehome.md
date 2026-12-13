# Hugging Face — Post-Training Internship Take-Home (Best-of-N Weighted PRM)

- **Source**: [huggingface/post-training-takehome](https://github.com/huggingface/post-training-takehome)
- **Code**: `huggingface/post_training_takehome/best_of_n.py`
- **Tests**: `huggingface/post_training_takehome/test_best_of_n.py` (5/5 passing)

---

## Problem Summary

Replicate the **Best-of-N sampling with weighted Process Reward Model (PRM) selection** baseline from Hugging Face's *Scaling Test-Time Compute with Open Models*:
1. Filter 20 level 1–3 problems from `HuggingFaceH4/MATH-500` and evaluate an `N = 1` greedy baseline (`Qwen/Qwen2.5-1.5B-Instruct`).
2. Sample `N = 16` independent solutions per problem and score each with `Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B` using the **last-step prediction** normalized with a sigmoid.
3. Group solutions by extracted `\boxed{answer}`, sum PRM rewards per group, and select the highest-weight answer.
4. Export results + a Hugging Face Hub dataset card.
5. Analyze greedy vs weighted Best-of-N and accuracy scaling across `N = 1, 2, 4, 8, 16`.

---

## Solution Architecture

- `extract_boxed_answer(text)`: Stack/depth-based parser scanning from the last `\boxed{` so nested LaTeX braces like `\boxed{\frac{3}{4}}` extract cleanly without regex fragility.
- `select_weighted_best_of_n`, `select_majority_vote`, `select_max_reward`: Side-by-side aggregators operating on `ScoredCandidate` objects (whose `final_reward` uses `step_rewards[-1]`).
- `analyze_scaling_by_n`: Evaluates all three aggregators across sample budgets `N` to quantify test-time compute scaling.
- `generate_dataset_card`: Produces a Hub-ready YAML-frontmatter Markdown dataset card summarizing accuracy and listing problems recovered over greedy decoding.
- Dual execution modes: `--mode hf` loads the real Qwen + Skywork models (`trust_remote_code=True`) on GPU/CPU; `--mode demo` runs deterministically with zero downloads.

---

## Engineering Lessons Learned

- **Never parse `\boxed{...}` with naive regex**: `r"\\boxed\{([^}]+)\}"` breaks on `\boxed{\frac{1}{2}}` because of the inner `}`. A simple brace-depth counter handles arbitrary nesting in 15 lines.
- **Why weighted Best-of-N beats both majority vote and max-reward**: Majority vote fails when a model makes the same confident mistake repeatedly; max-reward can be fooled by a single noisy high-scoring outlier. Summing PRM scores per answer group combines consensus with verifier confidence.
- **Numerically stable sigmoid**: Branching on `x >= 0` avoids `OverflowError` on large negative logits.

---

## Using AI & Agents on This Problem

- **Decouple ML plumbing from algorithmic logic**: On a CPU-only VM without 3GB model weights, separating pure evaluation/selection/parsing functions from `run_hf_pipeline` lets the agent unit-test every non-trivial piece (nested braces, PRM tie-breaking, scaling curves, dataset card generation) in <10ms.
- **Verify model-loading quirks from upstream docs**: The Skywork PRM requires `trust_remote_code=True` and sigmoid normalization of raw logits—reading the official repo README caught both before writing code.
