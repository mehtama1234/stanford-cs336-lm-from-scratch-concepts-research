# Beyond Base Models: Dual-Mode Reasoning (`/think` vs. `/no_think`), SFT-to-RL Pipelines & Template Hygiene

- **Pinned Primary Source:**
  - `raw-material/extracted/hf-smol-training-playbook.mdx` (*The Smol Training Playbook*, section: *Beyond Base Models—Post-Training in 2025*; SHA-256 `d07650af9aac...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (always-on chain-of-thought wastes test-time tokens on trivial queries, while mismatched chat templates silently break benchmark and production behavior).

---

## 1. First-Principles Mechanism (Smol Training Playbook Synthesis)

Turning a strong base checkpoint into a usable assistant (`hf-smol-training-playbook.mdx`, *Beyond Base Models—Post-Training in 2025*) hinges on three practical realities:

1. **Dual-Mode Reasoning (`/think` vs. `/no_think`):**
   Pure reasoning models spend hundreds of `<think>...</think>` tokens even on "What is 2+2?", inflating latency and API cost. Training a single model with explicit chat-template mode switches (`/think` for multi-step math/code/logic, `/no_think` for fast direct replies) lets users and routers allocate test-time compute only when task difficulty justifies it.
2. **Staged Post-Training Pipeline (Mid-Training → SFT → Preference / RLVR):**
   Each stage has a distinct job: mid-training/annealing injects long-context and reasoning priors; Supervised Fine-Tuning (SFT) teaches clean instruction following, tool-call syntax, and `<think>` structure; offline DPO/APO and online RLVR sharpen reasoning accuracy and human preference alignment without destroying base breadth.
3. **Chat-Template & Special-Token Hygiene:**
   A single stray newline, mismatched `<|im_start|>`/`<|im_end|>` delimiter, or unmasked assistant-loss token between training and inference silently collapses eval scores by 5–15 points—proving that post-training engineering is as sensitive to formatting contracts as to loss formulas.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Adaptive test-time compute allocation shows that matching reasoning token budget to query difficulty dominates fixed-length chains on the accuracy-vs-latency Pareto frontier.
- **Industrial Lab Signal:** Modern open models (SmolLM3, Qwen3) standardize on unified dual-mode `/think` & `/no_think` chat templates trained through staged SFT + preference/verifiable RL.
- **Industry Production Reality:** Always-on verbose reasoning breaks interactive latency budgets on simple customer queries, while template drift between training pipelines and serving engines (vLLM/SGLang) is a top source of silent production regressions.
- **Gap Diagnosis:** Optimizing peak reasoning accuracy alone ignores per-query latency economics and exact chat-template parity; real assistant quality depends on adaptive compute routing and strict train-serve formatting contracts.

---

## 3. Observable Disproof Test

Simulate a mixed production workload (70% simple factual queries solvable in 30 direct tokens, 30% hard reasoning queries needing 400 thinking tokens) comparing (a) always-`/no_think`, (b) always-`/think`, and (c) routed dual-mode `/think` + `/no_think`. If routed dual-mode did *not* match always-`/think` accuracy while cutting total generated tokens by >50%, the adaptive-budget explanation would be falsified.
