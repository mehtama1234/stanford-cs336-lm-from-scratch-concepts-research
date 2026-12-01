# Why should an assistant switch thinking mode on and off instead of writing long chains for every question?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** switch, simple, hard, format, waste

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does letting one model toggle between quick direct replies and deep step-by-step reasoning beat forcing long thought chains on every query?

Forcing a model to write hundreds of hidden thinking words for a simple greeting creates huge latency and token waste, while turning thinking off fails on hard math and code. Adding a clean switch in the chat format lets one model answer simple questions fast and save long thinking for hard puzzles. Even one tiny bug in the chat format breaks the switch.

## 5-Rung Why-Ladder (Fundamental Limit: `incentive_or_proxy_gap`)
1. **What changed:** Dual-mode post-training (`/think` vs. `/no_think` in SmolLM3 / Qwen3) trains a single model through staged SFT + preference/RLVR with strict chat-template contracts to toggle reasoning chains on demand.
2. **Why it helps:** Routing simple queries to direct `/no_think` generation avoids spending 10x unnecessary test-time tokens while preserving full `<think>` multi-step reasoning on hard tasks, and strict train-serve template parity prevents silent 5-15 point format regressions.
3. **Why that matters:** It resolves the incentive/proxy gap where optimizing peak reasoning accuracy alone bloats serving latency and cost on everyday traffic.
4. **Simple picture:** A mathematician who answers 'What is 2 plus 2?' immediately out loud instead of filling three chalkboards with formal proofs, while still using the chalkboard whenever a genuinely hard theorem arrives.
5. **What would disprove it:** Simulate a 70% simple / 30% hard mixed workload comparing always-`/no_think`, always-`/think`, and routed dual-mode `/think` + `/no_think`; if routed dual-mode did not match always-`/think` accuracy while cutting total generated tokens by >50%, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A support desk with an express fast-lane for password resets and a specialist escalation desk for complex outages, instead of making password resets sit through a 30-minute engineering review.
- **Where the analogy breaks:** Human desks use two separate teams, whereas a dual-mode LLM uses the exact same model weights conditioned on a single system-prompt control token (`/think` vs. `/no_think`).
- **Boundary / counterexample:** If 100% of a specialized deployment's traffic consists of hard competition math or theorem proving, `/no_think` mode adds no serving savings.
- **Transfer puzzle:** A legal search app runs a deep 10-minute case-law synthesis pipeline on every query—even when a lawyer just types 'find statute 402(b)'—making search feel unusable. *What proxy trap caused this latency problem, and how does a dual-mode switch fix it without losing deep synthesis?*
  - *Strong answer:* Identifies optimizing peak complex-query quality while ignoring simple-query latency waste, prescribing a dual-mode fast-lookup vs. deep-synthesis switch with strict query routing.
  - *Common misconception:* Claims every query benefits equally from maximum test-time compute.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Hybrid / Dual-Mode Reasoning (`/think` vs. `/no_think`)** (one model with a prompt switch toggling between fast direct replies and deep chains of thought), **Adaptive Test-Time Compute Allocation** (spending long thinking budgets only on hard queries to cut token waste), **Staged Post-Training Pipeline (Mid-Train -> SFT -> DPO/RLVR)** (separating knowledge injection, format teaching, and preference/verifier sharpening), **Chat-Template Train-Serve Parity** (keeping special tokens and delimiters identical from training through production serving)
- **Source:** `research/deep-surveys/smol-post-training-hybrid-thinking-and-chat-templates.md` (SHA-256: `353589b8e89433bc…`)
- **What proof does not establish:** Dual-mode routing saves tokens when difficulty is known or accurately classified, but a poor router that sends hard queries to `/no_think` will drop accuracy.
