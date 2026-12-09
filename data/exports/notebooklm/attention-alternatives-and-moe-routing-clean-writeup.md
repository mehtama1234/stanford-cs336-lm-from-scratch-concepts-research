# Why do modern models skip most tokens and most weights on every step? — Clean Companion Writeup

> **Domain:** `stanford-cs336-lm-from-scratch-concepts-research` · **Fundamental Limit:** `waiting_or_movement` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why do large language models save huge amounts of time by routing each word to a few specialist helpers and keeping a compact running summary instead of re-reading every past word?

Reading every past word and waking up every weight for each new word creates a slow crowd of data traffic. Instead, a smart router sends each word to only a few specialist helpers while a compact summary replaces re-reading the whole history. Skipping most weights and most past words cuts traffic only if the router picks well and periodic full-checks catch exact details.

## 2. 5-Rung Why-Ladder
1. **What changed:** Modern architectures replace dense all-to-all attention and single monolithic MLPs with linear/gated-delta recurrences interleaved with periodic full attention (3:1 or 7:1 hybrids) or sparse block selection, paired with Mixture-of-Experts (MoE) top-k routing.
2. **Why it helps:** Reordering attention into a fixed-size state update avoids scanning a growing KV history on every step, while top-k MoE routing multiplies total stored knowledge without loading or multiplying unused weights per token.
3. **Why that matters:** It breaks the quadratic sequence-length wall and decouples parameter capacity from per-token FLOPs and HBM weight traffic.
4. **Simple picture:** Instead of polling every employee in a 256-person company and re-reading the entire archive to answer one customer email, a receptionist routes the email to 8 specialists who check a one-page running summary.
5. **What would disprove it:** Compare a pure un-gated linear-attention model against a 3:1 gated-hybrid or sparse-attention model on exact multi-key recall at 64K context matched for active FLOPs; if the un-gated fixed-state model matches exact recall past state capacity, the state-bottleneck explanation is falsified.

## 3. Analogy & Where It Breaks
- **Familiar example:** A hospital triage desk sending a patient straight to two relevant specialists with a compact chart summary instead of convening every doctor in the building to read every past lab report.
- **Where it breaks:** Hospital specialists stay idle when not called, whereas GPU experts require load-balancing losses and cross-node all-to-all dispatch so one popular expert does not bottleneck the batch.

## 4. Active-Recall Transfer Check
- **Scenario:** A customer-support center handles 10,000 tickets daily by routing every ticket to all 200 engineers, who each read the customer's entire 5-year email history from scratch.
- **Question:** *How do specialist routing and a running summary fix the bottleneck, and what fails if everyone routes to the same 3 engineers?*
- **Strong answer:** Recommends a triage router sending each ticket to top-k specialists plus a compact case summary with periodic full-history audits, and warns that unbalanced routing creates a queue bottleneck.
- **Common misconception:** Claims routing reduces total headcount (memory) needed rather than per-ticket work.
