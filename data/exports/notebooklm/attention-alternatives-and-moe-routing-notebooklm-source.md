# stanford-cs336-lm-from-scratch-concepts-research — Why do modern models skip most tokens and most weights on every step?

# Attention Alternatives & Mixture-of-Experts Routing: Decoupling Capacity from Per-Token Compute

- **Pinned Primary Source:**
  - `raw-material/sources/lecture_04.txt` (*CS336 Lecture 4: Attention Alternatives and Mixtures of Experts*, Tatsu Hashimoto; 8,683 bytes; SHA-256 `fedb50eac16e...`; sections: *Linear attention*, *Recurrent form / Mamba-2 / Gated Delta Net*, *Sparse adaptation (DSA)*, *Mixture of experts & Top-k routing*).
- **Dominant Fundamental Limit:** `waiting_or_movement` (quadratic $O(n^2)$ attention score/KV movement across long contexts and dense MLP weight traffic per token force architectural sparsity and state-compressed recurrences).

---

## 1. First-Principles Mechanism (CS336 Lecture 4 Synthesis)

Standard dense Transformers couple every token to every previous token in attention ($O(n^2 d_k + n^2 d_v)$) and route every token through the entire feed-forward MLP. Lecture 4 (`lecture_04.txt`) breaks this coupling along two orthogonal axes:

1. **Sequence-Length Scaling via Linear/Gated Recurrences & Hybrids:**
   Removing the softmax $\rho$ in $\text{Attn}(Q, K, V) = Q(K^\top V)$ reorders matrix multiplication from $(n \times n) \cdot (n \times d_v)$ down to $(n \times d_k) \cdot (d_k \times d_v)$, cutting sequence complexity from $O(n^2)$ to $O(n d_k d_v)$. In recurrent form, $S_t = S_{t-1} + k_t v_t^\top$ and $y_t = q_t^\top S_t$, yielding a fixed-size state $S_t$ during decoding. Adding per-step decay $\gamma_t$ (RetNet / Mamba-2) and selective key-direction erasure $(I - \beta_t k_t k_t^\top)$ (Gated Delta Net) preserves parallel training while keeping inference constant-memory per step. In practice, models like MiniMax M1 (7:1 linear-to-full) and Qwen 3.5 / Nemotron 3 (3:1 hybrid) interleave periodic full-attention layers to retain exact long-range recall, while DeepSeek Sparse Attention (DSA) uses a lightweight indexer to select top-$k$ key blocks.
2. **Capacity-Compute Decoupling via Mixture-of-Experts (MoE):**
   Replacing a single dense MLP with $E$ smaller expert MLPs and a lightweight router activates only top-$k$ experts per token (e.g., Switch $k=1$, Mixtral $8$ choose $2$, DeepSeek-V3 $256$ choose $8$ routed + $1$ shared fine-grained expert). Total parameter capacity grows without increasing per-token FLOPs.
3. **Training Non-Differentiable Sparse Routes:**
   Hard top-$k$ routing is non-differentiable and risks router collapse (all tokens piling onto a few experts). Rather than high-variance REINFORCE, production MoEs use auxiliary load-balancing losses (or auxiliary-loss-free bias updates) and stochastic jitter to keep experts evenly utilized across devices.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Associative reordering $Q(K^\top V)$ and fast-weight / delta-rule state updates establish an exact duality between parallel chunked training and $O(1)$-state recurrent inference, while sparse top-$k$ routing separates parameter count from active FLOPs.
- **Industrial Lab Signal:** Frontier open models (DeepSeek-V3 with 256 routed / 8 active + 1 shared expert; Qwen 3.5 3:1 GDN-attention hybrids; MiniMax M1 7:1 linear hybrids) combine fine-grained MoE experts with hybrid or sparse attention to train faster and serve long contexts cheaply.
- **Industry Production Reality:** MoEs require complex all-to-all dispatch across multi-node clusters and suffer memory-capacity bottlenecks if total weights exceed single-node HBM; pure linear attention without periodic full-attention layers or gating degrades on exact needle-in-a-haystack retrieval.
- **Gap Diagnosis:** Dense attention and dense MLPs waste memory bandwidth moving $O(n)$ KV history and all model weights for every token; selective routing (across tokens in attention, across experts in MLPs) trades small routing overhead for order-of-magnitude reductions in data movement.

---

## 3. Observable Disproof Test

Compare a 100%-linear-attention model (no full-attention layers, no gating/erasure) against a 3:1 gated-hybrid or sparse-attention model on an exact multi-key associative recall task at context length 64K, matched for active FLOPs. If the un-gated fixed-state linear model matches exact key-value retrieval accuracy as context length scales past state capacity $d_k \times d_v$, the fixed-state information-bottleneck explanation would be falsified.

---

# Why do modern models skip most tokens and most weights on every step?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** specialist, summary, skip, route, crowd

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do large language models save huge amounts of time by routing each word to a few specialist helpers and keeping a compact running summary instead of re-reading every past word?

Reading every past word and waking up every weight for each new word creates a slow crowd of data traffic. Instead, a smart router sends each word to only a few specialist helpers while a compact summary replaces re-reading the whole history. Skipping most weights and most past words cuts traffic only if the router picks well and periodic full-checks catch exact details.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Modern architectures replace dense all-to-all attention and single monolithic MLPs with linear/gated-delta recurrences interleaved with periodic full attention (3:1 or 7:1 hybrids) or sparse block selection, paired with Mixture-of-Experts (MoE) top-k routing.
2. **Why it helps:** Reordering attention into a fixed-size state update avoids scanning a growing KV history on every step, while top-k MoE routing multiplies total stored knowledge without loading or multiplying unused weights per token.
3. **Why that matters:** It breaks the quadratic sequence-length wall and decouples parameter capacity from per-token FLOPs and HBM weight traffic.
4. **Simple picture:** Instead of polling every employee in a 256-person company and re-reading the entire archive to answer one customer email, a receptionist routes the email to 8 specialists who check a one-page running summary.
5. **What would disprove it:** Compare a pure un-gated linear-attention model against a 3:1 gated-hybrid or sparse-attention model on exact multi-key recall at 64K context matched for active FLOPs; if the un-gated fixed-state model matches exact recall past state capacity, the state-bottleneck explanation is falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A hospital triage desk sending a patient straight to two relevant specialists with a compact chart summary instead of convening every doctor in the building to read every past lab report.
- **Where the analogy breaks:** Hospital specialists stay idle when not called, whereas GPU experts require load-balancing losses and cross-node all-to-all dispatch so one popular expert does not bottleneck the batch.
- **Boundary / counterexample:** If routing collapses onto a few experts or if a task demands exact recall across 100K tokens without periodic full-attention layers, sparse and linear shortcuts lose accuracy.
- **Transfer puzzle:** A customer-support center handles 10,000 tickets daily by routing every ticket to all 200 engineers, who each read the customer's entire 5-year email history from scratch. *How do specialist routing and a running summary fix the bottleneck, and what fails if everyone routes to the same 3 engineers?*
  - *Strong answer:* Recommends a triage router sending each ticket to top-k specialists plus a compact case summary with periodic full-history audits, and warns that unbalanced routing creates a queue bottleneck.
  - *Common misconception:* Claims routing reduces total headcount (memory) needed rather than per-ticket work.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Gated Delta Net / Linear Attention Duality** (a compact running summary that trains in parallel chunks and decodes in constant memory per step), **Hybrid Attention Ratio (e.g., 3:1 / 7:1)** (mixing fast summary layers with occasional full-check layers for exact recall), **Mixture-of-Experts (MoE) Top-k Routing** (sending each token to only a few specialist subnetworks instead of waking every weight), **Load-Balancing Auxiliary Loss** (a training nudge that keeps tokens spread evenly across specialists)
- **Source:** `research/deep-surveys/attention-alternatives-and-moe-routing.md` (SHA-256: `aa2cb9eb2d5c71be…`)
- **What proof does not establish:** Lecture 4 notes that hybrid ratios (3:1, 7:1) and fine-grained MoE setups show strong empirical results, but controlled ablations across every combination remain incomplete.
