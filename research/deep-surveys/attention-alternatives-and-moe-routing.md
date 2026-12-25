# Selective Routing Cuts Memory Traffic Across Long Contexts and Large Models

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Pinned Primary Source:** `raw-material/sources/lecture_04.txt` (*CS336 Lecture 4: Attention Alternatives and Mixtures of Experts*, Tatsu Hashimoto; 8,683 bytes; SHA-256 `fedb50eac16e...`; sections: *Linear attention*, *Recurrent form / Mamba-2 / Gated Delta Net*, *Sparse adaptation (DSA)*, *Mixture of experts & Top-k routing*)
- **Dominant Fundamental Limit:** `waiting_or_movement` (moving past keys and values across long sequences and reading every feed-forward weight for every text piece forces chips to spend time waiting on memory instead of doing math)

**Why do standard language models slow down on long texts and large parameter counts even when most past words and most stored weights are irrelevant to the next text piece?**

A standard attention network compares every new text piece against every earlier text piece and runs every text piece through the entire feed-forward block. Both habits move far more numbers out of chip memory than the next prediction actually needs.

---

## 1. First-Principles Mechanism (CS336 Lecture 4 Synthesis)

Lecture 4 (`lecture_04.txt`) breaks the link between model size, sequence length, and per-step work along two independent paths:

1. **Shrinking Long-Sequence Memory Traffic via Linear and Gated Recurrences:**
   Dropping the normalizing exponential step in attention lets us regroup the matrix multiplications from $(n \times n) \cdot (n \times d_v)$ into $(n \times d_k) \cdot (d_k \times d_v)$. That single regrouping drops sequence work from quadratic $O(n^2)$ to linear $O(n d_k d_v)$. Written step by step, the model updates a fixed-size summary table $S_t = S_{t-1} + k_t v_t^\top$ and reads $y_t = q_t^\top S_t$, so memory use per generated text piece stays constant no matter how long the prompt grows. Adding a per-step forget weight $\gamma_t$ (as in RetNet and Mamba-2) and selective key erasure $(I - \beta_t k_t k_t^\top)$ (as in Gated Delta Net) keeps parallel training fast while keeping generation memory flat. In practice, models such as MiniMax M1 (7 linear layers per 1 full layer) and Qwen 3.5 or Nemotron 3 (3 gated layers per 1 full layer) keep periodic full-attention layers for exact long-range lookup, while DeepSeek Sparse Attention uses a small index scorer to pick only the top-$k$ key blocks.
2. **Separating Total Capacity from Active Math via Expert Routing:**
   Replacing one huge feed-forward block with $E$ smaller expert blocks and a lightweight router lets each text piece activate only the top-$k$ experts (for example, Switch $k=1$, Mixtral $8$ choose $2$, or DeepSeek-V3 $256$ choose $8$ routed experts plus $1$ shared expert). Total stored knowledge grows without raising the math operations spent per text piece.
3. **Training Hard Choices Without Router Collapse:**
   Picking discrete top-$k$ experts has no smooth slope for standard backpropagation, and naive routers often dump every text piece onto the same few experts. Instead of high-variance reinforcement updates, production systems add load-balancing penalties (or bias adjustments without extra loss terms) and small random noise so every expert stays busy across devices.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Regrouping $Q(K^\top V)$ and updating a fixed summary table with erasure rules proves an exact mathematical link between parallel chunk training and constant-memory step-by-step generation, while top-$k$ routing separates parameter count from active math operations.
- **Industrial Lab Signal:** Open frontier models (DeepSeek-V3 with 256 routed, 8 active, and 1 shared expert; Qwen 3.5 with 3:1 gated-to-full hybrids; MiniMax M1 with 7:1 linear hybrids) pair fine-grained expert routing with hybrid or sparse attention to train faster and serve long prompts at lower cost.
- **Industry Production Reality:** Expert routing requires heavy all-to-all communication across multi-node clusters and still needs enough chip memory to hold all inactive expert weights; pure linear attention without periodic full-attention layers or erasure gating loses accuracy on exact lookup across long documents.
- **Gap Diagnosis:** Dense attention and dense feed-forward blocks waste memory bandwidth hauling every past text piece and every weight for every step; selective routing across past positions and across expert blocks trades a tiny routing cost for large drops in data movement.

---

## 3. Observable Disproof Test

Compare a 100%-linear-attention model (no full-attention layers, no forget gate, no erasure) against a 3:1 gated-hybrid or sparse-attention model on an exact multi-key lookup task at 64K text pieces, matched for active math operations. If the un-gated fixed-state linear model matches exact key-value recall once the sequence outgrows the $d_k \times d_v$ table capacity, the fixed-state capacity limit explanation would be falsified.
