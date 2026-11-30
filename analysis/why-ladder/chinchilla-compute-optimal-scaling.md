# Why Compute-Optimal Training Balances Model Size and Data Tokens Together

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cs336-chinchilla-scaling-laws`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/lecture_09.txt`
- **SHA-256:** `95b4a84cd07157e9ea74156ae850d018215feecd4e83bb41a28aa4e370d631ed`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** IsoFLOP scaling laws fit loss as a power law in both model size N and training tokens D under a fixed compute budget C ≈ 6ND.
2. **Why it helps:** Allocating extra compute roughly equally to growing model size and growing training tokens avoids starving a huge model of data or saturating a tiny model with too much data.
3. **Why that matters (`sample_support` limit):** Training compute is a fixed budget, and both finite capacity and finite sample support impose irreducible error floors if either side is neglected.
4. **Simple picture:** Hiring a genius analyst with only three pages of notes fails just like giving a toddler an entire library; both brain size and reading time must grow together.
5. **Disproof test:** If inference cost dominates total lifetime compute, over-training a smaller model far past the training-optimal token ratio beats the Chinchilla split.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `budget`, `size`, `notes`, `balance`, `error`
- **Question & purpose:** With a fixed study budget, should you build a bigger notebook or read more examples?
- **Plain answer:** Spending your whole budget on a giant notebook leaves no time to fill it with notes, so error stays high. Reading endless notes into a tiny notebook fills every page and loses detail. Splitting new budget in balance between size and notes reaches the lowest error for the same spend.
- **Answer-changing condition:** If you will carry and read the notebook millions of times afterward, making the notebook smaller and studying longer saves total cost.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Building a restaurant where kitchen capacity and dining-room seating must grow together so neither stays idle.
- **What the analogy does NOT preserve:** Kitchen seating scales in discrete tables, whereas training loss follows smooth empirical power laws that shift when data quality or inference budgets change.
- **Unfamiliar transfer puzzle:** A lab has a fixed simulation budget to train a weather forecaster. Doubling grid resolution halves how many historical storms it can simulate. How should it pick resolution versus storm count?
- **Same mechanism:** Both model capacity and training-sample count contribute diminishing power-law reductions in error under a fixed compute product.

### Transfer Rubric

- **Strong:** Runs small fixed-budget sweeps across resolution/sample pairs to locate the minimum-error balance, adjusting smaller if serving cost dominates.
- **Partial:** Notes that both resolution and storm count matter without proposing fixed-budget curves to find the split.
- **Misconception:** Always maximizes model size first regardless of how few examples remain in the budget.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **IsoFLOP curve** | A plot of validation error across model sizes that all spend the exact same total training compute. |
| **Chinchilla scaling** | Empirical finding that training-optimal model size and token count should scale roughly proportionally with compute. |

### Evidence Boundaries

- **Boundaries:** Covers training-compute-optimal scaling from CS336 Lecture 9; inference-optimal over-training intentionally departs from this ratio.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/lecture_09.txt: Slide 1 'SCALING LAWS - BASICS' and IsoFLOP frontier
