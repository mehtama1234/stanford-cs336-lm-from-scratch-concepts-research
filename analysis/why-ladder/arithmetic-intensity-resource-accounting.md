# Resource Accounting: FLOPs, Memory Footprint & Arithmetic Intensity

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:arithmetic-intensity-resource-accounting`
- **Kind:** `course_concept`
- **Source:** `raw-material/lecture_02.py`
- **SHA-256:** `f731b3849afc970a062f1fe692d7d80f5952cf82c2a4f6f2803a8fb9a9dabfd6`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Account explicitly for every tensor's parameter/gradient/optimizer memory bytes and matrix-multiply FLOPs per byte moved (arithmetic intensity) before tuning code.
2. **Why it helps:** Comparing an operation's FLOPs-per-byte against the GPU's compute-to-bandwidth ridge point immediately reveals whether runtime is limited by math units or waiting on HBM memory transfers.
3. **Why that matters (`waiting_or_movement` limit):** Exposes the waiting_or_movement bottleneck where fast GPU tensor cores sit idle waiting for bytes from off-chip memory.
4. **Simple picture:** A fast chef who can chop 100 carrots a minute still sits idle if the pantry runner only brings one carrot every ten seconds.
5. **Disproof test:** If doubling GPU math speed (TFLOPs) doubled wall-clock speed on low-arithmetic-intensity elementwise or batch-1 ops without raising memory bandwidth, memory movement would not be the bound.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `math`, `fetch`, `wait`, `chip`, `speed`
- **Question & purpose:** Why can a super-fast graphics chip run ten times slower than its advertised math speed on simple neural network layers?
- **Plain answer:** Every calculation needs numbers fetched from main chip memory before math units can run. Big matrix multiplies reuse each fetched number many times, keeping the chip busy. Simple step-by-step operations do tiny math per fetch, so the chip spends most of its time waiting on memory instead of running at peak speed.
- **Answer-changing condition:** When batch size is large enough that each fetched weight is reused hundreds of times, math speed replaces memory fetching as the limit.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** A bricklayer lays bricks quickly when a full pallet sits beside the wall, but stalls whenever a helper carries only one brick across the yard per trip.
- **What the analogy does NOT preserve:** Physical pallets have one storage tier, whereas GPUs have multi-level caches (HBM, L2, SRAM) with sharply different sizes and bandwidths.
- **Unfamiliar transfer puzzle:** An engineer upgrades to a GPU with 2x higher peak math throughput but the same memory bandwidth; their activation-function loop shows 0% speedup while large matrix layers speed up 1.9x. Why?
- **Same mechanism:** Elementwise activations have tiny arithmetic intensity (few FLOPs per byte moved) and remain memory-bandwidth bound, whereas large matrix multiplies reuse data enough to be compute bound.

### Transfer Rubric

- **Strong:** Computes or explains the FLOPs-per-byte contrast: elementwise ops are bound by memory bandwidth while large matrix multiplies cross the ridge point into compute bound.
- **Partial:** Notes that activations are memory bound without explaining data reuse or the compute-to-bandwidth ratio.
- **Misconception:** Blames Python overhead alone and assumes rewriting the elementwise loop in C++ will unlock 2x speedup.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Arithmetic Intensity (FLOPs/Byte)** | How much math the chip does for every byte fetched from memory. |
| **Compute-Bound vs. Memory-Bound** | Whether runtime is limited by math speed or by waiting for bytes to arrive. |

### Evidence Boundaries

- **Boundaries:** Lecture 2 derives exact FLOPs (6*N*D training rule) and AdamW memory bytes; real hardware utilization also depends on kernel launch latency and occupancy.
- **Verification script:** `none`
- **Source spans:**
  - raw-material/lecture_02.py (tensors_memory, tensor_operations_flops, arithmetic_intensity)
