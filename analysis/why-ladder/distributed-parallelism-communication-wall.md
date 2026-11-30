# Multi-GPU Parallelism: Data/Tensor Sharding & Collective Communication

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:distributed-parallelism-communication-wall`
- **Kind:** `course_concept`
- **Source:** `raw-material/lecture_07.py`
- **SHA-256:** `7cdec6c6e2b78afd667c98e2826efea637bb076cd926c45b4f404b0528c42e60`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Orchestrate multi-GPU training across Data, ZeRO/FSDP, Tensor, and Pipeline parallelism using bandwidth-matched collectives (all_reduce, reduce_scatter, all_gather) overlapped with compute.
2. **Why it helps:** Sharding optimizer states and weights fits giant models across devices, while overlapping collective communication with matrix compute hides interconnect transfer latency.
3. **Why that matters (`waiting_or_movement` limit):** Confronts the waiting_or_movement interconnect wall ('compute is far from data') when scaling beyond a single GPU's memory and FLOPs.
4. **Simple picture:** Splitting a huge puzzle across eight tables speeds up assembly only if workers spend more time snapping pieces together than walking pieces back and forth between tables.
5. **Disproof test:** If placing tensor-parallel splits across slow inter-node links scaled linearly with GPU count without communication stalls, interconnect bandwidth would not bound parallelism strategy.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `split`, `link`, `send`, `wait`, `overlap`
- **Question & purpose:** Why does adding twice as many graphics chips rarely make training twice as fast unless you split the work carefully?
- **Plain answer:** Splitting one giant model across many chips forces them to send partial answers over links between chips. Slow links make fast chips sit and wait. Good parallel designs place heavy chatter on fast local links, split memory across chips, and overlap sending old results while computing new ones.
- **Answer-changing condition:** If each chip trains on huge independent batches with very rare syncing, link speed matters far less and scaling stays nearly linear.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Eight painters finish a house fast when each paints one whole room, but slow down if all eight share one paint bucket across the yard.
- **What the analogy does NOT preserve:** Painters work independently until done, whereas synchronous gradient steps require exact mathematical collective reductions (all-reduce / reduce-scatter) every iteration.
- **Unfamiliar transfer puzzle:** An engineer puts Tensor Parallelism across two separate servers connected by slow Ethernet instead of inside one NVLink server, and training slows down 4x. Why?
- **Same mechanism:** Tensor Parallelism requires high-frequency all-reduce synchronization inside every transformer layer; running it across slow inter-node links makes communication wait dominate layer compute.

### Transfer Rubric

- **Strong:** Identifies that Tensor Parallelism requires per-layer all-reduce traffic that saturates slow inter-node links, and prescribes keeping TP intra-node (NVLink) while using DP/Pipeline across nodes.
- **Partial:** Notes Ethernet is slower than NVLink, without distinguishing why Tensor Parallelism is far more communication-heavy per layer than Data or Pipeline Parallelism.
- **Misconception:** Assumes increasing the number of Ethernet-linked GPUs will eventually amortize Tensor Parallel synchronization cost.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Collective Operations (All-Reduce / Reduce-Scatter)** | Structured group syncing rules for combining and sharing partial numbers across chips. |
| **Compute-Communication Overlap** | Hiding link send time by transferring finished chunks while math units compute the next chunk. |

### Evidence Boundaries

- **Boundaries:** Lecture 7 benchmarks torch.distributed collectives and DP/TP tradeoffs; exact scaling efficiency depends on cluster topology (NVLink vs. InfiniBand).
- **Verification script:** `none`
- **Source spans:**
  - raw-material/lecture_07.py (collective_operations, all_reduce, reduce_scatter, data_parallelism, tensor_parallelism: 'compute is far from data')
