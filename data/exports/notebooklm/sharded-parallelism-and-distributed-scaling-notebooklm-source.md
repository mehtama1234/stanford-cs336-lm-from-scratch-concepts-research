# stanford-cs336-lm-from-scratch-concepts-research — Why do giant models split their memory across GPUs instead of copying everything everywhere?

# Sharded Parallelism & Distributed Scaling: Breaking Single-GPU Memory Walls

- **Pinned Primary Source:**
  - `raw-material/sources/lecture_07.py` (*CS336 Lecture 7: Parallelism*, Percy Liang / Tatsu Hashimoto; 26,346 bytes; SHA-256 `7cdec6c6e2b7...`; sections: *Generalized hierarchy*, *Collective operations*, *Data/Tensor/Pipeline parallelism*).
- **Dominant Fundamental Limit:** `boundary_constraint` (a single GPU's HBM capacity cannot hold parameters, gradients, and Adam optimizer states for large models, while multi-GPU interconnects form a steep bandwidth hierarchy).

---

## 1. First-Principles Mechanism (CS336 Lecture 7 Synthesis)

Training a large language model across a cluster extends the single-GPU memory hierarchy outward across devices (`lecture_07.py`):

1. **The Single-GPU Memory Wall:**
   In standard mixed-precision AdamW training, each parameter requires weights (BF16), gradients (BF16), plus FP32 master weights, momentum, and variance—roughly 16 bytes per parameter before activations. A 70B-parameter model needs >1 TB just for static training state, far exceeding an 80 GB A100/H100.
2. **Collectives as the Building Blocks:**
   Distributed training composes four core collectives across `world_size` ranks: **all-gather** (assemble sharded tensors onto every rank), **reduce-scatter** (sum across ranks and leave each rank with a $1/N$ shard), **all-reduce** (= reduce-scatter + all-gather), and **all-to-all** (transpose-style routing for MoE experts).
3. **Matching Parallelism Strategy to Interconnect Bandwidth:**
   - **DDP vs. FSDP / ZeRO:** Standard Data Parallelism (DDP) replicates full parameters and optimizer states on every GPU and runs `all-reduce` on gradients. FSDP/ZeRO shards optimizer states, gradients, and parameters across $N$ data-parallel ranks, using `all-gather` just before a layer's forward/backward and `reduce-scatter` right after—cutting per-GPU static memory by $N\times$ for the same total communication volume as `all-reduce`, overlapped with compute.
   - **Tensor Parallelism (TP):** Splits matrix multiplies along width across GPUs. Because it requires `all-reduce` on activations every layer, it must stay inside fast intra-node NVLink/NVSwitch domains.
   - **Pipeline Parallelism (PP):** Splits layers along depth across nodes. It only sends activations point-to-point (tolerant of slower InfiniBand/Ethernet), but introduces **pipeline bubbles** unless micro-batched with 1F1B or interleaved schedules.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Decomposing `all-reduce` into `reduce-scatter` + `all-gather` proves that ZeRO/FSDP achieves $O(N)$ memory reduction with zero extra asymptotic communication volume compared to replicated DDP.
- **Industrial Lab Signal:** Frontier pretraining combines 3D/5D parallelism (TP inside an 8-GPU NVLink node, FSDP/ZeRO + PP across InfiniBand nodes, plus Expert Parallelism via `all-to-all` for MoEs) and overlaps collective communication with backward-pass matmuls.
- **Industry Production Reality:** Misplaced tensor parallelism across slow Ethernet nodes or un-overlapped FSDP `all-gather` stalls GPUs on network latency; large micro-batches or activation checkpointing are required to balance memory against pipeline bubble overhead.
- **Gap Diagnosis:** Scaling to multi-node clusters fails when teams treat all interconnects as uniform; communication-heavy width sharding (TP) belongs on fast NVLink, while state sharding (FSDP) and depth sharding (PP) bridge slower inter-node links.

---

## 3. Observable Disproof Test

Run mixed-precision AdamW training of a model whose weights + optimizer states exceed single-GPU HBM (e.g., 16 GB per GPU limit for a 4B-parameter state) across 8 GPUs under replicated DDP versus sharded FSDP/ZeRO-3, measuring peak per-GPU memory and step time with communication-compute overlap. If replicated DDP fit within the same per-GPU memory budget without sharding or offloading, the memory-boundary explanation would be falsified.

---

# Why do giant models split their memory across GPUs instead of copying everything everywhere?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** notebook, split, copy, share, wire

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does splitting optimizer states and weights across GPUs let huge models train without blowing up memory or adding extra network traffic?

A giant model's training notebook is far too heavy for one GPU to hold alone. If every GPU keeps a full copy, memory fills up long before the model gets big. Splitting the notebook across GPUs and fetching each page only when needed fits huge models while keeping wire traffic the same.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** FSDP/ZeRO replaces replicated Data Parallelism (DDP `all-reduce`) with sharded state across ranks, running `all-gather` just before a layer computes and `reduce-scatter` right after, paired with Tensor Parallelism inside fast NVLink nodes and Pipeline Parallelism across slower links.
2. **Why it helps:** Sharding weights, gradients, and Adam states across $N$ GPUs cuts per-GPU static memory by $N\times$, and because `all-reduce` equals `reduce-scatter` plus `all-gather`, FSDP transfers the exact same total bytes while overlapping communication with compute.
3. **Why that matters:** It removes the single-GPU HBM capacity ceiling so multi-billion-parameter models can train across clusters matched to each interconnect's speed.
4. **Simple picture:** Eight musicians sharing one giant orchestral score by each holding 1/8th of the pages and passing only the current measure around the table as they play.
5. **What would disprove it:** Train a model whose AdamW training state exceeds single-GPU HBM across 8 GPUs under replicated DDP versus sharded FSDP/ZeRO-3; if replicated DDP fits within the same per-GPU HBM limit without sharding or CPU offloading, the memory-boundary explanation is falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A warehouse team splitting a 10,000-page parts catalog across 10 desks so each clerk only stores 1,000 pages and radios for the needed page on demand.
- **Where the analogy breaks:** Clerks only fetch pages occasionally, whereas FSDP gathers and scatters gigabytes on every layer and depends on asynchronous CUDA streams to hide wire latency behind matrix multiplies.
- **Boundary / counterexample:** If Tensor Parallelism is placed across slow inter-node Ethernet or if FSDP cannot overlap all-gather with compute, wire latency stalls the GPUs.
- **Transfer puzzle:** A 4-node cluster has fast 900 GB/s NVLink inside each 8-GPU node and 50 GB/s Ethernet between nodes, and an engineer splits every matrix multiply (TP=32) across all 32 GPUs. *Why does this grind training to a halt, and how should parallelism be mapped to the two wires?*
  - *Strong answer:* Explains that TP requires per-layer activation all-reduce over the slow 50 GB/s Ethernet; recommends TP=8 inside each NVLink node and FSDP/PP across nodes.
  - *Common misconception:* Claims adding more GPUs always speeds up training regardless of which interconnect carries which collective.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **FSDP / ZeRO Sharding** (splitting the training notebook across GPUs and gathering one layer at a time), **All-Reduce = Reduce-Scatter + All-Gather** (splitting gradient averaging into two steps so memory stays sharded with zero extra wire bytes), **Tensor Parallelism (TP)** (splitting each layer's width across GPUs connected by the fastest local wire), **Pipeline Parallelism (PP)** (splitting layers by depth across slower wires using micro-batches to shrink idle bubbles)
- **Source:** `research/deep-surveys/sharded-parallelism-and-distributed-scaling.md` (SHA-256: `705f9d8944d5a63a…`)
- **What proof does not establish:** Zero extra asymptotic bytes assumes ring/tree collective efficiency and sufficient compute to overlap communication; tiny batch sizes still expose latency.
