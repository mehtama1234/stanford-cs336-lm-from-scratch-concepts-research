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
