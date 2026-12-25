# Sharded State and Bandwidth-Matched Splitting Overcome Single-GPU Memory Limits

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Pinned Primary Source:** `raw-material/sources/lecture_07.py` (*CS336 Lecture 7: Parallelism*, Percy Liang / Tatsu Hashimoto; 26,346 bytes; SHA-256 `7cdec6c6e2b7...`; sections: *Generalized hierarchy*, *Collective operations*, *Data/Width/Depth parallelism*)
- **Dominant Fundamental Limit:** `boundary_constraint` (a single GPU's memory cannot hold weights, gradients, and Adam optimizer states for large models, while multi-GPU links span steep bandwidth tiers)

**Why can sharding model weights and optimizer states across 8 GPUs cut per-GPU memory by 8x without increasing total network traffic?**

Because standard replicated data parallelism already runs an all-reduce across GPUs, which equals one reduce-scatter plus one all-gather. Sharding simply keeps only each GPU's $1/N$ slice in memory between those two collective steps.

---

## 1. First-Principles Mechanism (CS336 Lecture 7 Synthesis)

Training a large language model across a cluster extends memory and compute across multiple chips (`lecture_07.py`):

1. **The Single-GPU Memory Limit:**
   In mixed-precision AdamW training, each parameter needs weights (BF16), gradients (BF16), plus FP32 master weights, momentum, and variance—roughly 16 bytes per parameter before counting activations. A 70B-parameter model needs over 1 TB just for static training state, far above an 80 GB A100 or H100.
2. **Collective Operations as Building Blocks:**
   Distributed training composes four collective operations across `world_size` ranks: **all-gather** (assemble sharded arrays onto every rank), **reduce-scatter** (sum across ranks and leave each rank with a $1/N$ slice), **all-reduce** (equal to reduce-scatter plus all-gather), and **all-to-all** (transpose-style routing for expert layers).
3. **Matching Splitting Strategy to Link Speed:**
   - **Replicated Data Parallelism (DDP) vs. Sharded Data Parallelism (FSDP / ZeRO):** Replicated DDP stores full weights and optimizer states on every GPU and runs `all-reduce` on gradients. FSDP/ZeRO shards optimizer states, gradients, and weights across $N$ ranks, running `all-gather` right before each layer's forward or backward pass and `reduce-scatter` right after—cutting per-GPU static memory by $N\times$ for the exact same total communication volume as `all-reduce`, overlapped with math.
   - **Width Splitting (Matrix-Slice Parallelism):** Splits matrix multiplies along width across GPUs. Because it requires `all-reduce` on activations every layer, it must stay inside fast intra-node NVLink or NVSwitch links.
   - **Depth Splitting (Pipeline Parallelism):** Splits layers along depth across nodes. It sends activations point-to-point (tolerant of slower InfiniBand or Ethernet), but creates **idle pipeline bubbles** unless micro-batched with interleaved schedules.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Decomposing `all-reduce` into `reduce-scatter` plus `all-gather` proves that ZeRO/FSDP achieves $O(N)$ memory reduction with zero extra asymptotic network traffic compared to replicated DDP.
- **Industrial Lab Signal:** Frontier training runs combine multi-axis splitting (width splitting inside an 8-GPU NVLink node, FSDP/ZeRO plus depth splitting across InfiniBand nodes, and `all-to-all` expert routing) and overlap collective transfers with backward-pass matrix multiplies.
- **Industry Production Reality:** Running width splitting across slow Ethernet nodes or failing to overlap FSDP `all-gather` stalls GPUs on network latency; micro-batch tuning and activation checkpointing are required to balance memory against pipeline idle time.
- **Gap Diagnosis:** Multi-node training stalls when teams treat all network links as equal; high-frequency width splitting belongs on fast intra-node NVLink, while state sharding (FSDP) and depth splitting bridge slower inter-node links.

---

## 3. Observable Disproof Test

Run mixed-precision AdamW training of a model whose weights plus optimizer states exceed single-GPU memory (for example, a 16 GB per-GPU cap for a 4B-parameter state) across 8 GPUs under replicated DDP versus sharded FSDP/ZeRO-3, measuring peak per-GPU memory and step time with communication-compute overlap. If replicated DDP fit inside the same per-GPU memory cap without sharding or CPU offloading, the memory-capacity limit explanation would be falsified.
