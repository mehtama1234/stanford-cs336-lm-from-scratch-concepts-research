# Fast On-Chip Tiling and Operation Fusion Decide Real GPU Speed

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Pinned Primary Sources:**
  - `raw-material/sources/lecture_05.txt` (*CS336 Lecture 5: GPUs*, Tatsu Hashimoto; 9,365 bytes; SHA-256 `eebc8f9b2626...`; sections: *Anatomy of a GPU*, *The roofline model*, *Operator fusion, recomputation, coalescing, tiling*)
  - `raw-material/sources/lecture_06.py` (*CS336 Lecture 6: Benchmarking/Profiling + Writing Compute Routines*, Percy Liang / Tatsu Hashimoto; 31,366 bytes; SHA-256 `4be1200d93d1...`; hardware table A100/H100/B200, warps, bank conflicts, memory coalescing)
- **Dominant Fundamental Limit:** `waiting_or_movement` (GPU matrix math units scale far faster than off-chip memory bandwidth, so compute routines stall waiting on data movement unless tiled and fused inside fast on-chip memory)

**Why can doing extra math on a GPU actually make a language model run faster?**

Because on modern GPUs, reading and writing large off-chip memory takes far longer than multiplying numbers. Recomputing a small intermediate value inside fast on-chip memory avoids a slow round-trip to main chip memory.

---

## 1. First-Principles Mechanism (CS336 Lectures 5 & 6 Synthesis)

Modern GPUs pair enormous parallel math throughput with much narrower off-chip memory channels:

1. **The Compute-to-Memory Ratio (Roofline Limit):**
   On an NVIDIA H100, peak matrix math speed reaches roughly 989 trillion operations per second while off-chip memory bandwidth is 3.35 trillion bytes per second, giving a balance point of $989 / 3.35 \approx 295$ math operations per byte moved (`lecture_06.py`, `lecture_10.py`). Any compute routine performing fewer than ~295 operations per byte fetched from off-chip memory spends most of its time waiting on memory. On-chip shared memory runs roughly 10x faster (~33 TB/s on H100) and registers run at ~401 TB/s, though shared memory holds only 256 KB per streaming multiprocessor on H100 and B200.
2. **Lower Precision, Fusion, Aligned Reads, and Recomputation:**
   Lecture 5 lists four practical ways to raise operations per byte moved: (a) **lower number precision** (FP16, BF16, FP8, MXFP8) halves or quarters the bytes transferred per value; (b) **operation fusion** (`torch.compile` or Triton) merges chains such as $\sin^2 x + \cos^2 x$ from 5 separate memory round-trips into 1 pass; (c) **aligned memory reads** pack 32-thread group requests into single 128-byte cache-line transfers; and (d) **activation recomputation** discards intermediate tables during the forward pass and recomputes them in fast on-chip memory instead of paying off-chip write and read traffic.
3. **Tiled Online Softmax (Tiled Fast Attention):**
   Naive attention writes the full $N \times N$ score table $S = QK^\top$ and probability table $P = \text{softmax}(S)$ to off-chip memory, creating $O(N^2)$ memory traffic even when head width $d$ is small. Tiled fast attention splits $Q, K, V$ into small blocks that fit inside on-chip shared memory, tracks a running row maximum $m$ and running normalizer $\ell$ (online softmax), and builds the output $O$ on-chip without ever writing the $N \times N$ table to off-chip memory.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Roofline accounting and memory-movement analysis prove that wall-clock runtime for attention and elementwise layers is governed by off-chip bytes moved rather than raw math count—so extra recomputation can speed up execution when it removes off-chip round-trips.
- **Industrial Lab Signal:** Training stacks pair Triton or CUDA fused compute routines, `torch.compile`, and tiled fast attention with FP8 or MXFP8 lower-precision math units (`lecture_05.txt`) to keep H100 and B200 math units busy above the 295 operations-per-byte threshold.
- **Industry Production Reality:** Unfused custom PyTorch layers trigger heavy launch and memory-traffic overhead; even hand-written Triton routines can lose 20–50% of throughput from shared-memory bank collisions (32 banks by 4 bytes) or uneven block counts that leave streaming multiprocessors idle.
- **Gap Diagnosis:** Teams often count math operations while ignoring the GPU memory hierarchy; without on-chip tiling and operation fusion, newer GPUs deliver little speedup because off-chip memory bandwidth—not arithmetic speed—sets the pace.

---

## 3. Observable Disproof Test

Benchmark naive PyTorch attention (writing the $N \times N$ score table to off-chip memory) against tiled online attention at sequence length $N=8192$ on an H100 while measuring off-chip bytes transferred and wall-clock time. If naive attention matched or beat tiled attention in wall-clock speed despite $O(N^2)$ off-chip reads and writes, the memory-movement bottleneck explanation would be falsified.
