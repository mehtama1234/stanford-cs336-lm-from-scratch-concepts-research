# GPU Memory Hierarchy, Arithmetic Intensity & FlashAttention Tiling

- **Pinned Primary Sources:**
  - `raw-material/sources/lecture_05.txt` (*CS336 Lecture 5: GPUs*, Tatsu Hashimoto; 9,365 bytes; SHA-256 `eebc8f9b2626...`; sections: *Anatomy of a GPU*, *The roofline model*, *Operator fusion, recomputation, coalescing, tiling*).
  - `raw-material/sources/lecture_06.py` (*CS336 Lecture 6: Benchmarking/Profiling + Writing Kernels*, Percy Liang / Tatsu Hashimoto; 31,366 bytes; SHA-256 `4be1200d93d1...`; hardware table A100/H100/B200, warps, bank conflicts, memory coalescing).
- **Dominant Fundamental Limit:** `waiting_or_movement` (GPU Tensor Cores scale far faster than HBM memory bandwidth, so kernels stall waiting for data movement unless tiled and fused inside fast on-chip SRAM).

---

## 1. First-Principles Mechanism (CS336 Lectures 5 & 6 Synthesis)

Modern GPUs are massively parallel matrix-multiplication factories whose arithmetic units vastly outpace their off-chip memory pipes:

1. **The Compute-vs-Memory Wall (Roofline Model):**
   On an NVIDIA H100, peak Tensor Core compute is ~989 TFLOP/s while HBM bandwidth is 3.35 TB/s, giving an **accelerator arithmetic intensity** of $989 / 3.35 \approx 295\text{ FLOP/byte}$ (`lecture_06.py`, `lecture_10.py`). Any kernel doing fewer than ~295 FLOPs per byte moved from HBM is **memory-bound**: the arithmetic units sit idle waiting on global memory. On-chip SRAM (L1/shared memory) is ~10x faster (~33 TB/s on H100) and registers are ~401 TB/s, but SRAM capacity is tiny (256 KB per SM on H100/B200).
2. **Low-Precision, Fusion, Coalescing & Recomputation:**
   Lecture 5 enumerates the core tactics to raise effective arithmetic intensity: (a) **low precision** (FP16/BF16/FP8/MXFP8) halves or quarters bytes moved per value; (b) **operator fusion** (`torch.compile` / Triton) combines elementwise chains like $\sin^2 x + \cos^2 x$ from 5 separate HBM round-trips into 1 kernel; (c) **memory coalescing** aligns 32-thread warp reads into single 128-byte cache-line bursts; and (d) **activation recomputation** discards intermediate activations and recomputes them in fast SRAM rather than paying HBM write/read traffic.
3. **Tiled Online Softmax (FlashAttention):**
   Standard attention writes the $N \times N$ score matrix $S = QK^\top$ and probability matrix $P = \text{softmax}(S)$ to HBM—creating $O(N^2)$ HBM traffic even when $d$ is small. FlashAttention tiles $Q, K, V$ into blocks that fit inside SM shared memory (SRAM), maintains running row-wise max $m$ and normalizer $\ell$ (online softmax), and accumulates the output $O$ in SRAM without ever materializing the $N \times N$ matrix in HBM.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** The roofline model and I/O-aware complexity analysis (Dao et al.) prove that wall-clock runtime of attention and elementwise layers is governed by HBM bytes transferred, not FLOP count—meaning extra FLOPs (recomputation) can actually make a kernel faster if they eliminate HBM round-trips.
- **Industrial Lab Signal:** Frontier training stacks pair Triton/CUDA fused kernels, `torch.compile`, and FlashAttention-2/3 with FP8/MXFP8 block-scaled tensor cores (`lecture_05.txt`) to keep H100/B200 Tensor Cores saturated above the 295 FLOP/byte ridge point.
- **Industry Production Reality:** Naively adding layers or custom PyTorch ops without fusion causes severe kernel-launch and HBM-traffic overhead; even inside Triton kernels, shared-memory bank conflicts (32 banks x 4 bytes) or wave quantization (thread blocks not dividing 132/148 SMs) silently waste 20–50% of hardware throughput.
- **Gap Diagnosis:** Developers often optimize FLOPs while ignoring memory hierarchy; without tiling into SRAM and fusing memory-bound ops, faster GPUs yield minimal speedup because HBM bandwidth—not ALU speed—is the bottleneck.

---

## 3. Observable Disproof Test

Benchmark a naive PyTorch attention implementation (materializing the $N \times N$ matrix in HBM) against tiled online FlashAttention at sequence length $N=8192$ on an H100 while profiling HBM bytes transferred and wall-clock latency. If naive attention achieved equal or lower wall-clock time despite $O(N^2)$ HBM reads/writes, the HBM-movement bottleneck explanation would be falsified.
