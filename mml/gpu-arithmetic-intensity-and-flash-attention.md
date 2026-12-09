# Why can doing extra math on a GPU actually make your program finish faster?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** factory, warehouse, trip, desk, recompute

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does throwing away intermediate numbers and recomputing them inside fast on-chip memory beat saving them to the main memory bank?

A GPU is a blazing-fast factory fed by a slow main warehouse. Every trip back and forth to the warehouse stalls the workers, even for simple math. Keeping small batches on the local desk and choosing to recompute numbers instead of taking extra warehouse trips lets the factory finish sooner.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** I/O-aware kernels (operator fusion, activation recomputation, and FlashAttention tiling) keep intermediate tensors inside fast SM shared memory (SRAM) and recompute softmax/activations on the fly rather than writing $O(N^2)$ score matrices to HBM.
2. **Why it helps:** H100 Tensor Cores execute 989 TFLOP/s while HBM moves 3.35 TB/s (295 FLOPs/byte ridge point), so eliminating slow HBM round-trips removes the memory-bandwidth stall even at the cost of extra local arithmetic.
3. **Why that matters:** It turns memory-bound attention and pointwise chains into compute-bound tiled kernels that saturate Tensor Cores and cut peak activation memory.
4. **Simple picture:** A chef chopping vegetables on a tiny prep board (SRAM) instead of walking back to a walk-in freezer (HBM) after every single carrot slice.
5. **What would disprove it:** Profile naive PyTorch attention (writing the $N \times N$ score matrix to HBM) against tiled online FlashAttention at $N=8192$ on an H100; if naive attention matches or beats FlashAttention in wall-clock latency despite $O(N^2)$ HBM traffic, the movement-bottleneck explanation is falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Re-deriving a quick multiplication in your head at your desk instead of walking down the hall to look it up in a filing cabinet.
- **Where the analogy breaks:** Human mental math has no strict 32-bank conflict or warp lockstep rule, whereas GPU SRAM must avoid 32-way bank conflicts and align 128-byte coalesced HBM bursts.
- **Boundary / counterexample:** When a kernel is already compute-bound above the roofline ridge point, adding extra recomputation FLOPs slows execution instead of helping.
- **Transfer puzzle:** A logistics app queries a remote SQL database five times per user click to compute five small tax adjustments, spending 95% of its time waiting on network round-trips. *Why does fetching the base price once and recomputing intermediate subtotals locally speed up the app?*
  - *Strong answer:* Identifies network I/O latency as the bottleneck (analogous to HBM bandwidth), and recommends fusing the five queries into one fetch plus local recomputation.
  - *Common misconception:* Claims recomputing subtotals locally always adds net latency.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Arithmetic Intensity & Roofline Ridge Point** (how much factory math happens per warehouse byte moved (~295 FLOP/byte on H100)), **Operator Fusion** (combining multiple steps on the local desk into a single trip), **FlashAttention Online Tiling** (computing exact attention in small desk-sized blocks without storing the huge score table in the warehouse), **Memory Coalescing & Bank Conflicts** (packing thread reads into clean 128-byte warehouse bursts and avoiding traffic jams on the 32 local desk lanes)
- **Source:** `research/deep-surveys/gpu-arithmetic-intensity-and-flash-attention.md` (SHA-256: `658e9d2f020a042e…`)
- **What proof does not establish:** H100/B200 bandwidth numbers (3.35 TB/s, 8 TB/s) reflect peak hardware specs; real achieved speedups depend on sequence length, head dim, and avoiding bank conflicts.
