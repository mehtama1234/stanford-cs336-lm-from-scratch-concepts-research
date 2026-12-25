# Batching, Saved Key-Value Compression, and Draft-and-Verify Decoding Lift Memory-Starved Inference

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Pinned Primary Source:** `raw-material/sources/lecture_10.py` (*CS336 Lecture 10: Inference*, Percy Liang / Tatsu Hashimoto; 31,289 bytes; SHA-256 `e79acd9115d7...`; sections: *Arithmetic intensity of inference*, *Reduce saved key-value cache size*, *Draft-and-verify sampling*, *Continuous batching & PagedAttention*)
- **Dominant Fundamental Limit:** `waiting_or_movement` (one-piece-at-a-time generation streams all model weights and the entire key-value cache from off-chip memory at roughly 1 math operation per byte, far below the H100's 295 operations-per-byte balance point)

**Why does generating a single reply text piece by text piece leave 99% of a GPU's math units sitting idle?**

Because during one-piece-at-a-time generation, the GPU must read every weight in the model and every saved past key-value vector from off-chip memory just to produce one new text piece—turning parallel matrix math into slow memory streaming.

---

## 1. First-Principles Mechanism (CS336 Lecture 10 Synthesis)

Training processes all $T$ text pieces in parallel, keeping linear layers compute-bound. One-piece-at-a-time **serving** splits into two opposite regimes (`lecture_10.py`):

1. **Prompt Reading (Compute-Bound) vs. Step-by-Step Generation (Memory-Bandwidth-Bound):**
   While reading the prompt's $S$ text pieces in parallel ($B \times S \times D$), whenever $B \cdot S > 295$ on an H100, math density exceeds the hardware balance point (989 trillion ops/s divided by 3.35 TB/s $\approx 295$) and matrix math units run near peak. During generation ($T = 1$ text piece per step), a single-request ($B=1$) layer becomes a matrix-vector multiply at roughly 1 operation per byte. Every generated text piece must stream all model weights *and* the entire **saved key-value cache** ($2 \cdot B \cdot S \cdot L \cdot K \cdot H \cdot \text{bytes}$) from off-chip memory, making latency strictly limited by memory bandwidth.
2. **Shrinking the Saved Key-Value Cache (Grouped-Query, Multi-Query, Latent) and Paged Memory:**
   Because the saved key-value cache grows linearly with batch size $B$ and context length $S$, it fills chip memory and caps batch size—blocking generation from reaching high math density. Grouped-Query Attention (GQA, $K < N$ key-value heads), Multi-Query Attention ($K=1$), and Multi-head Latent Attention (MLA, low-rank key-value compression) shrink saved state bytes per text piece. Meanwhile, **continuous batching** and **PagedAttention** (vLLM) remove padding waste and fragmentation by storing saved key-value blocks in non-contiguous pages.
3. **Lossless Speedup via Draft-and-Verify Decoding:**
   Because small-batch generation is memory-bound, checking $k$ candidate text pieces in parallel takes nearly the same wall-clock time as generating 1 text piece. Draft-and-verify decoding uses a tiny fast draft model to propose $k$ text pieces and checks all $k$ in one parallel forward pass of the target model using modified rejection sampling—preserving the **exact** target output distribution while multiplying accepted text pieces per target weight read.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Roofline accounting proves single-step generation sits near ~1 operation per byte for both linear layers and attention cache reads, so latency equals $(\text{weight bytes} + \text{cache bytes}) / \text{memory bandwidth}$, while draft-and-verify rejection sampling preserves exact target probabilities.
- **Industrial Lab Signal:** Production serving stacks combine GQA or MLA (to fit larger batches in chip memory), FP8 or INT4 weight rounding (halving or quartering weight bytes moved), continuous batching, PagedAttention or RadixAttention, and draft-and-verify decoding.
- **Industry Production Reality:** Reasoning workloads generate long chains of text pieces, shifting total serving cost from prompt reading to step-by-step generation; without saved key-value compression and paged memory, chip memory fills at tiny batch sizes and GPU math utilization drops below 5%.
- **Gap Diagnosis:** Teams often size serving clusters by peak math speed when generation is actually limited by off-chip memory bandwidth and saved key-value cache capacity; raising math density through batching, cache compression, and parallel verification is what drives serving throughput.

---

## 3. Observable Disproof Test

Measure H100 text pieces per second during one-piece-at-a-time generation at batch size $B=1$ versus $B=256$ (matched sequence length) and compare against $B=1$ with 4-step draft-and-verify decoding (acceptance rate $\alpha \ge 0.7$). If $B=1$ generation achieved near-peak H100 math utilization or if 4-step parallel verification took $4\times$ longer than 1-step generation, the memory-bandwidth-bound generation explanation would be falsified.
