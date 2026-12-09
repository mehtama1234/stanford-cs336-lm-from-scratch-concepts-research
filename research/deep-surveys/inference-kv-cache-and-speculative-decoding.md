# Inference Efficiency: KV-Cache Bandwidth, GQA/MLA & Speculative Decoding

- **Pinned Primary Source:**
  - `raw-material/sources/lecture_10.py` (*CS336 Lecture 10: Inference*, Percy Liang / Tatsu Hashimoto; 31,289 bytes; SHA-256 `e79acd9115d7...`; sections: *Arithmetic intensity of inference*, *Reduce KV cache size*, *Speculative sampling*, *Continuous batching & PagedAttention*).
- **Dominant Fundamental Limit:** `waiting_or_movement` (autoregressive decoding generates one token at a time, forcing GPUs to stream the entire weight matrix and KV cache from HBM at arithmetic intensity ~1, far below the H100's 295 FLOP/byte ridge point).

---

## 1. First-Principles Mechanism (CS336 Lecture 10 Synthesis)

Training processes all $T$ tokens in parallel, turning linear layers into large compute-bound matrix-matrix multiplies. Autoregressive **inference** splits into two starkly different regimes (`lecture_10.py`):

1. **Prefill (Compute-Bound) vs. Decode (Memory-Bandwidth-Bound):**
   During **prefill**, the prompt's $S$ tokens are processed in parallel ($B \times S \times D$); when $B \cdot S > 295$ on an H100, arithmetic intensity exceeds the hardware ridge point (989 TFLOP/s / 3.35 TB/s $\approx 295$) and Tensor Cores run near peak. During **decode** ($T = 1$ token per step), a single-request ($B=1$) matmul becomes a matrix-vector product with arithmetic intensity $\approx 1$ FLOP/byte. Every generated token must stream all model weights *and* the entire **KV cache** ($2 \cdot B \cdot S \cdot L \cdot K \cdot H \cdot \text{bytes}$) from HBM, making latency strictly memory-bandwidth-bound.
2. **Shrinking the KV Cache (GQA, MQA, MLA) & Dynamic Memory (PagedAttention):**
   Because KV cache grows linearly with batch size $B$ and context length $S$, it caps maximum batch size—preventing decode from reaching high arithmetic intensity. Grouped-Query Attention (GQA, $K < N$ KV heads), Multi-Query Attention ($K=1$), and Multi-head Latent Attention (MLA, low-rank KV compression) shrink KV bytes per token. Meanwhile, **continuous batching** and **PagedAttention** (vLLM) eliminate padding and fragmentation by storing KV blocks in non-contiguous pages.
3. **Lossless Acceleration via Speculative Sampling:**
   Because decode at small batch size is memory-bound, verifying $k$ candidate tokens in parallel costs nearly the same wall-clock time as generating 1 token. Speculative decoding uses a tiny fast draft model to propose $k$ tokens and verifies all $k$ in one parallel forward pass of the target model using modified rejection sampling—preserving the **exact** target output distribution while multiplying tokens accepted per target HBM read.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Roofline accounting proves single-token decode has arithmetic intensity $\approx 1$ (MLP) and $\approx 1$ (attention KV read), so latency is bounded by $\text{bytes}_{\text{weights + KV}} / \text{HBM\_bandwidth}$, while speculative rejection sampling preserves exact target probabilities.
- **Industrial Lab Signal:** Frontier serving stacks combine GQA/MLA (to fit larger batches in HBM), FP8/INT4 weight quantization (halving/quartering weight bytes moved), continuous batching, PagedAttention/RadixAttention, and speculative decoding.
- **Industry Production Reality:** Reasoning and agentic workloads generate long chains of tokens, shifting total cost from prefill (TTFT) to decode (throughput & inter-token latency); without KV compression and paging, HBM fills up at small batch sizes and GPU FLOP utilization collapses below 5%.
- **Gap Diagnosis:** Teams often size inference clusters by TFLOPs when decode is actually limited by HBM bandwidth and KV-cache capacity; raising arithmetic intensity via batching, KV compression, and parallel verification is what unlocks serving throughput.

---

## 3. Observable Disproof Test

Measure H100 tokens/second during autoregressive decode at batch size $B=1$ vs. $B=256$ (with matched sequence length) and compare against $B=1$ with 4-step speculative decoding (acceptance rate $\alpha \ge 0.7$). If $B=1$ decode achieved near-peak H100 FLOPs utilization or if speculative parallel verification took $4\times$ longer than 1-token decode, the memory-bandwidth-bound decode explanation would be falsified.
