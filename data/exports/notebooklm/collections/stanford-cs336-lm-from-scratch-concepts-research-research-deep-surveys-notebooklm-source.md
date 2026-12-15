# stanford-cs336-lm-from-scratch-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-15`) | Files: 8

## Source: `research/deep-surveys/attention-alternatives-and-moe-routing.md`

# Attention Alternatives & Mixture-of-Experts Routing: Decoupling Capacity from Per-Token Compute

- **Pinned Primary Source:**
  - `raw-material/sources/lecture_04.txt` (*CS336 Lecture 4: Attention Alternatives and Mixtures of Experts*, Tatsu Hashimoto; 8,683 bytes; SHA-256 `fedb50eac16e...`; sections: *Linear attention*, *Recurrent form / Mamba-2 / Gated Delta Net*, *Sparse adaptation (DSA)*, *Mixture of experts & Top-k routing*).
- **Dominant Fundamental Limit:** `waiting_or_movement` (quadratic $O(n^2)$ attention score/KV movement across long contexts and dense MLP weight traffic per token force architectural sparsity and state-compressed recurrences).

---

## 1. First-Principles Mechanism (CS336 Lecture 4 Synthesis)

Standard dense Transformers couple every token to every previous token in attention ($O(n^2 d_k + n^2 d_v)$) and route every token through the entire feed-forward MLP. Lecture 4 (`lecture_04.txt`) breaks this coupling along two orthogonal axes:

1. **Sequence-Length Scaling via Linear/Gated Recurrences & Hybrids:**
   Removing the softmax $\rho$ in $\text{Attn}(Q, K, V) = Q(K^\top V)$ reorders matrix multiplication from $(n \times n) \cdot (n \times d_v)$ down to $(n \times d_k) \cdot (d_k \times d_v)$, cutting sequence complexity from $O(n^2)$ to $O(n d_k d_v)$. In recurrent form, $S_t = S_{t-1} + k_t v_t^\top$ and $y_t = q_t^\top S_t$, yielding a fixed-size state $S_t$ during decoding. Adding per-step decay $\gamma_t$ (RetNet / Mamba-2) and selective key-direction erasure $(I - \beta_t k_t k_t^\top)$ (Gated Delta Net) preserves parallel training while keeping inference constant-memory per step. In practice, models like MiniMax M1 (7:1 linear-to-full) and Qwen 3.5 / Nemotron 3 (3:1 hybrid) interleave periodic full-attention layers to retain exact long-range recall, while DeepSeek Sparse Attention (DSA) uses a lightweight indexer to select top-$k$ key blocks.
2. **Capacity-Compute Decoupling via Mixture-of-Experts (MoE):**
   Replacing a single dense MLP with $E$ smaller expert MLPs and a lightweight router activates only top-$k$ experts per token (e.g., Switch $k=1$, Mixtral $8$ choose $2$, DeepSeek-V3 $256$ choose $8$ routed + $1$ shared fine-grained expert). Total parameter capacity grows without increasing per-token FLOPs.
3. **Training Non-Differentiable Sparse Routes:**
   Hard top-$k$ routing is non-differentiable and risks router collapse (all tokens piling onto a few experts). Rather than high-variance REINFORCE, production MoEs use auxiliary load-balancing losses (or auxiliary-loss-free bias updates) and stochastic jitter to keep experts evenly utilized across devices.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Associative reordering $Q(K^\top V)$ and fast-weight / delta-rule state updates establish an exact duality between parallel chunked training and $O(1)$-state recurrent inference, while sparse top-$k$ routing separates parameter count from active FLOPs.
- **Industrial Lab Signal:** Frontier open models (DeepSeek-V3 with 256 routed / 8 active + 1 shared expert; Qwen 3.5 3:1 GDN-attention hybrids; MiniMax M1 7:1 linear hybrids) combine fine-grained MoE experts with hybrid or sparse attention to train faster and serve long contexts cheaply.
- **Industry Production Reality:** MoEs require complex all-to-all dispatch across multi-node clusters and suffer memory-capacity bottlenecks if total weights exceed single-node HBM; pure linear attention without periodic full-attention layers or gating degrades on exact needle-in-a-haystack retrieval.
- **Gap Diagnosis:** Dense attention and dense MLPs waste memory bandwidth moving $O(n)$ KV history and all model weights for every token; selective routing (across tokens in attention, across experts in MLPs) trades small routing overhead for order-of-magnitude reductions in data movement.

---

## 3. Observable Disproof Test

Compare a 100%-linear-attention model (no full-attention layers, no gating/erasure) against a 3:1 gated-hybrid or sparse-attention model on an exact multi-key associative recall task at context length 64K, matched for active FLOPs. If the un-gated fixed-state linear model matches exact key-value retrieval accuracy as context length scales past state capacity $d_k \times d_v$, the fixed-state information-bottleneck explanation would be falsified.

## Source: `research/deep-surveys/gpu-arithmetic-intensity-and-flash-attention.md`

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

## Source: `research/deep-surveys/inference-kv-cache-and-speculative-decoding.md`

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

## Source: `research/deep-surveys/sharded-parallelism-and-distributed-scaling.md`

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

## Source: `research/deep-surveys/smol-ablation-first-design-and-eval-signal.md`

# Every Big Model Starts with a Small Ablation: Signal-to-Noise & Training Compass

- **Pinned Primary Source:**
  - `raw-material/extracted/hf-smol-training-playbook.mdx` (*The Smol Training Playbook: The Secrets to Building World-Class LLMs*, Hugging FaceTB; 485,045 bytes; SHA-256 `d07650af9aac...`; sections: *Training Compass: Why → What → How*, *Every Big Model Starts with a Small Ablation*).
- **Dominant Fundamental Limit:** `sample_support` (noisy early-stage benchmarks hide real architectural or data gains unless small proxy ablations use monotonic, low-variance signals).

---

## 1. First-Principles Mechanism (Smol Training Playbook Synthesis)

Training a multi-trillion-token LLM costs millions of GPU-hours; you cannot afford to discover a broken data mixture or unstable architecture at step 200,000. *The Smol Training Playbook* (`hf-smol-training-playbook.mdx`) formalizes an **ablation-first engineering discipline**:

1. **The Small-Proxy Trap (Random-Chance Benchmarks):**
   At small proxy scale (e.g., 1B parameters trained on 30B–100B tokens), hard reasoning benchmarks sit near random guessing—so noisy 1–2% swings look indistinguishable from luck.
2. **Selecting Monotonic, Low-Variance Early Signals:**
   Reliable ablations rely on **continuous negative log-likelihood / bits-per-byte** on clean held-out domain slices (code, math, web, multilingual) plus early-emerging benchmarks that climb smoothly above random chance well before full scale.
3. **One-Variable-at-a-Time Control Against a Frozen Baseline:**
   Every architectural tweak (GQA ratio, RoPE base, tied embeddings) or data-mixture candidate is tested against a frozen baseline run (same tokenizer, seed, batch size, and step budget), and promoted to the flagship marathon only when the signal clears the noise floor across multiple seeds or domains.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Scaling-law extrapolation and hyperparameter transfer ($\mu$P) depend on measuring smooth loss curves rather than discontinuous accuracy cliffs near random chance.
- **Industrial Lab Signal:** Hugging FaceTB's SmolLM3 playbook demonstrates that a 1B/30B–100B ablation harness catches 90% of architecture, tokenizer, and data-filtering regressions at <1% of flagship compute cost.
- **Industry Production Reality:** Teams that skip small controlled ablations or change five variables simultaneously burn whole cluster reservations debugging mysterious regressions with no clean attribution.
- **Gap Diagnosis:** Hard multiple-choice benchmarks are poor early-stage sensors due to high sampling variance near chance; continuous held-out log-loss on stratified domains provides clean sample support for ablation decisions.

---

## 3. Observable Disproof Test

Compare detecting a genuine 2% data-quality improvement on a 500-question multiple-choice eval sitting near 25% chance (binomial noise) versus a continuous cross-entropy loss sensor across 500 held-out passages. If the discrete chance-level benchmark achieved higher statistical power (t-statistic) than continuous log-loss at the same sample budget, the early-signal explanation would be falsified.

## Source: `research/deep-surveys/smol-architecture-rope-nope-and-stability.md`

# Designing the Model Architecture & The Training Marathon: WSD Schedules, GQA, NoPE & Loss Spikes

- **Pinned Primary Source:**
  - `raw-material/extracted/hf-smol-training-playbook.mdx` (*The Smol Training Playbook*, sections: *Designing the Model Architecture*, *The Training Marathon*, *Short run (32k steps)*, *Long run (3.2M steps)*; SHA-256 `d07650af9aac...`).
- **Dominant Fundamental Limit:** `feedback_or_delay` (rigid cosine schedules lock in total step budgets upfront, while long-run gradient/attention-logit instability causes delayed loss spikes across millions of steps).

---

## 1. First-Principles Mechanism (Smol Training Playbook Synthesis)

Running a multi-million-step training marathon (`hf-smol-training-playbook.mdx`, *Designing the Model Architecture* & *The Training Marathon*) requires architectural and scheduling choices built for long-horizon stability and flexibility:

1. **Warmup-Stable-Decay (WSD) vs. Rigid Cosine Schedules:**
   A classic cosine learning-rate schedule requires committing to the exact total token horizon $T$ before step 1; stopping early leaves the model under-decayed, and extending past $T$ forces awkward restarts. **WSD (Warmup → Stable plateau → Decay)** holds a constant high learning rate through the marathon so you can branch off a decay/annealing phase at *any* checkpoint without retraining from scratch!
2. **Inference-Friendly Architecture Choices (GQA, RoPE/NoPE, SwiGLU):**
   Grouped-Query Attention (GQA) shrinks serving KV caches, while interleaving **NoPE** (layers without positional embeddings) alongside RoPE layers improves length generalization during long-context extension.
3. **Surviving the Marathon (Loss Spikes, Grad Norms & Silent Hardware Faults):**
   Over millions of steps, sudden gradient-norm spikes, attention-logit growth (z-loss / QK-Norm), and silent GPU/network faults routinely threaten divergence. Continuous telemetry of per-layer grad norms, parameter update ratios, and deterministic checkpoint-resume pipelines let teams isolate bad data batches or sick nodes without losing weeks of compute.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Learning-rate decay is what converts broad exploratory high-LR motion into low-loss basin settling; WSD decouples exploration length from final basin convergence.
- **Industrial Lab Signal:** Frontier open-weight runs (including SmolLM3's multi-stage marathon) adopt WSD schedules + GQA + RoPE/NoPE hybrids + QK-Norm/z-loss specifically so training can scale flexibly across multi-trillion-token curricula without catastrophic spikes.
- **Industry Production Reality:** Hardware failures and loss spikes are guaranteed over 30-to-90-day runs; automated health checks, deterministic dataloader resumption, and WSD checkpoint branching save millions in wasted cluster time.
- **Gap Diagnosis:** Textbook cosine schedules assume fixed token budgets and failure-free clusters; real marathons need WSD flexibility and proactive gradient-norm / logit-growth guards.

---

## 3. Observable Disproof Test

Optimize a noisy quadratic objective with an unknown stopping horizon comparing (a) a cosine schedule tuned for 100 steps but forced to stop early at step 50 or extend to step 150 versus (b) a WSD schedule that stays on a stable plateau and branches into a 15-step decay at either step 50 or step 150. If WSD did *not* outperform misaligned cosine at both unexpected horizons, the schedule-flexibility explanation would be falsified.

## Source: `research/deep-surveys/smol-data-curation-mixtures-and-annealing.md`

# The Art of Data Curation: Multi-Stage Mixtures, Deduplication & Mid-Training Annealing

- **Pinned Primary Source:**
  - `raw-material/extracted/hf-smol-training-playbook.mdx` (*The Smol Training Playbook*, sections: *Datasets and mixing weights*, *The Art of Data Curation*; SHA-256 `d07650af9aac...`).
- **Dominant Fundamental Limit:** `sample_support` (raw web crawls are dominated by duplicates and low-signal text; high-signal reasoning/code/math data is scarce and must be upsampled strategically during late annealing).

---

## 1. First-Principles Mechanism (Smol Training Playbook Synthesis)

Model intelligence is bounded first by what information exists in the training tokens (`hf-smol-training-playbook.mdx`, *The Art of Data Curation*):

1. **Filtering & Deduplication Over Raw Token Volume:**
   Raw Common Crawl dumps contain massive boilerplate, SEO spam, and exact/near-duplicate pages. Running heuristic + classifier-based quality filtering (e.g., educational-value classifiers) and MinHash/fuzzy deduplication raises information density per token so every gradient step learns generalizable patterns instead of memorizing repeats.
2. **Domain-Balanced Multi-Stage Mixtures (Web · Code · Math · Multilingual):**
   A single static mixture across 10T+ tokens wastes precious high-quality math/code/textbook data early when the learning rate is huge, or under-represents it at the end when weights settle.
3. **Late-Stage Annealing (Mid-Training):**
   During the final 5–15% of training (as the learning rate decays), shifting the data mixture sharply toward the highest-quality curated, synthetic, and long-context reasoning/code/math corpora produces disproportionate downstream benchmark gains without overfitting the entire run on small clean datasets.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Data repetition follows diminishing returns (Muennighoff et al.); repeating scarce high-quality tokens 100x early causes memorization, whereas concentrating them during the final low-LR decay phase maximizes retention.
- **Industrial Lab Signal:** *The Smol Training Playbook* (SmolLM2/SmolLM3) documents multi-stage curriculum mixing—broad deduplicated web early, progressive upsampling of math/code/reasoning mid-run, and targeted high-quality annealing + long-context extension at the end.
- **Industry Production Reality:** Data-engineering bugs (broken HTML extraction, silent tokenizer corruption, leaked eval sets, or accidental English-only over-filtering) cause far larger quality drops than minor Transformer architecture tweaks.
- **Gap Diagnosis:** Treating all pretraining tokens as interchangeable ignores extreme variance in token signal density and the interaction between learning-rate decay and final-stage data quality.

---

## 3. Observable Disproof Test

Simulate a 2-domain training run (90% noisy web, 10% scarce high-signal math/code) under a decaying learning-rate schedule comparing (a) static uniform mixing throughout versus (b) late-stage annealing (upsampling high-signal tokens during the final 15% LR-decay phase) at identical total unique high-signal tokens. If late-stage annealing did *not* yield lower final high-signal error than static mixing, the annealing-curriculum explanation would be falsified.

## Source: `research/deep-surveys/smol-post-training-hybrid-thinking-and-chat-templates.md`

# Beyond Base Models: Dual-Mode Reasoning (`/think` vs. `/no_think`), SFT-to-RL Pipelines & Template Hygiene

- **Pinned Primary Source:**
  - `raw-material/extracted/hf-smol-training-playbook.mdx` (*The Smol Training Playbook*, section: *Beyond Base Models—Post-Training in 2025*; SHA-256 `d07650af9aac...`).
- **Dominant Fundamental Limit:** `incentive_or_proxy_gap` (always-on chain-of-thought wastes test-time tokens on trivial queries, while mismatched chat templates silently break benchmark and production behavior).

---

## 1. First-Principles Mechanism (Smol Training Playbook Synthesis)

Turning a strong base checkpoint into a usable assistant (`hf-smol-training-playbook.mdx`, *Beyond Base Models—Post-Training in 2025*) hinges on three practical realities:

1. **Dual-Mode Reasoning (`/think` vs. `/no_think`):**
   Pure reasoning models spend hundreds of `<think>...</think>` tokens even on "What is 2+2?", inflating latency and API cost. Training a single model with explicit chat-template mode switches (`/think` for multi-step math/code/logic, `/no_think` for fast direct replies) lets users and routers allocate test-time compute only when task difficulty justifies it.
2. **Staged Post-Training Pipeline (Mid-Training → SFT → Preference / RLVR):**
   Each stage has a distinct job: mid-training/annealing injects long-context and reasoning priors; Supervised Fine-Tuning (SFT) teaches clean instruction following, tool-call syntax, and `<think>` structure; offline DPO/APO and online RLVR sharpen reasoning accuracy and human preference alignment without destroying base breadth.
3. **Chat-Template & Special-Token Hygiene:**
   A single stray newline, mismatched `<|im_start|>`/`<|im_end|>` delimiter, or unmasked assistant-loss token between training and inference silently collapses eval scores by 5–15 points—proving that post-training engineering is as sensitive to formatting contracts as to loss formulas.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Adaptive test-time compute allocation shows that matching reasoning token budget to query difficulty dominates fixed-length chains on the accuracy-vs-latency Pareto frontier.
- **Industrial Lab Signal:** Modern open models (SmolLM3, Qwen3) standardize on unified dual-mode `/think` & `/no_think` chat templates trained through staged SFT + preference/verifiable RL.
- **Industry Production Reality:** Always-on verbose reasoning breaks interactive latency budgets on simple customer queries, while template drift between training pipelines and serving engines (vLLM/SGLang) is a top source of silent production regressions.
- **Gap Diagnosis:** Optimizing peak reasoning accuracy alone ignores per-query latency economics and exact chat-template parity; real assistant quality depends on adaptive compute routing and strict train-serve formatting contracts.

---

## 3. Observable Disproof Test

Simulate a mixed production workload (70% simple factual queries solvable in 30 direct tokens, 30% hard reasoning queries needing 400 thinking tokens) comparing (a) always-`/no_think`, (b) always-`/think`, and (c) routed dual-mode `/think` + `/no_think`. If routed dual-mode did *not* match always-`/think` accuracy while cutting total generated tokens by >50%, the adaptive-budget explanation would be falsified.
