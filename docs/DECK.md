# Hardware Limits and Signal Discipline Govern Every Stage of Language Model Engineering

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Grounded Sources:** `research/deep-surveys/*.md` (deep-survey notes) and `data/exports/lab-verification-results.json` (deterministic verification experiments)

**Why do teams waste millions in GPU-hours optimizing raw math counts and noisy benchmarks instead of the actual bottlenecks?**

Because real-world language model speed and quality are governed by memory movement, chip capacity boundaries, learning-rate schedule flexibility, and low-variance evaluation signals—not raw peak operations alone.

---

## Small Proxy Tests Need Smooth Loss Sensors (`lab01`)
- **Problem:** At small scale, hard multiple-choice quizzes sit near random guessing, hiding real 1–2% gains behind binomial noise.
- **Verified Finding:** At $N=500$ items, a real 2% gain yields $z=0.721$ on a chance quiz (invisible) vs. $z=7.45$ on continuous paired held-out log-loss—a **10.34x** signal-to-noise gain (`sample_support`).
- **Rule:** Test one change at a time against a frozen baseline using continuous held-out log-loss before scaling up.

## Deduplication and Late-Stage Annealing (`lab02`)
- **Problem:** Raw web crawls are full of duplicates, while high-signal math and code text pieces are scarce.
- **Verified Finding:** At an identical 15.0% total clean-data budget, saving scarce clean text pieces for the final 15% learning-rate decay phase cuts final clean-domain error by **37.5%** ($0.8500 \to 0.5315$, `sample_support`).
- **Rule:** Deduplicate early web data and concentrate scarce high-signal corpora during late-stage decay.

## Warmup-Stable-Decay Beats Fixed Cosine (`lab03`)
- **Problem:** Classic cosine schedules lock in total step count $T$ before step 1; stopping early leaves weights under-cooled.
- **Verified Finding:** Stopping early at step 50 against a $T=100$ cosine schedule leaves loss at $0.0540$, whereas WSD branches into a 15-step cool-down and cuts loss **1.70x** to $0.0318$ (`feedback_or_delay`).
- **Rule:** Hold a stable plateau with WSD and pair it with score-growth guards (QK-Norm / z-loss) for long runs.

## Dual-Mode `/think` + `/no_think` Routing (`lab04`)
- **Problem:** Always-on chain-of-thought wastes hundreds of text pieces on simple questions; template drift silently breaks serving.
- **Verified Finding:** On a 70/30 simple-to-hard workload, routed dual-mode matches always-`/think` accuracy (**93.6%** vs. 80.7% direct-only) while cutting generated text pieces by **64.8%** ($400,000 \to 141,000$, `incentive_or_proxy_gap`).
- **Rule:** Route test-time compute by difficulty and enforce exact train-serve chat-template parity.

## Selective Routing in Attention and Expert Blocks (`lab05`)
- **Problem:** Dense attention moves $O(n)$ history and dense feed-forward blocks read every weight for every text piece.
- **Verified Finding:** At $N=65536$, a 3:1 gated-hybrid cuts per-step state traffic **3.99x** ($1024.0 \to 256.8$ MB), and 256-routed / 8-active + 1-shared expert routing delivers **28.56x** parameter capacity per active math operation (`waiting_or_movement`).
- **Rule:** Pair periodic full-attention layers with gated linear layers and fine-grained expert routing.

## GPU Roofline and Fast On-Chip Memory Tiling (`lab06`)
- **Problem:** H100 math speed (989 trillion ops/s) outpaces off-chip memory bandwidth (3.35 TB/s), setting a **295.2** operations-per-byte ridge point.
- **Verified Finding:** At $N=8192$, naive attention stalls at 63.0 operations per byte (520.0 MB traffic), while fast on-chip memory tiling cuts off-chip traffic **64.7x** (to 8.0 MB) and lifts density to **4080.1** operations per byte (`waiting_or_movement`).
- **Rule:** Fuse operations and tile intermediate tables inside fast on-chip memory even if it adds recomputation.

## Sharded State Breaks Single-GPU Memory Limits (`lab07`)
- **Problem:** Mixed-precision AdamW needs ~16 bytes per parameter; a 14B model requires **224.0 GB/GPU** under replicated DDP (OOM on 80 GB H100).
- **Verified Finding:** 8-way FSDP shards weights, gradients, and optimizer states to **28.0 GB/GPU** (**8x** reduction) with **1.0x** total collective traffic (`boundary_constraint`).
- **Rule:** Keep width splitting inside fast NVLink nodes and use FSDP plus depth splitting across slower inter-node links.

## Lifting Memory-Starved Serving (`lab08`)
- **Problem:** Single-request step-by-step generation sits at **~1** operation per byte (vs. 295.2 H100 ridge), leaving math units idle.
- **Verified Finding:** Grouped-Query Attention shrinks saved key-value caches **8.0x** so batching ($B=256$) reaches 256 operations per byte, while 4-step draft-and-verify decoding ($\alpha=0.75$) yields **3.05** exact text pieces per target weight read (`waiting_or_movement`).
- **Rule:** Compress saved key-value caches, page memory blocks, batch continuously, and verify draft guesses in parallel.
