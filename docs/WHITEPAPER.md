# Building and Serving Language Models from First Principles Depends on Data Movement, Signal Quality, and State Sharding

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Grounded Sources:** `research/deep-surveys/*.md` (deep-survey notes pinning `lecture_04.txt`, `lecture_05.txt`, `lecture_06.py`, `lecture_07.py`, `lecture_10.py`, and `hf-smol-training-playbook.mdx`) and `data/exports/lab-verification-results.json` (deterministic Python verification experiments)

**Why do language model training runs and serving clusters stall long before reaching peak chip math speed?**

Because raw arithmetic speed has outgrown memory bandwidth, cluster link speed, and noisy evaluation signals. Across all surveys and verification experiments in this repository, real speed and capability come from matching data movement, schedule flexibility, and signal density to physical hardware and statistical limits.

---

## 1. Executive Synthesis Across Four Fundamental Limits

Every design choice in building a language model from scratch hits one of four fundamental limits:

1. **Waiting on Data Movement (`waiting_or_movement`):**
   - **On-Chip Tiling and Fusion:** An H100 performs ~989 trillion operations per second against 3.35 trillion bytes per second of off-chip memory bandwidth—a balance point of 295.2 operations per byte (`lab06_roofline_and_flash_tiling`). Naive attention stalls at 63.0 operations per byte because it writes 520.0 MB of intermediate score tables to off-chip memory at sequence length $N=8192$. Tiling into fast on-chip shared memory cuts off-chip traffic 64.7x (down to 8.0 MB) and lifts density to 4080.1 operations per byte.
   - **Selective Routing in Attention and Feed-Forward Blocks:** At context length $N=65536$, a 3:1 gated-hybrid attention layout cuts per-step state traffic 3.99x (from 1024.0 MB to 256.8 MB), while 256-routed / 8-active + 1-shared expert routing activates only 3.5% of expert weights per text piece—delivering 28.56x parameter capacity per active math operation (`lab05_attention_and_moe_flops`).
   - **Serving Bandwidth and Draft-and-Verify Decoding:** Prompt reading at $S=2048$ reaches 2048 operations per byte (compute-bound), but single-request step-by-step generation drops to ~1 operation per byte (`lab08_inference_kv_speculative`). Grouped-Query Attention shrinks the key-value cache 8.0x to allow larger batches ($B=256$ reaches 256 operations per byte), and 4-step draft-and-verify decoding (at acceptance rate $\alpha=0.75$) yields 3.05 exact text pieces per target weight read.

2. **Single-Device Memory Capacity (`boundary_constraint`):**
   - Mixed-precision AdamW requires ~16 bytes per parameter for weights, gradients, and optimizer states. A 14B-parameter model needs 224.0 GB per GPU under replicated Data Parallelism (exceeding an 80 GB H100), whereas 8-way Sharded Data Parallelism (FSDP) cuts static memory 8x to 28.0 GB per GPU with a 1.0x ratio of total collective network traffic (`lab07_fsdp_vs_ddp_memory`). Width splitting belongs on fast intra-node NVLink, while FSDP and depth splitting bridge slower inter-node links.

3. **Sample Support in Small Tests and Data Mixtures (`sample_support`):**
   - **Continuous Loss Sensors:** At $N=500$ items, a real 2% gain on a chance-level multiple-choice quiz yields $z=0.721$ (statistically invisible), whereas continuous paired held-out log-loss detects the same gain at $z=7.45$—a 10.34x signal-to-noise advantage (`lab01_ablation_signal_to_noise`).
   - **Late-Stage Annealing:** Using the exact same 15.0% budget of scarce high-signal math and code text pieces, saving them for the final 15% learning-rate decay phase cuts final clean-domain error by 37.5% (from 0.8500 to 0.5315) compared to static uniform mixing (`lab02_data_mixture_annealing`).

4. **Delayed Feedback and Test-Time Proxy Gaps (`feedback_or_delay` & `incentive_or_proxy_gap`):**
   - **Flexible Learning-Rate Plateaus:** When a training run stops early at step 50, a cosine schedule locked to $T=100$ remains under-cooled (loss 0.0540), whereas a Warmup-Stable-Decay (WSD) schedule branches into a 15-step cool-down and cuts loss 1.70x to 0.0318 (`lab03_wsd_vs_cosine_schedule`).
   - **Dual-Mode Reasoning Routing:** On a 70/30 simple-to-hard workload, routing simple queries to `/no_think` and hard queries to `/think` matches always-`/think` accuracy (93.6% vs. 80.7% direct-only) while cutting total generated text pieces by 64.8% (from 400,000 down to 141,000 in `lab04_hybrid_thinking_budget`), provided training and serving share exact chat-template parity.

---

## 2. Quantitative Findings Across Eight Deterministic Python Experiments

| Lab | Core Mechanism | Key Verified Metric | Fundamental Limit |
| :--- | :--- | :--- | :--- |
| `lab01_ablation_signal_to_noise` | Continuous held-out log-loss vs. chance quiz | $z=7.45$ vs. $0.721$ ($10.34\times$ SNR) | `sample_support` |
| `lab02_data_mixture_annealing` | Late-stage clean data annealing vs. static mix | $37.5\%$ error drop ($0.8500 \to 0.5315$) | `sample_support` |
| `lab03_wsd_vs_cosine_schedule` | WSD plateau + branch decay vs. fixed cosine | $1.70\times$ lower early-stop loss ($0.0318$ vs. $0.0540$) | `feedback_or_delay` |
| `lab04_hybrid_thinking_budget` | Routed `/think` + `/no_think` vs. always-`/think` | $93.6\%$ accuracy with $64.8\%$ fewer text pieces | `incentive_or_proxy_gap` |
| `lab05_attention_and_moe_flops` | 3:1 gated-hybrid attention & 256-choose-8+1 routing | $3.99\times$ less saved key-value traffic; $28.56\times$ capacity/FLOP | `waiting_or_movement` |
| `lab06_roofline_and_flash_tiling` | Fast on-chip memory tiling vs. naive off-chip attention | $64.7\times$ less main-memory traffic ($4080.1$ vs. $63.0$ op/B) | `waiting_or_movement` |
| `lab07_fsdp_vs_ddp_memory` | 8-way FSDP sharding vs. replicated DDP (14B model) | $8\times$ less static RAM ($28.0$ vs. $224.0$ GB/GPU) | `boundary_constraint` |
| `lab08_inference_kv_speculative` | Grouped key-value compression & 4-step draft-and-verify | $8.0\times$ smaller saved cache; $3.05$ pieces/target pass | `waiting_or_movement` |

---

## 3. Observable Disproof Conditions

Each mechanism in this synthesis fails if its underlying limit is violated:
- **Memory-Movement Claims (`lab05`, `lab06`, `lab08`):** Falsified if naive off-chip attention matched tiled attention at $N=8192$, if un-gated linear attention matched full-attention exact recall past $d_k \times d_v$ capacity at $N=65536$, or if $B=1$ generation saturated H100 math units.
- **Capacity & Schedule Claims (`lab03`, `lab07`):** Falsified if replicated DDP fit a 14B AdamW state inside 80 GB per GPU without sharding, or if misaligned cosine beat WSD branching at unexpected stop horizons.
- **Signal & Routing Claims (`lab01`, `lab02`, `lab04`):** Falsified if discrete chance-level quizzes beat continuous log-loss in power at $N=500$, if static mixing beat late annealing at equal clean budgets, or if routed dual-mode failed to cut generated length by over 50% at matched accuracy.
