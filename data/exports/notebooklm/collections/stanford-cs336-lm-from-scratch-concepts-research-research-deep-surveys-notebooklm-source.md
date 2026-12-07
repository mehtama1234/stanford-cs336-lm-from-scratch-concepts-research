# stanford-cs336-lm-from-scratch-concepts-research — Collection: research-deep-surveys

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 4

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
