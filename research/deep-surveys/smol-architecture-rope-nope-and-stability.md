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
