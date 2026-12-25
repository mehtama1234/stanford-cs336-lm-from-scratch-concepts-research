# Deduplication and Late-Stage Annealing Extract Maximum Signal from Scarce High-Quality Data

- **review_status:** `draft_awaiting_meaning_review`
- **claims_allowed:** `false`
- **Pinned Primary Source:** `raw-material/extracted/hf-smol-training-playbook.mdx` (*The Smol Training Playbook*, sections: *Datasets and mixing weights*, *The Art of Data Curation*; SHA-256 `d07650af9aac...`)
- **Dominant Fundamental Limit:** `sample_support` (raw web crawls are dominated by duplicates and low-signal text; high-signal reasoning, code, and math data is scarce and must be upsampled strategically during late annealing)

**Why does saving scarce high-quality math and code data for the final learning-rate decay phase beat mixing that exact same data evenly from step 1?**

Because high learning rates early in training overwrite specific details quickly, while repeating small clean datasets from the start causes memorization. Concentrating clean data when the learning rate decays lets weights settle directly onto high-signal patterns.

---

## 1. First-Principles Mechanism (Smol Training Playbook Synthesis)

Model capability is bounded first by what information exists in the training text (`hf-smol-training-playbook.mdx`, *The Art of Data Curation*):

1. **Filtering and Deduplication Over Raw Volume:**
   Raw web dumps contain massive boilerplate, spam, and exact or near-duplicate pages. Running rule-based and classifier-based quality filtering (such as educational-value classifiers) alongside MinHash fuzzy deduplication raises information density per text piece so every gradient step learns generalizable patterns instead of memorizing repeats.
2. **Domain-Balanced Multi-Stage Mixtures (Web, Code, Math, Multilingual):**
   A single static mixture across 10T+ text pieces wastes precious high-quality math, code, and textbook data early when the learning rate is huge, or under-represents it at the end when weights settle.
3. **Late-Stage Annealing (Mid-Training):**
   During the final 5–15% of training (as the learning rate decays), shifting the data mixture sharply toward the highest-quality curated, synthetic, and long-context reasoning, code, and math corpora produces large downstream gains without overfitting the whole run on small clean datasets.

---

## 2. Three-Lens Triangulation

- **Academia Signal:** Data repetition follows diminishing returns (Muennighoff et al.); repeating scarce high-quality text pieces 100x early causes memorization, whereas concentrating them during the final low-LR decay phase maximizes retention.
- **Industrial Lab Signal:** *The Smol Training Playbook* (SmolLM2 and SmolLM3) documents multi-stage curriculum mixing—broad deduplicated web early, progressive upsampling of math, code, and reasoning mid-run, and targeted high-quality annealing plus long-context extension at the end.
- **Industry Production Reality:** Data-engineering bugs (broken HTML extraction, silent text-splitter corruption, leaked eval sets, or accidental English-only over-filtering) cause far larger quality drops than minor attention-network tweaks.
- **Gap Diagnosis:** Treating all pretraining text pieces as interchangeable ignores extreme variance in signal density and the interaction between learning-rate decay and final-stage data quality.

---

## 3. Observable Disproof Test

Simulate a 2-domain training run (90% noisy web, 10% scarce high-signal math/code) under a decaying learning-rate schedule comparing (a) static uniform mixing throughout versus (b) late-stage annealing (upsampling high-signal text pieces during the final 15% LR-decay phase) at identical total unique high-signal counts. If late-stage annealing did *not* yield lower final high-signal error than static mixing, the annealing-curriculum explanation would be falsified.
