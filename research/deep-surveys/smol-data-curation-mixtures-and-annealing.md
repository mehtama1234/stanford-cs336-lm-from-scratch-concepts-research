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
