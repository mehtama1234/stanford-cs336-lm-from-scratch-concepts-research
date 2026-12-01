# Why does saving your cleanest study material for the final stretch beat spreading it evenly?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** clean, noisy, stretch, settle, repeat

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does upsampling scarce high-quality math and code data during late learning-rate decay lift final skill more than mixing it uniformly from day one?

Early in training, big weight updates mostly build broad language structure from noisy web text, so spending scarce clean math and code early gets washed out or forces too many repeats. Saving clean material for the final cooling stretch lets weights settle directly around the highest-signal examples. If clean data were unlimited, spreading it everywhere would work just as well.

## 5-Rung Why-Ladder (Fundamental Limit: `sample_support`)
1. **What changed:** Multi-stage data curricula filter and deduplicate broad web text for early training, then sharply upsample scarce high-quality math, code, synthetic, and long-context data during late-stage learning-rate annealing.
2. **Why it helps:** During the final low-learning-rate decay phase, parameter updates settle into a local basin shaped heavily by the latest gradients; concentrating scarce high-signal tokens there maximizes retention without burning excessive repetition epochs early.
3. **Why that matters:** It extracts maximum capability from finite high-signal sample support without triggering verbatim memorization or losing broad web coverage.
4. **Simple picture:** Studying for finals by reading broad background chapters all semester and saving the sharpest practice problem sets for the last two weeks right before the exam so the exact problem patterns stay fresh.
5. **What would disprove it:** Simulate a 2-domain run (90% noisy web, 10% scarce high-signal math/code) under decaying learning rate comparing static uniform mixing versus late-stage annealing at identical total high-signal tokens; if late annealing did not yield lower final high-signal error than static mixing, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** Sanding wood with coarse grit first to shape the board and switching to scarce fine-grit paper only during the final finishing pass so fine grit is not wasted on rough bumps.
- **Where the analogy breaks:** Wood does not forget its coarse shape, whereas a neural network can suffer catastrophic forgetting of broad web knowledge if late annealing drops general web text to 0%.
- **Boundary / counterexample:** If late annealing drops general web and multilingual text too aggressively (e.g., to 0%), the model overfits to narrow benchmarks and forgets broad factual knowledge.
- **Transfer puzzle:** A chef-in-training has only 5 hours with a master pastry instructor during a 100-hour culinary bootcamp; spending all 5 hours on day one before learning basic knife skills wastes the master's fine tips. *Why does scheduling the 5 master hours in the final week yield higher final dish quality, and what happens if the student ignores savory cooking completely that week?*
  - *Strong answer:* Connects late-stage fine-tuning to basin settling on scarce clean signal, and identifies forgetting of broad savory skills if the general anchor drops to zero.
  - *Common misconception:* Claims the timing of scarce high-quality practice has zero effect as long as total hours match.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Mid-Training / Late-Stage Annealing** (upsampling scarce clean data during the final learning-rate cooling stretch), **Quality Filtering & MinHash Deduplication** (removing noisy boilerplate and duplicate pages so every step learns fresh signal), **Data Repetition Diminishing Returns** (shrinking gains when scarce clean tokens are repeated too many times), **Curriculum Mixture Scheduling** (shifting domain weights across training stages instead of holding one static ratio)
- **Source:** `research/deep-surveys/smol-data-curation-mixtures-and-annealing.md` (SHA-256: `9b5ad5494eca67de…`)
- **What proof does not establish:** Late annealing sharpens skills present in the clean mix, but cannot substitute for missing foundational language coverage in the main pretraining body.
