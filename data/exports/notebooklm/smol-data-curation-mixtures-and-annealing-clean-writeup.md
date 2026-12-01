# Why does saving your cleanest study material for the final stretch beat spreading it evenly? — Clean Companion Writeup

> **Domain:** `stanford-cs336-lm-from-scratch-concepts-research` · **Fundamental Limit:** `sample_support` · **Status:** `draft_awaiting_meaning_review`

## 1. Plain-Language Takeaway
**Puzzle:** Why does upsampling scarce high-quality math and code data during late learning-rate decay lift final skill more than mixing it uniformly from day one?

Early in training, big weight updates mostly build broad language structure from noisy web text, so spending scarce clean math and code early gets washed out or forces too many repeats. Saving clean material for the final cooling stretch lets weights settle directly around the highest-signal examples. If clean data were unlimited, spreading it everywhere would work just as well.

## 2. 5-Rung Why-Ladder
1. **What changed:** Multi-stage data curricula filter and deduplicate broad web text for early training, then sharply upsample scarce high-quality math, code, synthetic, and long-context data during late-stage learning-rate annealing.
2. **Why it helps:** During the final low-learning-rate decay phase, parameter updates settle into a local basin shaped heavily by the latest gradients; concentrating scarce high-signal tokens there maximizes retention without burning excessive repetition epochs early.
3. **Why that matters:** It extracts maximum capability from finite high-signal sample support without triggering verbatim memorization or losing broad web coverage.
4. **Simple picture:** Studying for finals by reading broad background chapters all semester and saving the sharpest practice problem sets for the last two weeks right before the exam so the exact problem patterns stay fresh.
5. **What would disprove it:** Simulate a 2-domain run (90% noisy web, 10% scarce high-signal math/code) under decaying learning rate comparing static uniform mixing versus late-stage annealing at identical total high-signal tokens; if late annealing did not yield lower final high-signal error than static mixing, this explanation would be falsified.

## 3. Analogy & Where It Breaks
- **Familiar example:** Sanding wood with coarse grit first to shape the board and switching to scarce fine-grit paper only during the final finishing pass so fine grit is not wasted on rough bumps.
- **Where it breaks:** Wood does not forget its coarse shape, whereas a neural network can suffer catastrophic forgetting of broad web knowledge if late annealing drops general web text to 0%.

## 4. Active-Recall Transfer Check
- **Scenario:** A chef-in-training has only 5 hours with a master pastry instructor during a 100-hour culinary bootcamp; spending all 5 hours on day one before learning basic knife skills wastes the master's fine tips.
- **Question:** *Why does scheduling the 5 master hours in the final week yield higher final dish quality, and what happens if the student ignores savory cooking completely that week?*
- **Strong answer:** Connects late-stage fine-tuning to basin settling on scarce clean signal, and identifies forgetting of broad savory skills if the general anchor drops to zero.
- **Common misconception:** Claims the timing of scarce high-quality practice has zero effect as long as total hours match.
