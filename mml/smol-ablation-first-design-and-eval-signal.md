# Why do small test runs lie when you grade them with hard multiple-choice exams?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** pilot, guess, smooth, baseline, noise

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do small pilot models give misleading answers on hard quizzes unless you measure smooth prediction error against one frozen baseline?

On a hard multiple-choice quiz, a small pilot model mostly has to guess, so random luck drowns out real gains in noise. Tracking smooth prediction error across clean held-out text against one frozen baseline reveals true progress early. Hard quizzes only become reliable once the model grows well past random guessing.

## 5-Rung Why-Ladder (Fundamental Limit: `sample_support`)
1. **What changed:** Ablation-first pretraining tests one variable at a time on a 1B/30B-100B proxy run using continuous held-out log-loss / bits-per-byte and early-emerging tasks instead of noisy chance-level benchmarks.
2. **Why it helps:** Continuous negative log-likelihood extracts smooth signal from every token instead of binary coin-flip pass/fail jumps near 25% chance, slashing measurement variance so genuine 1-2% data or architecture gains stand out cleanly.
3. **Why that matters:** It prevents false-positive or false-negative engineering bets before spending millions of GPU-hours on a flagship training marathon.
4. **Simple picture:** Testing two new running shoes by timing a child's sprint to the tenth of a second (smooth signal) instead of checking whether they beat an Olympic qualifying time (0% pass rate for both shoes).
5. **What would disprove it:** Compare statistical power (t-statistic) to detect a true 2% quality improvement across 500 questions near 25% chance versus continuous cross-entropy loss across 500 held-out passages; if the discrete chance-level quiz had higher power than continuous log-loss, this explanation would be falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A bakery testing two yeast recipes by measuring exact dough rise in millimeters instead of only checking whether loaves win first prize at a state fair.
- **Where the analogy breaks:** Dough rise maps monotonically to loaf volume, whereas lower validation cross-entropy on one domain can occasionally trade off against another domain unless stratified across web, code, and math slices.
- **Boundary / counterexample:** Some emergent capabilities (like long-horizon tool use) only appear at larger scale, so small-pilot loss cannot replace full-scale validation of post-training behaviors.
- **Transfer puzzle:** A medical lab screens 20 candidate drugs using a tiny 10-patient trial whose only endpoint is a rare 1% side effect, then picks the winner by luck. *Why is the rare binary endpoint unreliable here, and what continuous biomarker fixes the pilot screen?*
  - *Strong answer:* Identifies extreme binomial variance near a rare threshold and prescribes a continuous, monotonic biomarker measured against a frozen control group.
  - *Common misconception:* Claims binary outcomes are always more informative than continuous measurements in small pilots.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Proxy Ablation Harness** (a cheap 1B pilot run testing one variable at a time against a frozen baseline), **Continuous Bits-Per-Byte / Cross-Entropy** (smooth per-token prediction error that avoids chance-level quiz noise), **Emergent Threshold Variance** (high binomial guessing noise when a small model sits near random multiple-choice accuracy), **Stratified Domain Validation** (measuring held-out loss separately on web, code, math, and multilingual text)
- **Source:** `research/deep-surveys/smol-ablation-first-design-and-eval-signal.md` (SHA-256: `357080aa3bd6896e…`)
- **What proof does not establish:** Smooth loss gains at 1B/30B scale strongly predict pretraining perplexity, but do not guarantee identical rank order after heavy post-training RL.
