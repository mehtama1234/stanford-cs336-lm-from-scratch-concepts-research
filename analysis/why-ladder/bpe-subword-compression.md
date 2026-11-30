# Why Subword Merging Beats Raw Characters and Fixed Dictionaries

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cs336-bpe-subword-compression`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/lecture_01.py`
- **SHA-256:** `a7d47339eab889679010e926db8beb79f475a0596243f19bb15dbd69223f67e6`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Byte-pair encoding starts from raw bytes and repeatedly merges the most frequent adjacent symbol pair into one new symbol until reaching a target vocabulary size.
2. **Why it helps:** Common words collapse into single short symbols while rare words split into smaller known pieces, preventing unknown-word drops without exploding sequence length.
3. **Why that matters (`information` limit):** Every extra piece in a sequence forces quadratic pairwise comparisons across the context window, so shrinking sequence length directly cuts memory and compute cost.
4. **Simple picture:** Like giving common phrases one shorthand stamp while still keeping single letters for rare names, so a telegram stays short without ever dropping an unfamiliar word.
5. **Disproof test:** If a corpus has uniformly random bytes with zero repeated pairs, merging adjacent pairs fails to shorten sequences and adds table overhead for no gain.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `letter`, `chunk`, `list`, `length`, `rare`
- **Question & purpose:** How can a reader keep messages short without ever getting stuck on a brand-new word?
- **Plain answer:** Reading one letter at a time makes every message long. Keeping a huge word list still fails whenever a rare word appears. Merging common letter pairs into one chunk keeps the list small and the message length short. Any rare word simply breaks back into smaller known chunks.
- **Answer-changing condition:** If every symbol sequence is purely random noise with no repeating pairs, merging pairs cannot shorten the message length.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** A postal clerk uses single rubber stamps for common city names while still keeping individual letter stamps for unfamiliar villages.
- **What the analogy does NOT preserve:** Rubber stamps are chosen once by hand, whereas subword tables are learned greedily from frequency counts and can split the same word differently depending on leading spaces.
- **Unfamiliar transfer puzzle:** A factory logs millions of sensor codes; most bursts repeat a few patterns, but new fault codes appear weekly. Should it log raw bits, fixed fault IDs, or learned frequent chunks?
- **Same mechanism:** Both settings balance codebook size against message length under the same information-compression tradeoff.

### Transfer Rubric

- **Strong:** Chooses learned frequent chunks, explains how common bursts shrink log length while rare fault codes still decompose cleanly without unknown-code errors.
- **Partial:** Picks learned chunks to save space but forgets how rare unseen fault codes are still representable.
- **Misconception:** Assumes a larger fixed fault dictionary eliminates unknown codes forever.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Byte-Pair Encoding (BPE)** | Greedy merging of the most frequent adjacent byte or chunk pairs into a fixed-size codebook. |
| **Compression ratio** | How many raw bytes each output chunk represents on average. |

### Evidence Boundaries

- **Boundaries:** Covers byte-level BPE design and tradeoffs from CS336 Lecture 1; does not claim BPE is optimal for non-text modalities.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/lecture_01.py: BPE tokenizer overview and merge loop
