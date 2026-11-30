# Pretraining Data Filtering, MinHash/LSH Deduplication & Mixing

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:pretraining-data-filtering-deduplication`
- **Kind:** `course_concept`
- **Source:** `raw-material/lecture_14.py`
- **SHA-256:** `8e0e17f868002f2e8f73afed018b2dd787c0a1b371eec599c44d8dbfe555ae9b`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Transform raw web crawls through quality filtering, exact and fuzzy MinHash + Locality-Sensitive Hashing (LSH) deduplication, and intentional domain mixing before pretraining.
2. **Why it helps:** Removing duplicate boilerplate and low-signal crawl spam prevents the model from memorizing repeated junk and concentrates gradient updates on diverse high-information tokens.
3. **Why that matters (`sample_support` limit):** Improves effective sample_support per training FLOP by preventing redundant copies from wasting compute and inflating memorization.
4. **Simple picture:** Studying 100 distinct textbooks teaches far more than reading the same photocopied pamphlet 100 times with slightly different headers.
5. **Disproof test:** If training on raw unfiltered, heavily duplicated Common Crawl matched filtered and LSH-deduplicated corpora at equal token count and FLOPs, deduplication and filtering would add no lift.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `copies`, `junk`, `clean`, `unique`, `budget`
- **Question & purpose:** Why can throwing away half of a giant web dataset actually produce a stronger language model on the same training budget?
- **Plain answer:** Raw web crawls are packed with repeated boilerplate, ads, and near-exact copies. Training on repeated junk wastes your compute budget memorizing the same page over and over. Fast fingerprint hashes spot and strip near-copies across billions of pages. Spending the same budget on clean, unique text teaches far more per token.
- **Answer-changing condition:** If an overly harsh filter strips out rare valid code, math, or minority dialects, cutting data shrinks coverage and hurts generalization.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** A student preparing for an exam removes fifty duplicate practice sheets so every hour of study covers a fresh topic.
- **What the analogy does NOT preserve:** A student can spot duplicate pages by eye, whereas trillion-token web crawls require probabilistic MinHash/LSH buckets to find near-duplicates without O(N^2) pairwise checks.
- **Unfamiliar transfer puzzle:** A company trains a code model on 200B raw scraped tokens containing thousands of forked copies of the same template repo; training loss drops fast, yet held-out coding accuracy stalls. What pipeline step is missing?
- **Same mechanism:** Near-duplicate forks inflate apparent dataset size while starving unique sample support; exact + MinHash/LSH fuzzy deduplication removes redundant forks so compute goes to distinct code patterns.

### Transfer Rubric

- **Strong:** Diagnoses near-duplicate memorization from forked repos and prescribes exact plus MinHash/LSH fuzzy deduplication and balanced domain mixing.
- **Partial:** Suggests removing exact duplicate files, missing that lightly edited forks require fuzzy MinHash/LSH deduplication.
- **Misconception:** Assumes low training loss proves the 200B raw corpus is teaching broad coding skill.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **MinHash & Locality-Sensitive Hashing (LSH)** | Fast fingerprint hashes that bucket near-identical pages together without comparing every pair. |
| **Data Filtering & Mixing** | Removing crawl junk and balancing domain shares so each training token carries fresh signal. |

### Evidence Boundaries

- **Boundaries:** Lecture 14 derives MinHash/LSH collision probabilities and data-pipeline stages; aggressive classifier filtering can introduce subtle topical or demographic biases.
- **Verification script:** `none`
- **Source spans:**
  - raw-material/lecture_14.py (transformation, filtering, exact_deduplication, jaccard_minhash, locality_sensitive_hashing, data_mixing)
