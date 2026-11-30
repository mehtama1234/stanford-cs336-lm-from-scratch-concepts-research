# Autoregressive Inference: KV-Cache Memory Wall & Speculative Sampling

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:inference-kv-cache-speculative-decoding`
- **Kind:** `course_concept`
- **Source:** `raw-material/lecture_10.py`
- **SHA-256:** `e79acd9115d75f0b8bf4902d97dc41c1f6b5016778321f19c2dc241a90cfe9b9`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Separate compute-bound prefill from memory-bound autoregressive decode, shrink KV-cache footprint (GQA/MLA/quantization), and verify multi-token drafts in parallel via Speculative Sampling.
2. **Why it helps:** Single-token decoding reads the entire model weights and KV cache from HBM per generated token (low arithmetic intensity); verifying K draft tokens in one parallel forward pass raises arithmetic intensity and amortizes weight reads with exact target distribution.
3. **Why that matters (`waiting_or_movement` limit):** Removes the waiting_or_movement HBM-bandwidth wall that caps single-stream decoding tokens per second.
4. **Simple picture:** Having a fast junior editor draft five next words so the senior editor checks all five in one glance beats making the senior editor reread the entire encyclopedia for every single word.
5. **Disproof test:** If autoregressive decoding were compute-bound at batch size 1, verifying K draft tokens in parallel would cost K times more wall-clock time and yield zero speculative speedup.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `read`, `word`, `draft`, `check`, `memory`
- **Question & purpose:** Why does generating a reply one word at a time crawl compared to reading the whole prompt, and how does drafting ahead speed it up without changing quality?
- **Plain answer:** Reading a prompt processes all words together, keeping chip math units busy. Generating one word at a time forces the chip to read every weight and saved memory note for just one word. A tiny fast model can draft several next words ahead, and the big model checks the whole draft in one read. Accepted drafts save full reads while keeping the exact same answer.
- **Answer-changing condition:** If the big model rejects most drafts from the tiny model, extra drafting wastes time instead of saving memory reads.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** A busy doctor signs five pre-drafted standard prescriptions in one visit instead of walking back to the file cabinet five separate times.
- **What the analogy does NOT preserve:** A doctor uses judgment to approve drafts, whereas speculative sampling uses an exact mathematical rejection test that preserves the target model's exact probability distribution.
- **Unfamiliar transfer puzzle:** A serving team shrinks a 70B model's weights from 16-bit to 4-bit and adds a 1B draft model for batch-1 chat; latency drops nearly 4x with identical output quality. Why did both changes help?
- **Same mechanism:** Batch-1 decode is strictly HBM-bandwidth bound: 4-bit weights cut bytes read per step ~4x, and speculative verification checks multiple tokens per weight read without altering the exact output distribution.

### Transfer Rubric

- **Strong:** Identifies batch-1 decode as memory-bandwidth bound and explains how 4-bit weights shrink per-step HBM reads while speculative sampling amortizes reads across multiple verified draft tokens.
- **Partial:** Says 4-bit and drafting are faster, without explaining the low arithmetic intensity of batch-1 decode or exact speculative verification.
- **Misconception:** Assumes speculative decoding is a lossy shortcut that approximates the large model's answers.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **KV Cache & Decode Memory Wall** | Saved memory notes from prior words that must be read alongside all weights for every single generated word. |
| **Speculative Sampling** | Using a small fast model to draft several words and checking them in one parallel pass of the big model. |

### Evidence Boundaries

- **Boundaries:** Lecture 10 derives exact prefill vs. decode arithmetic intensity on Llama-2-13B; speculative speedup depends on draft acceptance rate and batch size.
- **Verification script:** `none`
- **Source spans:**
  - raw-material/lecture_10.py (arithmetic_intensity_of_inference, reduce_kv_cache_size, quantization, speculative_sampling)
