# Why is generating one reply word so much slower than reading a whole prompt?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** draft, check, shelf, stream, crowd

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why do GPUs loaf while writing one reply token at a time, and how do shrinking cached notes and checking draft guesses in parallel break the speed limit?

Reading a whole prompt feeds a crowd of words at once, keeping the GPU busy. Writing one reply word at a time forces the chip to stream every weight off the shelf for a single step. Shrinking cached notes and having a tiny helper draft several guesses to check together speeds up replies without changing the answer.

## 5-Rung Why-Ladder (Fundamental Limit: `waiting_or_movement`)
1. **What changed:** Modern inference stacks separate compute-bound prefill from memory-bandwidth-bound decode, compress the KV cache via GQA/MLA + PagedAttention, and use speculative decoding (small draft model + parallel target verification).
2. **Why it helps:** At batch size 1, decode has arithmetic intensity ~1 FLOP/byte against H100's 295 ridge point, so verifying k draft tokens in one parallel pass rides the exact same weight-streaming cost while shrinking KV cache lets more requests share each weight read.
3. **Why that matters:** It converts wasted HBM bandwidth during sequential token generation into higher throughput and lower per-token latency without altering the target model's output distribution.
4. **Simple picture:** Instead of driving a 40-ton delivery truck across town for one letter at a time, a courier bikes over 5 draft letters and the truck verifies all 5 in a single trip.
5. **What would disprove it:** Measure H100 decode tokens/sec at B=1 versus B=256 and 4-step speculative decoding; if B=1 decode saturated Tensor Core FLOPs or verifying 4 draft tokens took 4x longer than 1 token, the memory-bandwidth-bound decode explanation is falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A professor spending ten minutes walking to the library archive just to check one footnote, versus bringing a student's five pre-checked citations and verifying all five in one visit.
- **Where the analogy breaks:** In speculative decoding, modified rejection sampling guarantees the exact mathematical probability distribution of the target model, whereas a human editor might still miss subtle errors.
- **Boundary / counterexample:** When batch size is already huge (above ~295 on H100), decode turns compute-bound, so speculative drafting adds overhead instead of free speed.
- **Transfer puzzle:** A slow security scanner must inspect a massive rulebook on disk for every single suitcase, taking 10 seconds per bag whether it checks 1 bag or 8 bags in one scan. *Why does a fast pre-screener tagging 5 likely bags for one joint scan speed up the line without lowering security?*
  - *Strong answer:* Identifies loading the rulebook as the fixed bandwidth cost, explains that checking 5 bags in one scan amortizes that load, and notes that exact verification preserves zero false passes.
  - *Common misconception:* Claims pre-screening skips final verification and lowers accuracy.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **Prefill vs. Decode Arithmetic Intensity** (reading the prompt in a busy crowd (>295 FLOP/byte) versus streaming one reply token (~1 FLOP/byte)), **GQA / MLA & PagedAttention** (shrinking and neatly shelving past token notes so larger crowds fit in memory), **Speculative Sampling** (having a small helper draft guesses that the big model checks in one lossless parallel pass), **Continuous Batching** (swapping finished requests out immediately so active requests keep sharing weight reads)
- **Source:** `research/deep-surveys/inference-kv-cache-and-speculative-decoding.md` (SHA-256: `e08836ad2c352574…`)
- **What proof does not establish:** Speculative decoding speedup depends on draft acceptance rate and latency; on adversarial or low-predictability tasks, acceptance drops and gains shrink.
