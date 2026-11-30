# Why-Ladder & MML First-Principles Briefs

- **Total briefs:** 6
- **Review status:** `draft_awaiting_meaning_review` (6)
- **Fundamental limits:** `waiting_or_movement` (4), `information` (1), `sample_support` (1)

> Draft briefs remain `draft_awaiting_meaning_review` (`claims_allowed: false`) until a human runs `python3 scripts/why_ladder.py review <packet.json> --decision accept`.

## Flagship (6)

| Topic | Brief | Fundamental Limit | Source | Status |
|---|---|---|---|---|
| Resource Accounting: FLOPs, Memory Footprint & Arithmetic Intensity | [arithmetic-intensity-resource-accounting.md](arithmetic-intensity-resource-accounting.md) | `waiting_or_movement` | `raw-material/lecture_02.py` | `draft_awaiting_meaning_review` |
| Byte-Pair Encoding (BPE) & Sequence Length vs. Vocabulary Tradeoff | [bpe-tokenization-compression.md](bpe-tokenization-compression.md) | `information` | `raw-material/lecture_01.py` | `draft_awaiting_meaning_review` |
| Multi-GPU Parallelism: Data/Tensor Sharding & Collective Communication | [distributed-parallelism-communication-wall.md](distributed-parallelism-communication-wall.md) | `waiting_or_movement` | `raw-material/lecture_07.py` | `draft_awaiting_meaning_review` |
| Autoregressive Inference: KV-Cache Memory Wall & Speculative Sampling | [inference-kv-cache-speculative-decoding.md](inference-kv-cache-speculative-decoding.md) | `waiting_or_movement` | `raw-material/lecture_10.py` | `draft_awaiting_meaning_review` |
| Pretraining Data Filtering, MinHash/LSH Deduplication & Mixing | [pretraining-data-filtering-deduplication.md](pretraining-data-filtering-deduplication.md) | `sample_support` | `raw-material/lecture_14.py` | `draft_awaiting_meaning_review` |
| Kernel Fusion & Triton SRAM Tiling (FlashAttention Pattern) | [triton-kernel-fusion-sram-tiling.md](triton-kernel-fusion-sram-tiling.md) | `waiting_or_movement` | `raw-material/lecture_06.py` | `draft_awaiting_meaning_review` |
