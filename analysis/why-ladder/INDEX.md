# Why-Ladder & MML First-Principles Briefs

- **Total briefs:** 6
- **Review status:** `draft_awaiting_meaning_review` (6)
- **Fundamental limits:** `waiting_or_movement` (2), `information` (1), `sample_support` (1), `incentive_or_proxy_gap` (1), `boundary_constraint` (1)

> Draft briefs remain `draft_awaiting_meaning_review` (`claims_allowed: false`) until a human runs `python3 scripts/why_ladder.py review <packet.json> --decision accept`.

## Flagship (6)

| Topic | Brief | Fundamental Limit | Source | Status |
|---|---|---|---|---|
| Why Moving Data Limits Modern Hardware More Than Doing Math | [arithmetic-intensity-and-roofline.md](arithmetic-intensity-and-roofline.md) | `waiting_or_movement` | `raw-material/sources/lecture_02.py` | `draft_awaiting_meaning_review` |
| Why Subword Merging Beats Raw Characters and Fixed Dictionaries | [bpe-subword-compression.md](bpe-subword-compression.md) | `information` | `raw-material/sources/lecture_01.py` | `draft_awaiting_meaning_review` |
| Why Compute-Optimal Training Balances Model Size and Data Tokens Together | [chinchilla-compute-optimal-scaling.md](chinchilla-compute-optimal-scaling.md) | `sample_support` | `raw-material/sources/lecture_09.txt` | `draft_awaiting_meaning_review` |
| Why Tiled Online Attention Avoids Writing the Full Score Matrix | [flash-attention-tiling.md](flash-attention-tiling.md) | `waiting_or_movement` | `raw-material/sources/lecture_06.py` | `draft_awaiting_meaning_review` |
| Why Verifiable Outcome Checks Beat Learned Reward Proxies for Reasoning | [rlvr-verifiable-rewards.md](rlvr-verifiable-rewards.md) | `incentive_or_proxy_gap` | `raw-material/sources/lecture_16.txt` | `draft_awaiting_meaning_review` |
| Why Sharding Optimizer States Beats Copying Every Weight Everywhere | [sharded-parallelism-communication.md](sharded-parallelism-communication.md) | `boundary_constraint` | `raw-material/sources/lecture_07.py` | `draft_awaiting_meaning_review` |
