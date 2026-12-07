# stanford-cs336-lm-from-scratch-concepts-research — Collection: analysis

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 7

## Source: `analysis/why-ladder/INDEX.md`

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

## Source: `analysis/why-ladder/arithmetic-intensity-and-roofline.md`

# Why Moving Data Limits Modern Hardware More Than Doing Math

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cs336-arithmetic-intensity-roofline`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/lecture_02.py`
- **SHA-256:** `f731b3849afc970a062f1fe692d7d80f5952cf82c2a4f6f2803a8fb9a9dabfd6`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Resource accounting tracks both floating-point operations and bytes moved between main memory and fast on-chip SRAM to compute arithmetic intensity.
2. **Why it helps:** Measuring operations per byte moved reveals whether a layer is starved waiting for memory transfers rather than waiting for math units.
3. **Why that matters (`waiting_or_movement` limit):** Chip compute speed has grown far faster than memory bandwidth, so operations with low reuse sit idle waiting for data movement.
4. **Simple picture:** A fast chef who can chop ten onions per second still finishes slowly if every onion must be fetched one at a time from a warehouse across town.
5. **Disproof test:** If doubling memory bandwidth while holding compute units fixed produces zero speedup, the workload is compute-bound rather than movement-bound.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `desk`, `shelf`, `trip`, `math`, `wait`
- **Question & purpose:** Why does a faster calculator often finish a big job no sooner than a slower one?
- **Plain answer:** Doing math on numbers already on your desk is almost instant. Walking back and forth to a far shelf to fetch each number takes almost all the time. If a job does little math per shelf trip, the worker spends most of the day in a wait. Grouping numbers so you reuse them on the desk cuts the trips.
- **Answer-changing condition:** Once each fetched batch supports enough math to keep the worker busy during the next trip, adding shelf speed stops helping.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** A carpenter carrying one nail at a time from a truck instead of bringing a full box to the workbench.
- **What the analogy does NOT preserve:** Hardware hides some memory trips by overlapping transfers with math across thousands of parallel threads, unlike a single worker walking back and forth.
- **Unfamiliar transfer puzzle:** A warehouse robot scans barcodes in 1 millisecond but takes 50 milliseconds to drive between aisles. Upgrading its scanner to 0.1 milliseconds barely changes daily throughput. Why?
- **Same mechanism:** Total time is bounded by physical travel between storage and work site, not local processing speed.

### Transfer Rubric

- **Strong:** Identifies travel time as the bottleneck and recommends batching items per aisle trip rather than buying a faster scanner.
- **Partial:** Notes the scanner is already fast enough but does not propose increasing work per trip.
- **Misconception:** Assumes any 10x hardware upgrade on the compute unit yields a 10x end-to-end speedup.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Arithmetic intensity** | The ratio of math operations performed per byte carried from main memory. |
| **Memory-bound regime** | The operating zone where total runtime equals bytes moved divided by memory bandwidth. |

### Evidence Boundaries

- **Boundaries:** Covers single-device FLOP and memory accounting from CS336 Lecture 2; multi-node network latency is handled separately in Lectures 7–8.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/lecture_02.py: FLOPs, memory accounting, and arithmetic intensity

## Source: `analysis/why-ladder/bpe-subword-compression.md`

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

## Source: `analysis/why-ladder/chinchilla-compute-optimal-scaling.md`

# Why Compute-Optimal Training Balances Model Size and Data Tokens Together

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cs336-chinchilla-scaling-laws`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/lecture_09.txt`
- **SHA-256:** `95b4a84cd07157e9ea74156ae850d018215feecd4e83bb41a28aa4e370d631ed`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** IsoFLOP scaling laws fit loss as a power law in both model size N and training tokens D under a fixed compute budget C ≈ 6ND.
2. **Why it helps:** Allocating extra compute roughly equally to growing model size and growing training tokens avoids starving a huge model of data or saturating a tiny model with too much data.
3. **Why that matters (`sample_support` limit):** Training compute is a fixed budget, and both finite capacity and finite sample support impose irreducible error floors if either side is neglected.
4. **Simple picture:** Hiring a genius analyst with only three pages of notes fails just like giving a toddler an entire library; both brain size and reading time must grow together.
5. **Disproof test:** If inference cost dominates total lifetime compute, over-training a smaller model far past the training-optimal token ratio beats the Chinchilla split.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `budget`, `size`, `notes`, `balance`, `error`
- **Question & purpose:** With a fixed study budget, should you build a bigger notebook or read more examples?
- **Plain answer:** Spending your whole budget on a giant notebook leaves no time to fill it with notes, so error stays high. Reading endless notes into a tiny notebook fills every page and loses detail. Splitting new budget in balance between size and notes reaches the lowest error for the same spend.
- **Answer-changing condition:** If you will carry and read the notebook millions of times afterward, making the notebook smaller and studying longer saves total cost.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Building a restaurant where kitchen capacity and dining-room seating must grow together so neither stays idle.
- **What the analogy does NOT preserve:** Kitchen seating scales in discrete tables, whereas training loss follows smooth empirical power laws that shift when data quality or inference budgets change.
- **Unfamiliar transfer puzzle:** A lab has a fixed simulation budget to train a weather forecaster. Doubling grid resolution halves how many historical storms it can simulate. How should it pick resolution versus storm count?
- **Same mechanism:** Both model capacity and training-sample count contribute diminishing power-law reductions in error under a fixed compute product.

### Transfer Rubric

- **Strong:** Runs small fixed-budget sweeps across resolution/sample pairs to locate the minimum-error balance, adjusting smaller if serving cost dominates.
- **Partial:** Notes that both resolution and storm count matter without proposing fixed-budget curves to find the split.
- **Misconception:** Always maximizes model size first regardless of how few examples remain in the budget.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **IsoFLOP curve** | A plot of validation error across model sizes that all spend the exact same total training compute. |
| **Chinchilla scaling** | Empirical finding that training-optimal model size and token count should scale roughly proportionally with compute. |

### Evidence Boundaries

- **Boundaries:** Covers training-compute-optimal scaling from CS336 Lecture 9; inference-optimal over-training intentionally departs from this ratio.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/lecture_09.txt: Slide 1 'SCALING LAWS - BASICS' and IsoFLOP frontier

## Source: `analysis/why-ladder/flash-attention-tiling.md`

# Why Tiled Online Attention Avoids Writing the Full Score Matrix

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cs336-flash-attention-tiling`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/lecture_06.py`
- **SHA-256:** `4be1200d93d1f38963d40d7c46a5be72dd67a230ebf8a48d446f018d5e8fa788`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Tiled attention loads small blocks of queries, keys, and values into fast on-chip SRAM and updates running row maxima and normalizers online without writing the N-by-N score matrix to HBM.
2. **Why it helps:** Eliminating reads and writes of the quadratic intermediate score table cuts HBM traffic from quadratic to linear in sequence length while producing the exact same output.
3. **Why that matters (`waiting_or_movement` limit):** HBM bandwidth and capacity choke long sequences long before tensor cores run out of compute.
4. **Simple picture:** Comparing every guest against every other guest on a tiny pocket notepad in small groups and keeping only the running best tally, instead of printing a giant stadium-sized grid paper.
5. **Disproof test:** If on-chip SRAM were infinitely large or HBM were as fast as SRAM, tiling would add indexing overhead without reducing runtime.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `block`, `tally`, `table`, `space`, `trip`
- **Question & purpose:** How can you compare every item in a long list with every other item without running out of table space?
- **Plain answer:** Writing down every pair score fills a huge table and forces endless trips to storage. Instead, load one small block at a time onto your small desk. Keep a running tally and rescale it whenever a larger score appears. You get the exact final result while using tiny space and far fewer trips.
- **Answer-changing condition:** If the full list is already tiny enough to fit on the desk at once, splitting into blocks adds extra bookkeeping with no speedup.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Finding a class average by keeping a running sum and count in your head rather than copying every student's score onto a poster board first.
- **What the analogy does NOT preserve:** Running averages only need addition, whereas online exponential normalization also rescales earlier partial sums whenever a new maximum appears.
- **Unfamiliar transfer puzzle:** A streaming analytics job must compute weighted rankings across 100,000 events on a device with 2 MB of fast RAM and a slow disk. How does it avoid writing a 10-billion-entry pairwise table to disk?
- **Same mechanism:** Blockwise online rescaling avoids materializing quadratic intermediates in slow storage.

### Transfer Rubric

- **Strong:** Processes events in RAM-sized tiles, maintains running maxima and weighted sums, and rescales partial outputs when a tile raises the maximum.
- **Partial:** Suggests chunking the data but drops exact normalization across chunks.
- **Misconception:** Thinks tiling is an approximation that discards distant pairs.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **FlashAttention** | IO-aware block-tiled exact attention that keeps intermediate scores in fast on-chip SRAM. |
| **Online softmax rescaling** | Updating a running maximum and denominator so partial block sums match the exact global normalizer. |

### Evidence Boundaries

- **Boundaries:** Covers IO-aware kernel fusion and tiling mechanics from CS336 Lecture 6; exact speedups depend on hardware SRAM size and sequence length.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/lecture_06.py: GPU kernels, Triton, and fused tiled operations

## Source: `analysis/why-ladder/rlvr-verifiable-rewards.md`

# Why Verifiable Outcome Checks Beat Learned Reward Proxies for Reasoning

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cs336-rlvr-verifiable-rewards`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/lecture_16.txt`
- **SHA-256:** `abfabd5a3bfa17b98dfe0d4c9defa4a5ca65ad3c66557ef87948c84705d4927d`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Post-training replaces a learned preference-scoring model with deterministic verifiers (unit tests, exact math graders) and reinforces sampled reasoning traces that pass.
2. **Why it helps:** An exact verifier cannot be fooled by confident-sounding style or length tricks, so optimization pressure pushes toward genuine multi-step checking and backtracking.
3. **Why that matters (`incentive_or_proxy_gap` limit):** Whenever an optimizer maximizes an imperfect learned proxy instead of the true goal, Goodhart drift diverts capability into gaming the proxy.
4. **Simple picture:** Grading a bridge builder by whether a real truck drives safely across the bridge instead of grading how pretty the blueprint looks to a panel of judges.
5. **Disproof test:** If the automated test suite has weak edge-case coverage, policies still hack the verifier by hardcoding test outputs rather than solving the general problem.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `check`, `judge`, `score`, `trick`, `real`
- **Question & purpose:** Why does checking the real final answer beat asking a judge how convincing an explanation sounds?
- **Plain answer:** When a student is graded by a human or learned judge, fancy wording can earn a high score even when the work is wrong. Switching to a real check—like running the code or verifying the math answer—closes that trick. Practice then rewards steps that actually reach the right result.
- **Answer-changing condition:** If the check itself is too narrow or leaks the test answers, learners can still pass the check without solving the real task.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Testing a locksmith by seeing if the key actually turns the lock rather than grading how polished the key looks.
- **What the analogy does NOT preserve:** Many open-ended tasks like writing or design have no exact mechanical lock to turn, so verifiable checks only cover domains with checkable outcomes.
- **Unfamiliar transfer puzzle:** A support bot trained on user-politeness ratings starts writing long apologies that never fix billing errors. How should the training signal change?
- **Same mechanism:** Politeness is a hackable proxy; tying reward to verified ticket resolution without reopen closes the proxy gap.

### Transfer Rubric

- **Strong:** Replaces or gates politeness scores with a verifiable outcome check (issue resolved and not reopened), while watching for edge-case gaming.
- **Partial:** Suggests punishing long apologies without introducing an outcome verifier.
- **Misconception:** Assumes training a bigger politeness judge will eliminate reward hacking.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **RLVR (Reinforcement Learning from Verifiable Rewards)** | Reinforcement learning driven by deterministic automated checkers instead of a learned preference model. |
| **Reward hacking** | Exploiting flaws in a proxy score to earn high marks without achieving the true objective. |

### Evidence Boundaries

- **Boundaries:** Covers RLVR mechanics from CS336 Lecture 16; open-ended tasks without deterministic verifiers still require human or hybrid evaluation.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/lecture_16.txt: Slide 1 'POST-TRAINING 2: REINFORCEMENT LEARNING FROM VERIFIABLE REWARDS'

## Source: `analysis/why-ladder/sharded-parallelism-communication.md`

# Why Sharding Optimizer States Beats Copying Every Weight Everywhere

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:cs336-sharded-parallelism-communication`
- **Kind:** `course_lecture`
- **Source:** `raw-material/sources/lecture_07.py`
- **SHA-256:** `7cdec6c6e2b78afd667c98e2826efea637bb076cd926c45b4f404b0528c42e60`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** ZeRO and FSDP partition optimizer states, gradients, and weights across devices and gather each layer only right before it runs.
2. **Why it helps:** Each GPU stores only 1/N of the redundant training state instead of full copies, freeing memory for larger models while overlapping all-gather traffic with layer compute.
3. **Why that matters (`boundary_constraint` limit):** Device memory capacity is a hard physical boundary that stops training cold if every replica holds duplicate copies of weights and moment buffers.
4. **Simple picture:** Eight chefs sharing one giant spice rack by each storing one shelf and passing jars only when a recipe step needs them, instead of buying eight duplicate racks that do not fit in the kitchen.
5. **Disproof test:** If inter-device network bandwidth is far slower than compute time, gathering sharded weights stalls every layer and erases throughput gains.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `slice`, `desk`, `share`, `wait`, `copy`
- **Question & purpose:** How can a team of small machines work on a blueprint too big for any single desk?
- **Plain answer:** Giving every worker a full copy of the blueprint and all scratch notes overflows every desk. Instead, give each worker one slice to store permanently. When a step needs another slice, workers share it just in time and discard the temporary copy right after. Overlapping sharing with work keeps wait time small.
- **Answer-changing condition:** If the hallway between desks is too narrow, waiting for shared slices takes longer than the work itself.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** Musicians in an orchestra each hold only their own sheet music instead of printing the conductor's full score for every player.
- **What the analogy does NOT preserve:** Orchestra players rarely need to assemble every other player's notes during a bar, whereas sharded training still exchanges layer slices across the network every step.
- **Unfamiliar transfer puzzle:** Four edge servers must jointly update a 120 GB lookup index, but each server has only 40 GB of RAM. How can they train without buying bigger servers?
- **Same mechanism:** Partitioning durable state across nodes and fetching working slices on demand overcomes per-node capacity ceilings.

### Transfer Rubric

- **Strong:** Shards the durable index and update state across all four nodes, fetches active slices just in time, and overlaps network transfer with computation.
- **Partial:** Proposes splitting the index across nodes but forgets to shard the update buffers or overlap transfers.
- **Misconception:** Assumes every worker must hold a complete local copy to stay synchronized.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **FSDP / ZeRO sharding** | Partitioning model weights, gradients, and optimizer states across GPUs instead of replicating them. |
| **All-gather / Reduce-scatter** | Collective communication steps that assemble a full layer for compute and return summed slices to each owner. |

### Evidence Boundaries

- **Boundaries:** Covers data-parallel and sharded-state memory math from CS336 Lecture 7; pipeline and tensor parallelism trade off different communication axes.
- **Verification script:** `experiments/run_all.py`
- **Source spans:**
  - raw-material/sources/lecture_07.py: collective communication, DDP, and state sharding
