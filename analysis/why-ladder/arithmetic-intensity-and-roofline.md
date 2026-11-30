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
