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
