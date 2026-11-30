# Kernel Fusion & Triton SRAM Tiling (FlashAttention Pattern)

> **Review status:** `draft_awaiting_meaning_review` | **Claims allowed:** `false`

## Provenance

- **Packet ID:** `course_concept:triton-kernel-fusion-sram-tiling`
- **Kind:** `course_concept`
- **Source:** `raw-material/lecture_06.py`
- **SHA-256:** `4be1200d93d1f38963d40d7c46a5be72dd67a230ebf8a48d446f018d5e8fa788`
- **Inspection scope:** `selected_sections_read`

## 5-Rung Why-Ladder

1. **What changed:** Fuse sequential elementwise and attention operations into a single tiled Triton kernel that keeps intermediate tiles inside fast on-chip SRAM instead of writing full matrices back to slow HBM.
2. **Why it helps:** Eliminating intermediate HBM round-trips cuts total off-chip bytes transferred by an order of magnitude while performing the exact same arithmetic.
3. **Why that matters (`waiting_or_movement` limit):** Directly removes the waiting_or_movement off-chip memory traffic wall on GPU kernels like GeLU, Softmax, and Attention.
4. **Simple picture:** Finishing three cooking steps on one cutting board beats walking ingredients back and forth to the basement freezer after every single chop.
5. **Disproof test:** If an unfused sequence of PyTorch ops writing intermediate tensors to HBM matched a fused SRAM-tiled Triton kernel on identical math and memory bandwidth, eliminating HBM round-trips would not explain the speedup.

## MML Layer 1 — Everyday Words First

- **Everyday words:** `trip`, `desk`, `shelf`, `step`, `fast`
- **Question & purpose:** How can doing the exact same math in one combined chip routine run several times faster than running each step separately?
- **Plain answer:** Running each math step separately forces the chip to save unfinished results back to a slow far shelf and fetch them again for the next step. Combining steps keeps small blocks right on the fast local desk until all steps finish. Cutting those slow shelf trips makes the exact same math run much fast and saves space.
- **Answer-changing condition:** If a block is too big to fit on the fast local desk, spilling back to the slow shelf erases the speedup.

## MML Layer 2 — Analogy, Boundary & Transfer

- **Familiar situation:** A baker measures, mixes, and shapes one batch on the kitchen counter instead of carrying the bowl back to the pantry after adding each ingredient.
- **What the analogy does NOT preserve:** Kitchen work happens sequentially by one baker, whereas GPU kernels tile blocks across thousands of parallel threads that must avoid bank conflicts and synchronization stalls.
- **Unfamiliar transfer puzzle:** A team implements layer norm followed by dropout and residual add as three separate PyTorch calls, and profiling shows 80% time spent in memory waits. How does writing one fused kernel fix it without changing a single math equation?
- **Same mechanism:** Fusing the three ops loads each vector from HBM once into SRAM, runs all three operations on-chip, and writes the final output once, cutting HBM traffic roughly 3x.

### Transfer Rubric

- **Strong:** Explains that separate calls trigger repeated HBM reads/writes of intermediate tensors, while a fused kernel keeps tiles in SRAM to cut off-chip memory traffic.
- **Partial:** Says kernel fusion reduces Python launch overhead, missing the dominant savings from eliminating intermediate HBM memory transfers.
- **Misconception:** Assumes fused kernels achieve speedup by approximating or skipping arithmetic operations.

## MML Layer 3 — Precise Terms & Evidence

| Formal term | Everyday anchor |
|---|---|
| **Kernel Fusion & SRAM Tiling** | Combining multiple steps on small blocks kept on the fast local chip desk to avoid slow shelf trips. |
| **HBM Round-Trip Traffic** | Writing intermediate results out to slow main GPU memory only to read them right back. |

### Evidence Boundaries

- **Boundaries:** Lecture 6 benchmarks naive vs. compiled vs. Triton GeLU and GPU memory hierarchy; optimal tile sizes depend on GPU SRAM capacity and register pressure.
- **Verification script:** `none`
- **Source spans:**
  - raw-material/lecture_06.py (benchmarking_and_profiling, naive_vs_builtin_vs_compiled_gelu, triton_gelu_kernel)
