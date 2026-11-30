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
