# Why do giant models split their memory across GPUs instead of copying everything everywhere?

> **Status:** `draft_awaiting_meaning_review` · `claims_allowed: false` · **Everyday words:** notebook, split, copy, share, wire

## Layer 1 — Everyday Puzzle & Plain Answer
**Puzzle:** Why does splitting optimizer states and weights across GPUs let huge models train without blowing up memory or adding extra network traffic?

A giant model's training notebook is far too heavy for one GPU to hold alone. If every GPU keeps a full copy, memory fills up long before the model gets big. Splitting the notebook across GPUs and fetching each page only when needed fits huge models while keeping wire traffic the same.

## 5-Rung Why-Ladder (Fundamental Limit: `boundary_constraint`)
1. **What changed:** FSDP/ZeRO replaces replicated Data Parallelism (DDP `all-reduce`) with sharded state across ranks, running `all-gather` just before a layer computes and `reduce-scatter` right after, paired with Tensor Parallelism inside fast NVLink nodes and Pipeline Parallelism across slower links.
2. **Why it helps:** Sharding weights, gradients, and Adam states across $N$ GPUs cuts per-GPU static memory by $N\times$, and because `all-reduce` equals `reduce-scatter` plus `all-gather`, FSDP transfers the exact same total bytes while overlapping communication with compute.
3. **Why that matters:** It removes the single-GPU HBM capacity ceiling so multi-billion-parameter models can train across clusters matched to each interconnect's speed.
4. **Simple picture:** Eight musicians sharing one giant orchestral score by each holding 1/8th of the pages and passing only the current measure around the table as they play.
5. **What would disprove it:** Train a model whose AdamW training state exceeds single-GPU HBM across 8 GPUs under replicated DDP versus sharded FSDP/ZeRO-3; if replicated DDP fits within the same per-GPU HBM limit without sharding or CPU offloading, the memory-boundary explanation is falsified.

## Layer 2 — Familiar Example, Break Point & Transfer Check
- **Familiar situation:** A warehouse team splitting a 10,000-page parts catalog across 10 desks so each clerk only stores 1,000 pages and radios for the needed page on demand.
- **Where the analogy breaks:** Clerks only fetch pages occasionally, whereas FSDP gathers and scatters gigabytes on every layer and depends on asynchronous CUDA streams to hide wire latency behind matrix multiplies.
- **Boundary / counterexample:** If Tensor Parallelism is placed across slow inter-node Ethernet or if FSDP cannot overlap all-gather with compute, wire latency stalls the GPUs.
- **Transfer puzzle:** A 4-node cluster has fast 900 GB/s NVLink inside each 8-GPU node and 50 GB/s Ethernet between nodes, and an engineer splits every matrix multiply (TP=32) across all 32 GPUs. *Why does this grind training to a halt, and how should parallelism be mapped to the two wires?*
  - *Strong answer:* Explains that TP requires per-layer activation all-reduce over the slow 50 GB/s Ethernet; recommends TP=8 inside each NVLink node and FSDP/PP across nodes.
  - *Common misconception:* Claims adding more GPUs always speeds up training regardless of which interconnect carries which collective.

## Layer 3 — Technical Names & Provenance
- **Technical names:** **FSDP / ZeRO Sharding** (splitting the training notebook across GPUs and gathering one layer at a time), **All-Reduce = Reduce-Scatter + All-Gather** (splitting gradient averaging into two steps so memory stays sharded with zero extra wire bytes), **Tensor Parallelism (TP)** (splitting each layer's width across GPUs connected by the fastest local wire), **Pipeline Parallelism (PP)** (splitting layers by depth across slower wires using micro-batches to shrink idle bubbles)
- **Source:** `research/deep-surveys/sharded-parallelism-and-distributed-scaling.md` (SHA-256: `705f9d8944d5a63a…`)
- **What proof does not establish:** Zero extra asymptotic bytes assumes ring/tree collective efficiency and sufficient compute to overlap communication; tiny batch sizes still expose latency.
