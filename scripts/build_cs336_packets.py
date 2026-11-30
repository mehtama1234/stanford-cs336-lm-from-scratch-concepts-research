#!/usr/bin/env python3
"""Build, validate, render, audit, and index 6 source-pinned Why-Ladder + MML packets for Stanford CS336."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "analysis" / "why-ladder"


def sha256_file(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


PACKETS = [
    {
        "slug": "bpe-tokenization-compression",
        "title": "Byte-Pair Encoding (BPE) & Sequence Length vs. Vocabulary Tradeoff",
        "source": "raw-material/lecture_01.py",
        "why_ladder": {
            "what_changed": "Merge the most frequent adjacent byte pairs iteratively into a fixed subword vocabulary (BPE) instead of modeling raw bytes or fixed whole-word dictionaries.",
            "why_it_helps": "Packing frequent substrings into single tokens shortens sequence length (shrinking quadratic attention cost) while falling back to raw bytes avoids unknown-word out-of-vocabulary failures.",
            "why_that_matters": "Balances the information representation granularity against the waiting_or_movement quadratic sequence-length cost of self-attention.",
            "fundamental_limit": "information",
            "simple_picture": "Assigning one short symbol to common phrases like 'the' or 'ing' lets you fit a whole page on one index card while still spelling rare names letter by letter.",
            "disproof_test": "If raw UTF-8 byte sequences trained and ran at the same wall-clock cost and accuracy as BPE subwords on equal compute, subword compression would add no value."
        },
        "mml": {
            "question_and_purpose": "Why do language models chop text into medium-sized pieces instead of reading one letter or one whole word at a time?",
            "everyday_words": ["piece", "short", "rare", "table", "cost"],
            "layer_1_plain_answer": "Reading one letter at a time makes every sentence very long, driving up computing cost. Reading whole words needs a giant word table and breaks on rare spellings. Grouping common letter pairs into medium pieces keeps sentences short while still spelling any rare word from smaller pieces.",
            "answer_changing_condition": "If a model uses byte-level compression layers that dynamically pool letters inside the network, fixed pre-chopped pieces become less necessary.",
            "familiar_situation": "Court stenographers type common syllables with single chord keys to keep up with speech while spelling unusual names letter by letter.",
            "what_analogy_does_not_preserve": "Human stenographers understand word boundaries and meaning, whereas frequency-based pair merging can split numbers or foreign scripts awkwardly.",
            "transfer": {
                "unfamiliar_puzzle": "A DNA model tries reading raw single base letters over 100,000-letter strands and runs out of memory, yet whole-gene tables fail on mutated genes. What representation balances both?",
                "same_mechanism_note": "Frequency-merged sub-sequence tokens shorten strand length for attention while preserving exact fallback to single base letters on unseen mutations."
            },
            "rubric": {
                "strong": "Recommends sub-sequence pair merging (BPE-style) to cut sequence length while guaranteeing zero unknown tokens on mutations via base-letter fallback.",
                "partial": "Suggests fixed 6-letter chunks, missing that fixed non-adaptive chunks misalign across shifted mutations.",
                "misconception": "Assumes expanding the vocabulary to millions of whole genes solves rare mutations without blowing up the output table."
            },
            "precise_terms": [
                {"term": "Byte-Pair Encoding (BPE)", "plain_meaning": "Repeatedly merging the most common neighboring byte pairs into one medium-sized piece."},
                {"term": "Compression Ratio (Bytes/Token)", "plain_meaning": "How many raw characters each piece packs to shorten the sentence."}
            ],
            "evidence": {
                "source_spans": ["raw-material/lecture_01.py (overview, tokenization, BPE algorithm and compression tradeoffs)"],
                "evidence_boundaries": "Lecture 1 covers byte/character/word/BPE tradeoffs and implementation from scratch; optimal vocabulary size depends on language script and model scale.",
                "verification_script": "none"
            }
        }
    },
    {
        "slug": "arithmetic-intensity-resource-accounting",
        "title": "Resource Accounting: FLOPs, Memory Footprint & Arithmetic Intensity",
        "source": "raw-material/lecture_02.py",
        "why_ladder": {
            "what_changed": "Account explicitly for every tensor's parameter/gradient/optimizer memory bytes and matrix-multiply FLOPs per byte moved (arithmetic intensity) before tuning code.",
            "why_it_helps": "Comparing an operation's FLOPs-per-byte against the GPU's compute-to-bandwidth ridge point immediately reveals whether runtime is limited by math units or waiting on HBM memory transfers.",
            "why_that_matters": "Exposes the waiting_or_movement bottleneck where fast GPU tensor cores sit idle waiting for bytes from off-chip memory.",
            "fundamental_limit": "waiting_or_movement",
            "simple_picture": "A fast chef who can chop 100 carrots a minute still sits idle if the pantry runner only brings one carrot every ten seconds.",
            "disproof_test": "If doubling GPU math speed (TFLOPs) doubled wall-clock speed on low-arithmetic-intensity elementwise or batch-1 ops without raising memory bandwidth, memory movement would not be the bound."
        },
        "mml": {
            "question_and_purpose": "Why can a super-fast graphics chip run ten times slower than its advertised math speed on simple neural network layers?",
            "everyday_words": ["math", "fetch", "wait", "chip", "speed"],
            "layer_1_plain_answer": "Every calculation needs numbers fetched from main chip memory before math units can run. Big matrix multiplies reuse each fetched number many times, keeping the chip busy. Simple step-by-step operations do tiny math per fetch, so the chip spends most of its time waiting on memory instead of running at peak speed.",
            "answer_changing_condition": "When batch size is large enough that each fetched weight is reused hundreds of times, math speed replaces memory fetching as the limit.",
            "familiar_situation": "A bricklayer lays bricks quickly when a full pallet sits beside the wall, but stalls whenever a helper carries only one brick across the yard per trip.",
            "what_analogy_does_not_preserve": "Physical pallets have one storage tier, whereas GPUs have multi-level caches (HBM, L2, SRAM) with sharply different sizes and bandwidths.",
            "transfer": {
                "unfamiliar_puzzle": "An engineer upgrades to a GPU with 2x higher peak math throughput but the same memory bandwidth; their activation-function loop shows 0% speedup while large matrix layers speed up 1.9x. Why?",
                "same_mechanism_note": "Elementwise activations have tiny arithmetic intensity (few FLOPs per byte moved) and remain memory-bandwidth bound, whereas large matrix multiplies reuse data enough to be compute bound."
            },
            "rubric": {
                "strong": "Computes or explains the FLOPs-per-byte contrast: elementwise ops are bound by memory bandwidth while large matrix multiplies cross the ridge point into compute bound.",
                "partial": "Notes that activations are memory bound without explaining data reuse or the compute-to-bandwidth ratio.",
                "misconception": "Blames Python overhead alone and assumes rewriting the elementwise loop in C++ will unlock 2x speedup."
            },
            "precise_terms": [
                {"term": "Arithmetic Intensity (FLOPs/Byte)", "plain_meaning": "How much math the chip does for every byte fetched from memory."},
                {"term": "Compute-Bound vs. Memory-Bound", "plain_meaning": "Whether runtime is limited by math speed or by waiting for bytes to arrive."}
            ],
            "evidence": {
                "source_spans": ["raw-material/lecture_02.py (tensors_memory, tensor_operations_flops, arithmetic_intensity)"],
                "evidence_boundaries": "Lecture 2 derives exact FLOPs (6*N*D training rule) and AdamW memory bytes; real hardware utilization also depends on kernel launch latency and occupancy.",
                "verification_script": "none"
            }
        }
    },
    {
        "slug": "triton-kernel-fusion-sram-tiling",
        "title": "Kernel Fusion & Triton SRAM Tiling (FlashAttention Pattern)",
        "source": "raw-material/lecture_06.py",
        "why_ladder": {
            "what_changed": "Fuse sequential elementwise and attention operations into a single tiled Triton kernel that keeps intermediate tiles inside fast on-chip SRAM instead of writing full matrices back to slow HBM.",
            "why_it_helps": "Eliminating intermediate HBM round-trips cuts total off-chip bytes transferred by an order of magnitude while performing the exact same arithmetic.",
            "why_that_matters": "Directly removes the waiting_or_movement off-chip memory traffic wall on GPU kernels like GeLU, Softmax, and Attention.",
            "fundamental_limit": "waiting_or_movement",
            "simple_picture": "Finishing three cooking steps on one cutting board beats walking ingredients back and forth to the basement freezer after every single chop.",
            "disproof_test": "If an unfused sequence of PyTorch ops writing intermediate tensors to HBM matched a fused SRAM-tiled Triton kernel on identical math and memory bandwidth, eliminating HBM round-trips would not explain the speedup."
        },
        "mml": {
            "question_and_purpose": "How can doing the exact same math in one combined chip routine run several times faster than running each step separately?",
            "everyday_words": ["trip", "desk", "shelf", "step", "fast"],
            "layer_1_plain_answer": "Running each math step separately forces the chip to save unfinished results back to a slow far shelf and fetch them again for the next step. Combining steps keeps small blocks right on the fast local desk until all steps finish. Cutting those slow shelf trips makes the exact same math run much fast and saves space.",
            "answer_changing_condition": "If a block is too big to fit on the fast local desk, spilling back to the slow shelf erases the speedup.",
            "familiar_situation": "A baker measures, mixes, and shapes one batch on the kitchen counter instead of carrying the bowl back to the pantry after adding each ingredient.",
            "what_analogy_does_not_preserve": "Kitchen work happens sequentially by one baker, whereas GPU kernels tile blocks across thousands of parallel threads that must avoid bank conflicts and synchronization stalls.",
            "transfer": {
                "unfamiliar_puzzle": "A team implements layer norm followed by dropout and residual add as three separate PyTorch calls, and profiling shows 80% time spent in memory waits. How does writing one fused kernel fix it without changing a single math equation?",
                "same_mechanism_note": "Fusing the three ops loads each vector from HBM once into SRAM, runs all three operations on-chip, and writes the final output once, cutting HBM traffic roughly 3x."
            },
            "rubric": {
                "strong": "Explains that separate calls trigger repeated HBM reads/writes of intermediate tensors, while a fused kernel keeps tiles in SRAM to cut off-chip memory traffic.",
                "partial": "Says kernel fusion reduces Python launch overhead, missing the dominant savings from eliminating intermediate HBM memory transfers.",
                "misconception": "Assumes fused kernels achieve speedup by approximating or skipping arithmetic operations."
            },
            "precise_terms": [
                {"term": "Kernel Fusion & SRAM Tiling", "plain_meaning": "Combining multiple steps on small blocks kept on the fast local chip desk to avoid slow shelf trips."},
                {"term": "HBM Round-Trip Traffic", "plain_meaning": "Writing intermediate results out to slow main GPU memory only to read them right back."}
            ],
            "evidence": {
                "source_spans": ["raw-material/lecture_06.py (benchmarking_and_profiling, naive_vs_builtin_vs_compiled_gelu, triton_gelu_kernel)"],
                "evidence_boundaries": "Lecture 6 benchmarks naive vs. compiled vs. Triton GeLU and GPU memory hierarchy; optimal tile sizes depend on GPU SRAM capacity and register pressure.",
                "verification_script": "none"
            }
        }
    },
    {
        "slug": "distributed-parallelism-communication-wall",
        "title": "Multi-GPU Parallelism: Data/Tensor Sharding & Collective Communication",
        "source": "raw-material/lecture_07.py",
        "why_ladder": {
            "what_changed": "Orchestrate multi-GPU training across Data, ZeRO/FSDP, Tensor, and Pipeline parallelism using bandwidth-matched collectives (all_reduce, reduce_scatter, all_gather) overlapped with compute.",
            "why_it_helps": "Sharding optimizer states and weights fits giant models across devices, while overlapping collective communication with matrix compute hides interconnect transfer latency.",
            "why_that_matters": "Confronts the waiting_or_movement interconnect wall ('compute is far from data') when scaling beyond a single GPU's memory and FLOPs.",
            "fundamental_limit": "waiting_or_movement",
            "simple_picture": "Splitting a huge puzzle across eight tables speeds up assembly only if workers spend more time snapping pieces together than walking pieces back and forth between tables.",
            "disproof_test": "If placing tensor-parallel splits across slow inter-node links scaled linearly with GPU count without communication stalls, interconnect bandwidth would not bound parallelism strategy."
        },
        "mml": {
            "question_and_purpose": "Why does adding twice as many graphics chips rarely make training twice as fast unless you split the work carefully?",
            "everyday_words": ["split", "link", "send", "wait", "overlap"],
            "layer_1_plain_answer": "Splitting one giant model across many chips forces them to send partial answers over links between chips. Slow links make fast chips sit and wait. Good parallel designs place heavy chatter on fast local links, split memory across chips, and overlap sending old results while computing new ones.",
            "answer_changing_condition": "If each chip trains on huge independent batches with very rare syncing, link speed matters far less and scaling stays nearly linear.",
            "familiar_situation": "Eight painters finish a house fast when each paints one whole room, but slow down if all eight share one paint bucket across the yard.",
            "what_analogy_does_not_preserve": "Painters work independently until done, whereas synchronous gradient steps require exact mathematical collective reductions (all-reduce / reduce-scatter) every iteration.",
            "transfer": {
                "unfamiliar_puzzle": "An engineer puts Tensor Parallelism across two separate servers connected by slow Ethernet instead of inside one NVLink server, and training slows down 4x. Why?",
                "same_mechanism_note": "Tensor Parallelism requires high-frequency all-reduce synchronization inside every transformer layer; running it across slow inter-node links makes communication wait dominate layer compute."
            },
            "rubric": {
                "strong": "Identifies that Tensor Parallelism requires per-layer all-reduce traffic that saturates slow inter-node links, and prescribes keeping TP intra-node (NVLink) while using DP/Pipeline across nodes.",
                "partial": "Notes Ethernet is slower than NVLink, without distinguishing why Tensor Parallelism is far more communication-heavy per layer than Data or Pipeline Parallelism.",
                "misconception": "Assumes increasing the number of Ethernet-linked GPUs will eventually amortize Tensor Parallel synchronization cost."
            },
            "precise_terms": [
                {"term": "Collective Operations (All-Reduce / Reduce-Scatter)", "plain_meaning": "Structured group syncing rules for combining and sharing partial numbers across chips."},
                {"term": "Compute-Communication Overlap", "plain_meaning": "Hiding link send time by transferring finished chunks while math units compute the next chunk."}
            ],
            "evidence": {
                "source_spans": ["raw-material/lecture_07.py (collective_operations, all_reduce, reduce_scatter, data_parallelism, tensor_parallelism: 'compute is far from data')"],
                "evidence_boundaries": "Lecture 7 benchmarks torch.distributed collectives and DP/TP tradeoffs; exact scaling efficiency depends on cluster topology (NVLink vs. InfiniBand).",
                "verification_script": "none"
            }
        }
    },
    {
        "slug": "inference-kv-cache-speculative-decoding",
        "title": "Autoregressive Inference: KV-Cache Memory Wall & Speculative Sampling",
        "source": "raw-material/lecture_10.py",
        "why_ladder": {
            "what_changed": "Separate compute-bound prefill from memory-bound autoregressive decode, shrink KV-cache footprint (GQA/MLA/quantization), and verify multi-token drafts in parallel via Speculative Sampling.",
            "why_it_helps": "Single-token decoding reads the entire model weights and KV cache from HBM per generated token (low arithmetic intensity); verifying K draft tokens in one parallel forward pass raises arithmetic intensity and amortizes weight reads with exact target distribution.",
            "why_that_matters": "Removes the waiting_or_movement HBM-bandwidth wall that caps single-stream decoding tokens per second.",
            "fundamental_limit": "waiting_or_movement",
            "simple_picture": "Having a fast junior editor draft five next words so the senior editor checks all five in one glance beats making the senior editor reread the entire encyclopedia for every single word.",
            "disproof_test": "If autoregressive decoding were compute-bound at batch size 1, verifying K draft tokens in parallel would cost K times more wall-clock time and yield zero speculative speedup."
        },
        "mml": {
            "question_and_purpose": "Why does generating a reply one word at a time crawl compared to reading the whole prompt, and how does drafting ahead speed it up without changing quality?",
            "everyday_words": ["read", "word", "draft", "check", "memory"],
            "layer_1_plain_answer": "Reading a prompt processes all words together, keeping chip math units busy. Generating one word at a time forces the chip to read every weight and saved memory note for just one word. A tiny fast model can draft several next words ahead, and the big model checks the whole draft in one read. Accepted drafts save full reads while keeping the exact same answer.",
            "answer_changing_condition": "If the big model rejects most drafts from the tiny model, extra drafting wastes time instead of saving memory reads.",
            "familiar_situation": "A busy doctor signs five pre-drafted standard prescriptions in one visit instead of walking back to the file cabinet five separate times.",
            "what_analogy_does_not_preserve": "A doctor uses judgment to approve drafts, whereas speculative sampling uses an exact mathematical rejection test that preserves the target model's exact probability distribution.",
            "transfer": {
                "unfamiliar_puzzle": "A serving team shrinks a 70B model's weights from 16-bit to 4-bit and adds a 1B draft model for batch-1 chat; latency drops nearly 4x with identical output quality. Why did both changes help?",
                "same_mechanism_note": "Batch-1 decode is strictly HBM-bandwidth bound: 4-bit weights cut bytes read per step ~4x, and speculative verification checks multiple tokens per weight read without altering the exact output distribution."
            },
            "rubric": {
                "strong": "Identifies batch-1 decode as memory-bandwidth bound and explains how 4-bit weights shrink per-step HBM reads while speculative sampling amortizes reads across multiple verified draft tokens.",
                "partial": "Says 4-bit and drafting are faster, without explaining the low arithmetic intensity of batch-1 decode or exact speculative verification.",
                "misconception": "Assumes speculative decoding is a lossy shortcut that approximates the large model's answers."
            },
            "precise_terms": [
                {"term": "KV Cache & Decode Memory Wall", "plain_meaning": "Saved memory notes from prior words that must be read alongside all weights for every single generated word."},
                {"term": "Speculative Sampling", "plain_meaning": "Using a small fast model to draft several words and checking them in one parallel pass of the big model."}
            ],
            "evidence": {
                "source_spans": ["raw-material/lecture_10.py (arithmetic_intensity_of_inference, reduce_kv_cache_size, quantization, speculative_sampling)"],
                "evidence_boundaries": "Lecture 10 derives exact prefill vs. decode arithmetic intensity on Llama-2-13B; speculative speedup depends on draft acceptance rate and batch size.",
                "verification_script": "none"
            }
        }
    },
    {
        "slug": "pretraining-data-filtering-deduplication",
        "title": "Pretraining Data Filtering, MinHash/LSH Deduplication & Mixing",
        "source": "raw-material/lecture_14.py",
        "why_ladder": {
            "what_changed": "Transform raw web crawls through quality filtering, exact and fuzzy MinHash + Locality-Sensitive Hashing (LSH) deduplication, and intentional domain mixing before pretraining.",
            "why_it_helps": "Removing duplicate boilerplate and low-signal crawl spam prevents the model from memorizing repeated junk and concentrates gradient updates on diverse high-information tokens.",
            "why_that_matters": "Improves effective sample_support per training FLOP by preventing redundant copies from wasting compute and inflating memorization.",
            "fundamental_limit": "sample_support",
            "simple_picture": "Studying 100 distinct textbooks teaches far more than reading the same photocopied pamphlet 100 times with slightly different headers.",
            "disproof_test": "If training on raw unfiltered, heavily duplicated Common Crawl matched filtered and LSH-deduplicated corpora at equal token count and FLOPs, deduplication and filtering would add no lift."
        },
        "mml": {
            "question_and_purpose": "Why can throwing away half of a giant web dataset actually produce a stronger language model on the same training budget?",
            "everyday_words": ["copies", "junk", "clean", "unique", "budget"],
            "layer_1_plain_answer": "Raw web crawls are packed with repeated boilerplate, ads, and near-exact copies. Training on repeated junk wastes your compute budget memorizing the same page over and over. Fast fingerprint hashes spot and strip near-copies across billions of pages. Spending the same budget on clean, unique text teaches far more per token.",
            "answer_changing_condition": "If an overly harsh filter strips out rare valid code, math, or minority dialects, cutting data shrinks coverage and hurts generalization.",
            "familiar_situation": "A student preparing for an exam removes fifty duplicate practice sheets so every hour of study covers a fresh topic.",
            "what_analogy_does_not_preserve": "A student can spot duplicate pages by eye, whereas trillion-token web crawls require probabilistic MinHash/LSH buckets to find near-duplicates without O(N^2) pairwise checks.",
            "transfer": {
                "unfamiliar_puzzle": "A company trains a code model on 200B raw scraped tokens containing thousands of forked copies of the same template repo; training loss drops fast, yet held-out coding accuracy stalls. What pipeline step is missing?",
                "same_mechanism_note": "Near-duplicate forks inflate apparent dataset size while starving unique sample support; exact + MinHash/LSH fuzzy deduplication removes redundant forks so compute goes to distinct code patterns."
            },
            "rubric": {
                "strong": "Diagnoses near-duplicate memorization from forked repos and prescribes exact plus MinHash/LSH fuzzy deduplication and balanced domain mixing.",
                "partial": "Suggests removing exact duplicate files, missing that lightly edited forks require fuzzy MinHash/LSH deduplication.",
                "misconception": "Assumes low training loss proves the 200B raw corpus is teaching broad coding skill."
            },
            "precise_terms": [
                {"term": "MinHash & Locality-Sensitive Hashing (LSH)", "plain_meaning": "Fast fingerprint hashes that bucket near-identical pages together without comparing every pair."},
                {"term": "Data Filtering & Mixing", "plain_meaning": "Removing crawl junk and balancing domain shares so each training token carries fresh signal."}
            ],
            "evidence": {
                "source_spans": ["raw-material/lecture_14.py (transformation, filtering, exact_deduplication, jaccard_minhash, locality_sensitive_hashing, data_mixing)"],
                "evidence_boundaries": "Lecture 14 derives MinHash/LSH collision probabilities and data-pipeline stages; aggressive classifier filtering can introduce subtle topical or demographic biases.",
                "verification_script": "none"
            }
        }
    },
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in PACKETS:
        slug = spec["slug"]
        pkt = {
            "id": f"course_concept:{slug}",
            "title": spec["title"],
            "kind": "course_concept",
            "provenance": {
                "source": spec["source"],
                "sha256": sha256_file(spec["source"]),
                "inspection_scope": "selected_sections_read",
            },
            "review_status": "draft_awaiting_meaning_review",
            "claims_allowed": False,
            "why_ladder": spec["why_ladder"],
            "mml": spec["mml"],
        }
        (OUT_DIR / f"{slug}.json").write_text(json.dumps(pkt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    subprocess.run(["python3", "scripts/why_ladder.py", "validate-all", "analysis/why-ladder"], cwd=ROOT, check=True)
    for spec in PACKETS:
        slug = spec["slug"]
        subprocess.run(["python3", "scripts/why_ladder.py", "render", f"analysis/why-ladder/{slug}.json", "--out", f"analysis/why-ladder/{slug}.md"], cwd=ROOT, check=True)
    subprocess.run(["python3", "scripts/why_ladder.py", "audit", "analysis/why-ladder"], cwd=ROOT, check=True)
    subprocess.run(["python3", "scripts/why_ladder.py", "index", "analysis/why-ladder"], cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
