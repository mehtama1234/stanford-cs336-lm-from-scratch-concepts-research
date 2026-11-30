#!/usr/bin/env python3
"""Zero-GPU deterministic verification lab for Stanford CS336."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "summary.json"


def exp_bpe_compression() -> dict:
    text = ("the quick model learns the quick token pattern and the model scales " * 30).encode("utf-8")
    seq = list(text)
    raw_len = len(seq)
    next_id = 256
    for _ in range(32):
        counts = Counter(zip(seq, seq[1:]))
        if not counts:
            break
        pair, freq = counts.most_common(1)[0]
        if freq < 2:
            break
        merged = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                merged.append(next_id)
                i += 2
            else:
                merged.append(seq[i])
                i += 1
        seq = merged
        next_id += 1
    comp_len = len(seq)
    ratio = raw_len / comp_len
    return {
        "id": "bpe_compression",
        "title": "Experiment 1: 32 BPE Merges Shrink Sequence Length",
        "limit": "information",
        "finding": f"32 greedy byte-pair merges compressed {raw_len} raw bytes to {comp_len} tokens ({ratio:.2f}x shorter sequence).",
        "chart_title": "Sequence Length (tokens) before vs after 32 BPE merges",
        "bars": [
            {"label": "Raw UTF-8 bytes", "value": raw_len, "display": f"{raw_len} tokens", "highlight": False},
            {"label": "After 32 BPE merges", "value": comp_len, "display": f"{comp_len} tokens ({ratio:.2f}x)", "highlight": True},
        ],
    }


def exp_flash_attention_memory() -> dict:
    # Compare HBM bytes written for N=4096, d=128, fp16 (2 bytes)
    n, d, bpe = 4096, 128, 2
    naive_mb = (n * n * bpe) / (1024 * 1024)
    tiled_mb = (n * d * bpe) / (1024 * 1024)
    return {
        "id": "flash_attention_hbm",
        "title": "Experiment 2: Naive O(N^2) Score Matrix vs Tiled O(Nd) Output",
        "limit": "waiting_or_movement",
        "finding": f"At sequence length N={n} (d={d}, fp16), avoiding the N x N score matrix cuts HBM writes from {naive_mb:.1f} MB to {tiled_mb:.1f} MB ({naive_mb / tiled_mb:.0f}x reduction).",
        "chart_title": "HBM Intermediate Memory (MB) at N=4096, d=128 (fp16)",
        "bars": [
            {"label": "Naive Attention (N x N matrix)", "value": round(naive_mb, 2), "display": f"{naive_mb:.1f} MB", "highlight": False},
            {"label": "Tiled Online Attention (N x d)", "value": round(tiled_mb, 2), "display": f"{tiled_mb:.1f} MB", "highlight": True},
        ],
    }


def exp_chinchilla_isoflop() -> dict:
    # Toy Chinchilla parametric loss L(N, D) = 1.69 + 406.4/N^0.34 + 410.7/D^0.28 at fixed C = 6*N*D = 1e18
    C = 1e18
    configs = [("Under-trained huge N (5e8)", 5e8), ("Balanced N (1.2e8)", 1.2e8), ("Over-trained tiny N (2e7)", 2e7)]
    bars = []
    best = None
    for label, N in configs:
        D = C / (6.0 * N)
        loss = 1.69 + 406.4 / (N ** 0.34) + 410.7 / (D ** 0.28)
        if best is None or loss < best[1]:
            best = (label, loss)
        bars.append({"label": label, "value": round(loss, 4), "display": f"L = {loss:.3f}", "highlight": False})
    for b in bars:
        if b["label"] == best[0]:
            b["highlight"] = True
    return {
        "id": "chinchilla_isoflop",
        "title": "Experiment 3: Fixed-Compute (1e18 FLOPs) Loss Across N/D Splits",
        "limit": "sample_support",
        "finding": f"Under fixed compute C=6ND=1e18, the balanced split achieves the lowest loss ({best[1]:.3f}), beating both data-starved large models and capacity-starved tiny models.",
        "chart_title": "Validation Loss along IsoFLOP Slice (lower is better)",
        "bars": bars,
    }


def main() -> int:
    results = {"experiments": [exp_bpe_compression(), exp_flash_attention_memory(), exp_chinchilla_isoflop()]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(results['experiments'])} CS336 lab results -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
