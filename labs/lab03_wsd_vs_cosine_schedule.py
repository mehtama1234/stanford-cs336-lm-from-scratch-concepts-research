#!/usr/bin/env python3
"""Lab 03: Warmup-Stable-Decay (WSD) vs. Fixed-Horizon Cosine Under Unexpected Stopping Horizons."""
from __future__ import annotations

import math
import random


def _run_sgd(lrs: list[float], seed: int = 19) -> float:
    rng = random.Random(seed)
    w = 3.0
    for lr in lrs:
        # Noisy quadratic gradient: grad = (w - 0) + noise
        g = w + rng.gauss(0.0, 1.2)
        w -= lr * g
    return 0.5 * w * w


def simulate() -> dict:
    # Cosine schedule locked to T=100, forced to stop early at T=50 (under-cooled!)
    cos_100 = [0.25 * 0.5 * (1.0 + math.cos(math.pi * t / 100.0)) for t in range(100)]
    cos_early_50 = cos_100[:50]

    # WSD schedule: 30 steps steady plateau (0.25) + 20 steps linear cool-down to 0.005
    wsd_50 = [0.25] * 30 + [0.25 - (0.245 * i / 19.0) for i in range(20)]

    # Average over 40 seeds for deterministic low-variance comparison
    loss_cos_50 = sum(_run_sgd(cos_early_50, seed=s) for s in range(40)) / 40.0
    loss_wsd_50 = sum(_run_sgd(wsd_50, seed=s) for s in range(40)) / 40.0

    # Also compare extending to T=150: cosine_100 stuck at ~0 LR after 100 vs WSD branching at 130->150
    cos_ext_150 = cos_100 + [0.005] * 50
    wsd_150 = [0.25] * 130 + [0.25 - (0.245 * i / 19.0) for i in range(20)]
    loss_cos_150 = sum(_run_sgd(cos_ext_150, seed=s) for s in range(40)) / 40.0
    loss_wsd_150 = sum(_run_sgd(wsd_150, seed=s) for s in range(40)) / 40.0

    assert loss_wsd_50 < 0.65 * loss_cos_50, "WSD branching at step 50 must sharply beat under-cooled cosine_100"

    return {
        "lab_id": "lab03_wsd_vs_cosine_schedule",
        "topic": "Designing the Model Architecture & The Training Marathon: WSD Schedules, GQA, NoPE & Loss Spikes",
        "fundamental_limit": "feedback_or_delay",
        "metrics": {
            "early_stop_50_cosine100_loss": round(loss_cos_50, 4),
            "early_stop_50_wsd_branch_loss": round(loss_wsd_50, 4),
            "early_stop_loss_reduction_x": round(loss_cos_50 / max(loss_wsd_50, 1e-9), 2),
            "extended_150_cosine100_loss": round(loss_cos_150, 4),
            "extended_150_wsd_branch_loss": round(loss_wsd_150, 4),
        },
        "takeaway": (
            f"When a run stops early at step 50, a cosine schedule locked to T=100 stays under-cooled "
            f"(loss {loss_cos_50:.4f}), whereas WSD branches into a 15-step cool-down and cuts loss "
            f"{loss_cos_50/loss_wsd_50:.2f}x to {loss_wsd_50:.4f}."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
