#!/usr/bin/env python3
"""Lab 02: Pretraining Data Mixtures — Static Uniform Mixing vs. Late-Stage Clean Annealing."""
from __future__ import annotations

import math


def _run_curriculum(clean_schedule: list[float], steps: int = 200) -> tuple[float, float]:
    # 2-domain toy parameter w tracking clean target (+1.0) vs noisy web target (0.0)
    # under decaying learning rate lr(t) = 0.15 * (1 - 0.9 * t/steps)
    w = 0.0
    for t in range(steps):
        lr = 0.15 * (1.0 - 0.85 * (t / steps))
        p_clean = clean_schedule[t]
        # Expected gradient pulls toward clean target (+1.0) with weight p_clean and noisy target (0.0) with (1-p_clean)
        grad = p_clean * (w - 1.0) + (1.0 - p_clean) * (w - 0.0)
        w -= lr * grad
    clean_err = abs(w - 1.0)
    return w, clean_err


def simulate() -> dict:
    steps = 200
    # Same total budget of scarce clean tokens: 15% of total steps = 30 clean-token-equivalents
    # 1. Static uniform mixing: 15% clean every step
    static_sched = [0.15] * steps
    # 2. Late-stage annealing: 5% clean during first 170 steps (8.5), then 71.7% clean during final 30 steps (21.5) -> total = 30.0!
    anneal_sched = [0.05] * 170 + [21.5 / 30.0] * 30

    assert abs(sum(static_sched) - sum(anneal_sched)) < 1e-6, "Both runs must use identical total clean tokens"

    w_static, err_static = _run_curriculum(static_sched, steps)
    w_anneal, err_anneal = _run_curriculum(anneal_sched, steps)

    assert err_anneal < 0.70 * err_static, "Late-stage annealing must achieve much lower final clean-domain error"

    return {
        "lab_id": "lab02_data_mixture_annealing",
        "topic": "The Art of Data Curation: Multi-Stage Mixtures, Deduplication & Mid-Training Annealing",
        "fundamental_limit": "sample_support",
        "metrics": {
            "total_clean_budget_pct": 15.0,
            "static_final_clean_error": round(err_static, 4),
            "annealed_final_clean_error": round(err_anneal, 4),
            "error_reduction_pct": round(100.0 * (1.0 - err_anneal / err_static), 1),
        },
        "takeaway": (
            f"Using the exact same 15% total budget of scarce clean tokens, saving high-signal data "
            f"for the final 15% annealing stretch cuts final clean-domain error by "
            f"{100*(1 - err_anneal/err_static):.1f}% ({err_static:.3f} -> {err_anneal:.3f})."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
