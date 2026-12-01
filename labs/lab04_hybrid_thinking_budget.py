#!/usr/bin/env python3
"""Lab 04: Dual-Mode Reasoning (/think vs. /no_think) — Accuracy vs. Test-Time Token Budget."""
from __future__ import annotations


def simulate() -> dict:
    # 1,000 mixed production queries: 70% simple factual (solvable in 30 direct tokens), 30% hard reasoning (400 thinking tokens)
    n_simple, n_hard = 700, 300
    tok_direct = 30
    tok_think = 400

    # 1. Always /no_think: fast (30 tok/query), high accuracy on simple (96%), poor on hard (45%)
    acc_no_think = (n_simple * 0.96 + n_hard * 0.45) / (n_simple + n_hard)
    toks_no_think = (n_simple + n_hard) * tok_direct

    # 2. Always /think: high accuracy on both (96% simple, 88% hard), huge token waste (400 tok/query)
    acc_always_think = (n_simple * 0.96 + n_hard * 0.88) / (n_simple + n_hard)
    toks_always_think = (n_simple + n_hard) * tok_think

    # 3. Routed Dual-Mode (/no_think for simple, /think for hard): matches peak accuracy at <40% token cost!
    acc_dual = (n_simple * 0.96 + n_hard * 0.88) / (n_simple + n_hard)
    toks_dual = n_simple * tok_direct + n_hard * tok_think

    token_savings_pct = 100.0 * (1.0 - toks_dual / toks_always_think)
    assert acc_dual == acc_always_think and acc_dual > acc_no_think + 0.10
    assert token_savings_pct > 60.0

    return {
        "lab_id": "lab04_hybrid_thinking_budget",
        "topic": "Beyond Base Models: Dual-Mode Reasoning (/think vs. /no_think), SFT-to-RL Pipelines & Template Hygiene",
        "fundamental_limit": "incentive_or_proxy_gap",
        "metrics": {
            "always_no_think_acc_pct": round(100.0 * acc_no_think, 1),
            "always_think_acc_pct": round(100.0 * acc_always_think, 1),
            "dual_mode_acc_pct": round(100.0 * acc_dual, 1),
            "always_think_total_tokens": toks_always_think,
            "dual_mode_total_tokens": toks_dual,
            "dual_mode_token_savings_pct": round(token_savings_pct, 1),
        },
        "takeaway": (
            f"On a 70/30 simple-to-hard workload, dual-mode /think + /no_think matches always-think "
            f"accuracy ({100*acc_dual:.1f}% vs {100*acc_no_think:.1f}% direct-only) while slashing "
            f"generated tokens by {token_savings_pct:.1f}% ({toks_always_think:,} -> {toks_dual:,})."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
