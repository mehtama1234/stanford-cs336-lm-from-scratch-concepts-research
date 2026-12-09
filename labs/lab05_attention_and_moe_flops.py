#!/usr/bin/env python3
"""Lab 05: Attention Alternatives & MoE Routing — KV Traffic & Active FLOPs Decoupling."""
from __future__ import annotations


def simulate() -> dict:
    # 1. Sequence-length KV/score movement at N = 65536, head dim d = 128, 32 layers:
    N = 65536
    d = 128
    layers = 32
    # Dense full attention reads O(N) KV per layer per decode step -> N * d * 2 (K,V) * 2 bytes
    dense_kv_bytes_per_step = layers * N * d * 2 * 2
    # 3:1 Hybrid (24 linear/GDN layers with fixed d*d state + 8 full attention layers)
    hybrid_bytes_per_step = (24 * (d * d * 2) + 8 * (N * d * 2 * 2))
    kv_traffic_reduction_x = dense_kv_bytes_per_step / hybrid_bytes_per_step

    # 2. MoE capacity vs active FLOPs (DeepSeek-V3 style: 256 routed, 8 active + 1 shared)
    total_experts = 256 + 1
    active_experts = 8 + 1
    active_fraction = active_experts / total_experts
    capacity_leverage_x = total_experts / active_experts

    assert kv_traffic_reduction_x > 3.5, "3:1 hybrid must cut per-step attention traffic >3.5x at 64K"
    assert capacity_leverage_x > 25.0, "256-choose-8+1 MoE must yield >25x capacity per active FLOP"

    return {
        "lab_id": "lab05_attention_and_moe_flops",
        "topic": "Attention Alternatives & Mixture-of-Experts Routing",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "context_length_N": N,
            "dense_kv_mb_per_step": round(dense_kv_bytes_per_step / (1024**2), 1),
            "hybrid_3_1_mb_per_step": round(hybrid_bytes_per_step / (1024**2), 1),
            "kv_traffic_reduction_x": round(kv_traffic_reduction_x, 2),
            "moe_active_expert_pct": round(100.0 * active_fraction, 2),
            "moe_capacity_leverage_x": round(capacity_leverage_x, 2),
        },
        "takeaway": (
            f"At N={N}, a 3:1 gated-hybrid cuts per-step attention state traffic {kv_traffic_reduction_x:.2f}x, "
            f"while 256-routed/8-active+1-shared MoE delivers {capacity_leverage_x:.1f}x parameter capacity per active FLOP."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
