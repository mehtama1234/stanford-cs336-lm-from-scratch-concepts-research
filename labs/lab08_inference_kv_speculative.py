#!/usr/bin/env python3
"""Lab 08: Inference Efficiency — Prefill vs Decode Intensity, GQA & Speculative Decoding."""
from __future__ import annotations


def simulate() -> dict:
    # From lecture_10.py: H100 ridge = 989 / 3.35 = 295.2 FLOP/byte
    ridge = 989.0 / 3.35
    # Simplified MLP intensity ~ B * T (when B*T << D, F)
    prefill_intensity = 1 * 2048  # B=1, S=2048
    decode_b1_intensity = 1 * 1   # B=1, T=1
    decode_b256_intensity = 256 * 1

    # KV cache compression: 32 query heads -> GQA with 4 KV heads
    gqa_kv_savings_x = 32 / 4

    # Speculative decoding: draft k=4 tokens with per-token acceptance alpha=0.75
    # Expected accepted tokens per verification pass (including bonus token):
    # E[accepted] = (1 - alpha^(k+1)) / (1 - alpha)
    k = 4
    alpha = 0.75
    expected_tokens_per_pass = (1.0 - alpha ** (k + 1)) / (1.0 - alpha)

    assert prefill_intensity > ridge, "Prefill must be compute-bound"
    assert decode_b1_intensity < ridge, "B=1 decode must be severely memory-bandwidth-bound"
    assert expected_tokens_per_pass > 2.5, "k=4, alpha=0.75 speculative decoding must yield >2.5 tokens/pass"

    return {
        "lab_id": "lab08_inference_kv_speculative",
        "topic": "Inference Efficiency: KV-Cache Bandwidth, GQA/MLA & Speculative Decoding",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "h100_ridge_flops_per_byte": round(ridge, 1),
            "prefill_intensity_s2048": prefill_intensity,
            "decode_b1_intensity": decode_b1_intensity,
            "decode_b256_intensity": decode_b256_intensity,
            "gqa_kv_compression_x": gqa_kv_savings_x,
            "speculative_expected_tokens_per_pass": round(expected_tokens_per_pass, 2),
        },
        "takeaway": (
            f"Single-request decode sits at ~{decode_b1_intensity} FLOP/byte (vs {ridge:.1f} H100 ridge); "
            f"GQA shrinks KV cache {gqa_kv_savings_x:.0f}x to unlock batching, and k={k} speculative decoding "
            f"(alpha={alpha}) yields {expected_tokens_per_pass:.2f} lossless tokens per target weight read."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
