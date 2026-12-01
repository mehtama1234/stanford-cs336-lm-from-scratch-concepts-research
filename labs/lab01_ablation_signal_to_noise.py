#!/usr/bin/env python3
"""Lab 01: Proxy Ablation Signal-to-Noise — Chance-Level MCQ vs. Continuous Cross-Entropy Loss."""
from __future__ import annotations

import math


def simulate() -> dict:
    # Detecting a real 2% relative improvement across N=500 held-out items:
    # 1. Discrete 4-choice MCQ sitting near chance: p0 = 0.25 -> p1 = 0.27 (delta = 0.02)
    #    SE(p1 - p0) = sqrt(p0(1-p0)/N + p1(1-p1)/N)
    N = 500
    p0, p1 = 0.25, 0.27
    se_mcq = math.sqrt(p0 * (1.0 - p0) / N + p1 * (1.0 - p1) / N)
    z_mcq = (p1 - p0) / se_mcq

    # 2. Continuous held-out cross-entropy loss across N=500 passages (paired delta = 0.04 nats, std_diff = 0.12)
    delta_loss = 0.04
    se_loss = 0.12 / math.sqrt(N)
    z_loss = delta_loss / se_loss

    snr_gain = z_loss / z_mcq
    assert z_mcq < 1.5, "Chance-level MCQ must fail statistical significance (z < 1.5)"
    assert z_loss > 5.0 and snr_gain > 5.0, "Continuous log-loss must cleanly detect the gain (z > 5)"

    return {
        "lab_id": "lab01_ablation_signal_to_noise",
        "topic": "Every Big Model Starts with a Small Ablation: Signal-to-Noise & Training Compass",
        "fundamental_limit": "sample_support",
        "metrics": {
            "sample_count_N": N,
            "mcq_chance_z_stat": round(z_mcq, 3),
            "continuous_logloss_z_stat": round(z_loss, 2),
            "signal_to_noise_gain_x": round(snr_gain, 2),
        },
        "takeaway": (
            f"At N={N} items, a real 2% gain on a chance-level quiz yields an invisible z={z_mcq:.2f} "
            f"(<1.96), whereas continuous paired held-out log-loss detects it cleanly at z={z_loss:.2f} "
            f"({snr_gain:.1f}x higher signal-to-noise)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
