#!/usr/bin/env python3
"""Lab 06: GPU Roofline & FlashAttention Tiling — HBM Traffic vs Compute Ridge Point."""
from __future__ import annotations


def simulate() -> dict:
    # H100 specs from lecture_10.py & lecture_06.py
    h100_tflops = 989.0
    h100_hbm_tb_s = 3.35
    ridge_point = h100_tflops / h100_hbm_tb_s  # ~295.2 FLOPs/byte

    # Single attention head at N = 8192, d = 128, bf16 (2 bytes)
    N, d = 8192, 128
    # Attention FLOPs: 2 * N^2 * d (QK^T) + 2 * N^2 * d (PV) = 4 * N^2 * d
    attn_flops = 4 * N * N * d

    # Naive attention materializes S (N x N) and P (N x N) in HBM:
    # Read Q,K,V (3*N*d*2), write+read S (2*N^2*2), write+read P (2*N^2*2), write O (N*d*2)
    naive_hbm_bytes = (4 * N * d + 4 * N * N) * 2
    naive_intensity = attn_flops / naive_hbm_bytes

    # FlashAttention tiles Q,K,V in SRAM (block size Bc=64, Br=64) -> never writes N^2 to HBM:
    # Reads Q,K,V once (or small pass) and writes O: ~ 4 * N * d * 2 bytes (plus tiny m,l stats)
    flash_hbm_bytes = (4 * N * d + 2 * N) * 2
    flash_intensity = attn_flops / flash_hbm_bytes
    hbm_reduction_x = naive_hbm_bytes / flash_hbm_bytes

    assert naive_intensity < ridge_point, "Naive attention must be memory-bound below H100 ridge point"
    assert flash_intensity > ridge_point, "Tiled FlashAttention must cross above H100 ridge point"
    assert hbm_reduction_x > 50.0, "FlashAttention must cut HBM traffic >50x at N=8192, d=128"

    return {
        "lab_id": "lab06_roofline_and_flash_tiling",
        "topic": "GPU Memory Hierarchy, Arithmetic Intensity & FlashAttention Tiling",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "h100_ridge_flops_per_byte": round(ridge_point, 1),
            "naive_attn_intensity": round(naive_intensity, 1),
            "flash_attn_intensity": round(flash_intensity, 1),
            "naive_hbm_mb": round(naive_hbm_bytes / (1024**2), 1),
            "flash_hbm_mb": round(flash_hbm_bytes / (1024**2), 1),
            "hbm_traffic_reduction_x": round(hbm_reduction_x, 1),
        },
        "takeaway": (
            f"At N={N}, naive attention stalls at {naive_intensity:.1f} FLOP/byte (below H100's {ridge_point:.1f} ridge), "
            f"while SRAM tiling cuts HBM traffic {hbm_reduction_x:.1f}x and lifts intensity to {flash_intensity:.1f} FLOP/byte."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
