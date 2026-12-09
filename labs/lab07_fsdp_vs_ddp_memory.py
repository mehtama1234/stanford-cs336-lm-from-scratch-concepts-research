#!/usr/bin/env python3
"""Lab 07: Sharded Parallelism (FSDP/ZeRO) vs Replicated DDP — Memory & Collective Volume."""
from __future__ import annotations


def simulate() -> dict:
    # 14B parameter model trained with mixed-precision AdamW on 8x 80GB H100 GPUs
    params_b = 14.0
    world_size = 8
    gpu_hbm_gb = 80.0
    # Mixed-precision AdamW static state = 16 bytes/param (2B weight + 2B grad + 4B fp32 master + 8B m,v)
    total_static_gb = params_b * 16.0  # 224 GB

    ddp_per_gpu_gb = total_static_gb
    fsdp_per_gpu_gb = total_static_gb / world_size

    # Collective communication volume per step (in multiples of parameter bytes P):
    # DDP all-reduce = 2 * P * (N-1)/N
    # FSDP reduce-scatter (P*(N-1)/N) + all-gather (P*(N-1)/N) = 2 * P * (N-1)/N
    ddp_comm_factor = 2.0 * (world_size - 1) / world_size
    fsdp_comm_factor = 2.0 * (world_size - 1) / world_size

    assert ddp_per_gpu_gb > gpu_hbm_gb, "14B AdamW state must OOM under replicated DDP on 80GB GPUs"
    assert fsdp_per_gpu_gb < gpu_hbm_gb * 0.5, "FSDP/ZeRO-3 across 8 GPUs must fit comfortably in 80GB"
    assert abs(ddp_comm_factor - fsdp_comm_factor) < 1e-9, "FSDP preserves exact all-reduce byte volume"

    return {
        "lab_id": "lab07_fsdp_vs_ddp_memory",
        "topic": "Sharded Parallelism & Distributed Scaling",
        "fundamental_limit": "boundary_constraint",
        "metrics": {
            "model_params_billions": params_b,
            "world_size_gpus": world_size,
            "ddp_static_gb_per_gpu": round(ddp_per_gpu_gb, 1),
            "fsdp_static_gb_per_gpu": round(fsdp_per_gpu_gb, 1),
            "memory_reduction_x": world_size,
            "comm_volume_ratio_fsdp_to_ddp": round(fsdp_comm_factor / ddp_comm_factor, 3),
        },
        "takeaway": (
            f"A 14B AdamW state needs {ddp_per_gpu_gb:.0f} GB per GPU under DDP (OOM on 80 GB H100), "
            f"whereas 8-way FSDP shards it to {fsdp_per_gpu_gb:.1f} GB/GPU with {fsdp_comm_factor / ddp_comm_factor:.1f}x total collective traffic."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
