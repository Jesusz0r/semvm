"""Tests for hardware auto-detection and relative Beyond-RAM budget planning."""

from __future__ import annotations

from semvm.hardware import (
    ExecutionTier,
    HostHardware,
    ModelFootprint,
    detect_host_hardware,
    plan_beyond_ram,
)


def _mock_hw(ram_gb: float) -> HostHardware:
    ram = int(ram_gb * 1e9)
    return HostHardware(
        device_name=f"Apple Silicon {ram_gb:.0f}GB",
        cpu_brand="Apple Silicon",
        cpu_cores=16,
        total_ram_bytes=ram,
        metal_working_set_bytes=int(ram * 0.78),
        max_buffer_bytes=int(ram * 0.55),
    )


def _mock_moe(total_gb: float, spine_gb: float, num_layers: int, num_experts: int) -> ModelFootprint:
    tot = int(total_gb * 1e9)
    sp = int(spine_gb * 1e9)
    return ModelFootprint(
        model_path="/tmp/mock",
        model_type="qwen3_5_moe",
        is_moe=True,
        num_layers=num_layers,
        hidden_size=2048,
        vocab_size=248320,
        num_experts=num_experts,
        top_k=8,
        moe_intermediate_size=512,
        base_bits=4,
        group_size=64,
        total_weight_bytes=tot,
        expert_weight_bytes=tot - sp,
        spine_weight_bytes=sp,
    )


def test_detect_real_host_hardware():
    hw = detect_host_hardware()
    assert hw.total_ram_bytes > 0
    assert hw.metal_working_set_bytes > 0
    assert hw.cpu_cores >= 1


def test_relative_planner_scales_identically_from_24gb_to_128gb():
    hw_24 = _mock_hw(24.0)
    hw_128 = _mock_hw(128.0)

    # 35B MoE (20.4 GB) on 24 GB Mac exceeds safe Metal budget -> Dual-Tier ActRHT Mixed-Precision!
    fp_35b = _mock_moe(20.4, 2.3, 40, 256)
    p24_35b = plan_beyond_ram(hw_24, fp_35b)
    assert p24_35b.tier == ExecutionTier.DUAL_TIER_MIXED_PRECISION
    assert p24_35b.estimated_resident_bytes <= p24_35b.safe_budget_bytes + 50_000_000

    # Same 35B MoE on 128 GB Mac fits easily -> RESIDENT_FULL!
    p128_35b = plan_beyond_ram(hw_128, fp_35b)
    assert p128_35b.tier == ExecutionTier.RESIDENT_FULL

    # 235B MoE (~125 GB) on 128 GB Mac -> Dual-Tier ActRHT or HyperSlab!
    fp_235b = _mock_moe(125.0, 12.0, 94, 128)
    p128_235b = plan_beyond_ram(hw_128, fp_235b)
    assert p128_235b.tier in (
        ExecutionTier.DUAL_TIER_MIXED_PRECISION,
        ExecutionTier.HYPERSLAB_NVME_STREAMING,
    )

    # Extreme beyond-RAM: 70B (40 GB) on 24 GB Mac OR 400B (220 GB) on 128 GB Mac -> HYPERSLAB_NVME_STREAMING!
    fp_70b = _mock_moe(40.0, 4.0, 64, 128)
    p24_70b = plan_beyond_ram(hw_24, fp_70b)
    assert p24_70b.tier == ExecutionTier.HYPERSLAB_NVME_STREAMING
    assert p24_70b.enable_lookahead_prefetch is True
    assert 0 < p24_70b.resident_expert_slots_per_layer < 128

    fp_400b = _mock_moe(220.0, 18.0, 96, 128)
    p128_400b = plan_beyond_ram(hw_128, fp_400b)
    assert p128_400b.tier == ExecutionTier.HYPERSLAB_NVME_STREAMING
    assert p128_400b.enable_lookahead_prefetch is True
