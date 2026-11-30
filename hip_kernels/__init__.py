"""Custom native GPU kernels (AMD ROCm HIP + NVIDIA CUDA NVRTC) for Pure-RNN cells."""
from .frontier_pure_hip import gendelta_hip, titans_momentum_hip
from .hip_runtime import HIPRuntime, has_native_gpu_kernels
from .kda_hip import FusedRMSNormHIP, fused_conv4_silu_hip, fused_rmsnorm_hip, kda_deltanet_hip
from .ttt_mlp_hip import ttt_mlp_hip

__all__ = [
    "HIPRuntime",
    "has_native_gpu_kernels",
    "kda_deltanet_hip",
    "gendelta_hip",
    "titans_momentum_hip",
    "ttt_mlp_hip",
    "fused_rmsnorm_hip",
    "FusedRMSNormHIP",
    "fused_conv4_silu_hip",
]
