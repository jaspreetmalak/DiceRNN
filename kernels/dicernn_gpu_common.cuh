#ifndef DICERNN_GPU_COMMON_CUH
#define DICERNN_GPU_COMMON_CUH

#include <stdint.h>
#include <math.h>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#define DICERNN_GPU_HIP 1
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define DICERNN_GPU_CUDA 1
#ifndef __shfl_xor
#define __shfl_xor(val, laneMask, width) __shfl_xor_sync(0xFFFFFFFFu, (val), (laneMask), (width))
#endif
#endif

#endif /* DICERNN_GPU_COMMON_CUH */
