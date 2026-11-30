"""
Zero-copy Dual-Backend GPU Kernel Runtime & JIT Compiler Bridge (AMD ROCm HIP + NVIDIA CUDA).

Compiles our custom C++ recurrent GPU kernels directly to native GPU machine code in-memory
(with disk cache) and launches them zero-copy onto PyTorch's active GPU stream:
  - AMD ROCm (Windows & Linux): `hiprtc` -> HSACO + `amdhip64` (`hipModuleLaunchKernel`)
  - NVIDIA CUDA (Google Colab A100/L4/T4, Linux & Windows): `nvrtc` -> PTX + `libcuda` (`cuLaunchKernel`)
    with automatic `__shfl_xor` -> `__shfl_xor_sync` mapping and extended dynamic shared memory
    (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) for >48 KiB kernels.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import torch


# ---------------------------------------------------------------------------
# Library Discovery Helpers (AMD ROCm + NVIDIA CUDA)
# ---------------------------------------------------------------------------

def _find_rocm_lib(pattern: str, unix_names: list[str]) -> str:
    """Locate a ROCm shared library inside active site-packages or system paths."""
    site_pkgs = Path(torch.__file__).resolve().parent.parent
    for sub in ("_rocm_sdk_core/bin", "_rocm_sdk_core/lib", "rocm/lib"):
        candidates = glob.glob(str(site_pkgs / sub / pattern))
        candidates = [c for c in candidates if "builtins" not in Path(c).name.lower()]
        if candidates:
            return sorted(candidates)[-1]
    if sys.platform != "win32":
        for d in ("/opt/rocm/lib", "/opt/rocm/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
            candidates = glob.glob(os.path.join(d, pattern))
            candidates = [c for c in candidates if "builtins" not in Path(c).name.lower()]
            if candidates:
                return sorted(candidates)[-1]
        for name in unix_names:
            found = ctypes.util.find_library(name)
            if found:
                return found
    raise FileNotFoundError(f"Could not locate ROCm library matching {pattern} under {site_pkgs}")


def _preload_nvrtc_builtins(lib_dir: Path) -> None:
    """Preload libnvrtc-builtins with RTLD_GLOBAL on Linux so nvrtcCompileProgram always resolves it."""
    if sys.platform == "win32":
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(lib_dir))
        return
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    for b in sorted(glob.glob(str(lib_dir / "libnvrtc-builtins*.so*")), reverse=True):
        try:
            ctypes.CDLL(b, mode=rtld_global)
            return
        except OSError:
            pass


def _find_nvrtc_lib() -> str:
    """Locate NVIDIA NVRTC library (PyTorch wheel `nvidia/cuda_nvrtc`, system CUDA, or loader)."""
    site_pkgs = Path(torch.__file__).resolve().parent.parent
    if sys.platform == "win32":
        search_globs = [
            str(site_pkgs / "nvidia" / "cuda_nvrtc" / "bin" / "nvrtc64_*.dll"),
            str(Path(torch.__file__).resolve().parent / "lib" / "nvrtc64_*.dll"),
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\*\bin\nvrtc64_*.dll",
        ]
        for pat in search_globs:
            cands = [c for c in glob.glob(pat) if "builtins" not in Path(c).name.lower()]
            if cands:
                chosen = sorted(cands)[-1]
                _preload_nvrtc_builtins(Path(chosen).parent)
                return chosen
        raise FileNotFoundError("Could not locate NVIDIA nvrtc64_*.dll")

    # Linux / Google Colab search order
    search_dirs = [
        site_pkgs / "nvidia" / "cuda_nvrtc" / "lib",
        Path(torch.__file__).resolve().parent / "lib",
        Path("/usr/local/cuda/lib64"),
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib64"),
    ]
    for cuda_dir in sorted(glob.glob("/usr/local/cuda-*"), reverse=True):
        search_dirs.append(Path(cuda_dir) / "lib64")

    for d in search_dirs:
        if not d.exists():
            continue
        cands = [
            c for c in glob.glob(str(d / "libnvrtc.so*"))
            if "builtins" not in Path(c).name.lower()
        ]
        if cands:
            # Prefer versioned .so.12 / .so.11 over bare symlink or pick longest/newest match cleanly
            cands.sort(key=lambda p: (len(Path(p).name), p))
            chosen = cands[0]
            _preload_nvrtc_builtins(Path(chosen).parent)
            return chosen

    for name in ("libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"):
        try:
            ctypes.CDLL(name)
            return name
        except OSError:
            pass
    found = ctypes.util.find_library("nvrtc")
    if found:
        return found
    raise FileNotFoundError("Could not locate NVIDIA libnvrtc.so")


def _load_cuda_driver() -> ctypes.CDLL:
    """Load NVIDIA CUDA Driver API (`libcuda.so.1` on Linux/Colab, `nvcuda.dll` on Windows)."""
    if sys.platform == "win32":
        return ctypes.CDLL("nvcuda.dll")
    for name in (
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        ctypes.util.find_library("cuda"),
    ):
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise FileNotFoundError("Could not locate NVIDIA CUDA driver library (libcuda.so.1)")


# CUDA compatibility preamble prepended ONLY when compiling via NVIDIA NVRTC
_CUDA_COMPAT_PREAMBLE = """
#ifndef __HIP_PLATFORM_AMD__
#define __shfl_xor(v, m, w) __shfl_xor_sync(0xffffffffu, (v), (m), (w))
#endif
"""

# CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8


# ---------------------------------------------------------------------------
# Unified Dual-Backend Runtime (`HIPRuntime` name preserved for drop-in compat)
# ---------------------------------------------------------------------------

class HIPRuntime:
    """
    Singleton wrapper around AMD HIPRTC/amdhip64 OR NVIDIA NVRTC/libcuda
    for zero-copy JIT kernel compilation and launch on PyTorch's active stream.
    """

    _instance: "HIPRuntime | None" = None

    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA/ROCm GPU is available in PyTorch.")

        self.is_rocm = bool(getattr(torch.version, "hip", None))
        self.backend = "rocm" if self.is_rocm else "cuda"
        self.cache_dir = Path(__file__).resolve().parent / ".cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._modules: dict[str, ctypes.c_void_p] = {}
        self._functions: dict[tuple[str, str], ctypes.c_void_p] = {}
        self._configured_smem: dict[int, int] = {}
        self._cu_ctx = ctypes.c_void_p()

        if self.is_rocm:
            self._init_rocm()
        else:
            self._init_cuda()

    def _init_rocm(self):
        pat_hip = "amdhip64*.dll" if sys.platform == "win32" else "libamdhip64.so*"
        pat_rtc = "hiprtc*.dll" if sys.platform == "win32" else "libhiprtc.so*"
        hip_path = _find_rocm_lib(pat_hip, ["amdhip64"])
        rtc_path = _find_rocm_lib(pat_rtc, ["hiprtc"])
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(Path(hip_path).parent))

        self.hip = ctypes.CDLL(hip_path)
        self.hiprtc = ctypes.CDLL(rtc_path)
        self._bind_rocm_signatures()

        props = torch.cuda.get_device_properties(0)
        arch_raw = getattr(props, "gcnArchName", "gfx1200")
        self.gcn_arch = arch_raw.split(":")[0]
        self.arch_tag = self.gcn_arch

    def _init_cuda(self):
        nvrtc_path = _find_nvrtc_lib()
        self.nvrtc = ctypes.CDLL(nvrtc_path)
        self.cu = _load_cuda_driver()
        self._bind_cuda_signatures()

        major, minor = torch.cuda.get_device_capability(0)
        self.sm_major, self.sm_minor = int(major), int(minor)
        self.gcn_arch = f"sm_{self.sm_major}{self.sm_minor}"
        self.arch_tag = f"compute_{self.sm_major}{self.sm_minor}"

    @classmethod
    def get(cls) -> "HIPRuntime":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _bind_rocm_signatures(self):
        c_vp, c_cp, c_int, c_uint, c_sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_size_t
        self.hiprtc.hiprtcCreateProgram.argtypes = [
            ctypes.POINTER(c_vp), c_cp, c_cp, c_int, ctypes.POINTER(c_cp), ctypes.POINTER(c_cp)
        ]
        self.hiprtc.hiprtcCreateProgram.restype = c_int
        self.hiprtc.hiprtcCompileProgram.argtypes = [c_vp, c_int, ctypes.POINTER(c_cp)]
        self.hiprtc.hiprtcCompileProgram.restype = c_int
        self.hiprtc.hiprtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        self.hiprtc.hiprtcGetProgramLogSize.restype = c_int
        self.hiprtc.hiprtcGetProgramLog.argtypes = [c_vp, c_cp]
        self.hiprtc.hiprtcGetProgramLog.restype = c_int
        self.hiprtc.hiprtcGetCodeSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        self.hiprtc.hiprtcGetCodeSize.restype = c_int
        self.hiprtc.hiprtcGetCode.argtypes = [c_vp, c_cp]
        self.hiprtc.hiprtcGetCode.restype = c_int
        self.hiprtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(c_vp)]
        self.hiprtc.hiprtcDestroyProgram.restype = c_int

        self.hip.hipModuleLoadData.argtypes = [ctypes.POINTER(c_vp), c_cp]
        self.hip.hipModuleLoadData.restype = c_int
        self.hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, c_cp]
        self.hip.hipModuleGetFunction.restype = c_int
        self.hip.hipModuleLaunchKernel.argtypes = [
            c_vp,
            c_uint, c_uint, c_uint,
            c_uint, c_uint, c_uint,
            c_uint,
            c_vp,
            ctypes.POINTER(c_vp),
            ctypes.POINTER(c_vp),
        ]
        self.hip.hipModuleLaunchKernel.restype = c_int

    def _bind_cuda_signatures(self):
        c_vp, c_cp, c_int, c_uint, c_sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_size_t
        self.nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(c_vp), c_cp, c_cp, c_int, ctypes.POINTER(c_cp), ctypes.POINTER(c_cp)
        ]
        self.nvrtc.nvrtcCreateProgram.restype = c_int
        self.nvrtc.nvrtcCompileProgram.argtypes = [c_vp, c_int, ctypes.POINTER(c_cp)]
        self.nvrtc.nvrtcCompileProgram.restype = c_int
        self.nvrtc.nvrtcGetProgramLogSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        self.nvrtc.nvrtcGetProgramLogSize.restype = c_int
        self.nvrtc.nvrtcGetProgramLog.argtypes = [c_vp, c_cp]
        self.nvrtc.nvrtcGetProgramLog.restype = c_int
        self.nvrtc.nvrtcGetPTXSize.argtypes = [c_vp, ctypes.POINTER(c_sz)]
        self.nvrtc.nvrtcGetPTXSize.restype = c_int
        self.nvrtc.nvrtcGetPTX.argtypes = [c_vp, c_cp]
        self.nvrtc.nvrtcGetPTX.restype = c_int
        self.nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(c_vp)]
        self.nvrtc.nvrtcDestroyProgram.restype = c_int

        self.cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(c_vp)]
        self.cu.cuCtxGetCurrent.restype = c_int
        self.cu.cuCtxSetCurrent.argtypes = [c_vp]
        self.cu.cuCtxSetCurrent.restype = c_int
        self.cu.cuModuleLoadData.argtypes = [ctypes.POINTER(c_vp), c_vp]
        self.cu.cuModuleLoadData.restype = c_int
        self.cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, c_cp]
        self.cu.cuModuleGetFunction.restype = c_int
        self.cu.cuFuncSetAttribute.argtypes = [c_vp, c_int, c_int]
        self.cu.cuFuncSetAttribute.restype = c_int
        self.cu.cuLaunchKernel.argtypes = [
            c_vp,
            c_uint, c_uint, c_uint,
            c_uint, c_uint, c_uint,
            c_uint,
            c_vp,
            ctypes.POINTER(c_vp),
            ctypes.POINTER(c_vp),
        ]
        self.cu.cuLaunchKernel.restype = c_int

    def _compile_rocm(self, name: str, source: str, extra_opts: list[str] | None) -> str:
        opts = [f"--offload-arch={self.gcn_arch}", "-O3", "-ffast-math"]
        if extra_opts:
            opts.extend(extra_opts)

        key_raw = f"rocm|{self.gcn_arch}|{' '.join(opts)}|{source}".encode("utf-8")
        cache_key = f"{name}_{hashlib.sha256(key_raw).hexdigest()[:16]}"
        if cache_key in self._modules:
            return cache_key

        hsaco_path = self.cache_dir / f"{cache_key}.hsaco"
        if hsaco_path.exists():
            code_bytes = hsaco_path.read_bytes()
        else:
            prog = ctypes.c_void_p()
            rc = self.hiprtc.hiprtcCreateProgram(
                ctypes.byref(prog), source.encode("utf-8"), f"{name}.hip".encode("utf-8"), 0, None, None
            )
            if rc != 0:
                raise RuntimeError(f"hiprtcCreateProgram failed with rc={rc}")

            c_opts = (ctypes.c_char_p * len(opts))(*[o.encode("utf-8") for o in opts])
            rc = self.hiprtc.hiprtcCompileProgram(prog, len(opts), c_opts)
            if rc != 0:
                log_sz = ctypes.c_size_t(0)
                self.hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                self.hiprtc.hiprtcGetProgramLog(prog, log_buf)
                self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(
                    f"HIPRTC compilation failed for {name} (rc={rc}):\n{log_buf.value.decode('utf-8', 'replace')}"
                )

            code_sz = ctypes.c_size_t(0)
            self.hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
            code_buf = ctypes.create_string_buffer(code_sz.value)
            self.hiprtc.hiprtcGetCode(prog, code_buf)
            self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
            code_bytes = code_buf.raw
            hsaco_path.write_bytes(code_bytes)

        _ = torch.empty(1, device="cuda")
        mod = ctypes.c_void_p()
        rc = self.hip.hipModuleLoadData(ctypes.byref(mod), code_bytes)
        if rc != 0:
            raise RuntimeError(f"hipModuleLoadData failed for {name} (rc={rc})")
        self._modules[cache_key] = mod
        return cache_key

    def _compile_cuda(self, name: str, source: str, extra_opts: list[str] | None) -> str:
        cuda_src = _CUDA_COMPAT_PREAMBLE + "\n" + source
        # Try native virtual arch first; fall back cleanly to compute_80/compute_75 if NVRTC is older than GPU
        arch_candidates = [self.arch_tag]
        for fallback in ("compute_89", "compute_80", "compute_75"):
            if fallback not in arch_candidates:
                arch_candidates.append(fallback)

        last_err = ""
        for arch in arch_candidates:
            opts = [f"--gpu-architecture={arch}", "--use_fast_math"]
            if extra_opts:
                opts.extend(o for o in extra_opts if o not in ("-O3", "-ffast-math"))

            key_raw = f"cuda|{arch}|{' '.join(opts)}|{cuda_src}".encode("utf-8")
            cache_key = f"{name}_{hashlib.sha256(key_raw).hexdigest()[:16]}"
            if cache_key in self._modules:
                return cache_key

            ptx_path = self.cache_dir / f"{cache_key}.ptx"
            if ptx_path.exists():
                ptx_bytes = ptx_path.read_bytes()
            else:
                prog = ctypes.c_void_p()
                rc = self.nvrtc.nvrtcCreateProgram(
                    ctypes.byref(prog), cuda_src.encode("utf-8"), f"{name}.cu".encode("utf-8"), 0, None, None
                )
                if rc != 0:
                    raise RuntimeError(f"nvrtcCreateProgram failed with rc={rc}")

                c_opts = (ctypes.c_char_p * len(opts))(*[o.encode("utf-8") for o in opts])
                rc = self.nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
                if rc != 0:
                    log_sz = ctypes.c_size_t(0)
                    self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                    log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                    self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
                    self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                    last_err = log_buf.value.decode("utf-8", "replace")
                    # Retry lower compute arch ONLY if NVRTC rejected the --gpu-architecture flag itself
                    if "gpu-architecture" in last_err.lower() or "invalid value" in last_err.lower() or rc == 5:
                        continue
                    raise RuntimeError(f"NVRTC compilation failed for {name} (rc={rc}):\n{last_err}")

                ptx_sz = ctypes.c_size_t(0)
                self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
                ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
                self.nvrtc.nvrtcGetPTX(prog, ptx_buf)
                self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                ptx_bytes = ptx_buf.raw
                ptx_path.write_bytes(ptx_bytes)

            if not ptx_bytes.endswith(b"\x00"):
                ptx_bytes = ptx_bytes + b"\x00"

            _ = torch.empty(1, device="cuda")
            if not self._cu_ctx.value:
                self.cu.cuCtxGetCurrent(ctypes.byref(self._cu_ctx))
            mod = ctypes.c_void_p()
            buf = ctypes.create_string_buffer(ptx_bytes)
            rc = self.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData failed for {name} (rc={rc})")
            self._modules[cache_key] = mod
            return cache_key

        raise RuntimeError(f"NVRTC failed for {name} across arches {arch_candidates}:\n{last_err}")

    def compile_source(self, name: str, source: str, extra_opts: list[str] | None = None) -> str:
        """Compile C++ kernel source to native GPU binary (HSACO on ROCm, PTX on NVIDIA CUDA)."""
        if self.is_rocm:
            return self._compile_rocm(name, source, extra_opts)
        return self._compile_cuda(name, source, extra_opts)

    def get_function(self, module_key: str, fn_name: str) -> ctypes.c_void_p:
        fk = (module_key, fn_name)
        if fk in self._functions:
            return self._functions[fk]
        fn = ctypes.c_void_p()
        if self.is_rocm:
            rc = self.hip.hipModuleGetFunction(ctypes.byref(fn), self._modules[module_key], fn_name.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"hipModuleGetFunction({fn_name}) failed (rc={rc})")
        else:
            rc = self.cu.cuModuleGetFunction(ctypes.byref(fn), self._modules[module_key], fn_name.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({fn_name}) failed (rc={rc})")
        self._functions[fk] = fn
        return fn

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        shared_mem: int = 0,
    ) -> None:
        """Launch a compiled GPU kernel directly onto PyTorch's active CUDA/HIP stream."""
        n = len(args)
        param_ptrs = (ctypes.c_void_p * n)(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

        if self.is_rocm:
            rc = self.hip.hipModuleLaunchKernel(
                fn,
                int(grid[0]), int(grid[1]), int(grid[2]),
                int(block[0]), int(block[1]), int(block[2]),
                int(shared_mem),
                stream_ptr,
                param_ptrs,
                None,
            )
            if rc != 0:
                raise RuntimeError(f"hipModuleLaunchKernel failed (rc={rc})")
        else:
            # PyTorch autograd backward runs on C++ worker threads that may not have CUcontext bound yet
            if self._cu_ctx.value:
                cur_ctx = ctypes.c_void_p()
                self.cu.cuCtxGetCurrent(ctypes.byref(cur_ctx))
                if not cur_ctx.value:
                    self.cu.cuCtxSetCurrent(self._cu_ctx)
            # NVIDIA CUDA requires opt-in when dynamic shared memory exceeds 48 KiB (49,152 B)
            smem = int(shared_mem)
            if smem > 49152:
                fn_id = int(fn.value or 0)
                if self._configured_smem.get(fn_id, 0) < smem:
                    rc_attr = self.cu.cuFuncSetAttribute(
                        fn, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem
                    )
                    if rc_attr != 0:
                        raise RuntimeError(
                            f"cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES={smem}) failed (rc={rc_attr})"
                        )
                    self._configured_smem[fn_id] = smem
            rc = self.cu.cuLaunchKernel(
                fn,
                int(grid[0]), int(grid[1]), int(grid[2]),
                int(block[0]), int(block[1]), int(block[2]),
                smem,
                stream_ptr,
                param_ptrs,
                None,
            )
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel failed (rc={rc})")


_NATIVE_KERNELS_STATE: bool | None = None


def has_native_gpu_kernels() -> bool:
    """Return True if native C++ GPU kernels (AMD ROCm HIP or NVIDIA CUDA NVRTC) are available."""
    global _NATIVE_KERNELS_STATE
    if _NATIVE_KERNELS_STATE is not None:
        return _NATIVE_KERNELS_STATE
    if not torch.cuda.is_available():
        _NATIVE_KERNELS_STATE = False
        return False
    try:
        rt = HIPRuntime.get()
        _NATIVE_KERNELS_STATE = True
        print(f"[GPU Kernels] Native C++ JIT active: {rt.backend.upper()} ({rt.gcn_arch})")
    except Exception as exc:
        _NATIVE_KERNELS_STATE = False
        print(f"[GPU Kernels] Native C++ JIT unavailable ({exc}); falling back to PyTorch GPU ops.")
    return _NATIVE_KERNELS_STATE
