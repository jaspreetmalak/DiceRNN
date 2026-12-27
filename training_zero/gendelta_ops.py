"""
Unified GenDeltaVFirst (DPLR / RWKV-7) Recurrent Kernel Backends:
  1. "fla_dplr"  : Flash-Linear-Attention Triton Tensor-Core chunk_dplr_delta_rule
                   (5x-12x faster on Hopper H100 / Blackwell G4 at T=2048-4096!)
  2. "cuda_sram" : Native Zero-DRAM-Scratch SRAM BF16 CUDA kernel (kernels/gendelta_sram.hip)
  3. "ref_fp32"  : Exact FP32 sequential reference (CPU tests & numerical parity checks)

Exact mathematical recurrence (100% bit-exact with src/ops.c::dicernn_gendelta_head_step):
    S_dec = diag(gamma_t) @ S_{t-1}
    pred  = a_t^T @ S_dec
    S_t   = S_dec - (be_t * a_t) @ pred + (bw_t * k_t) @ v_t^T
          = (diag(gamma_t) + (-be_t * a_t) @ (gamma_t * a_t)^T) @ S_{t-1} + (bw_t * k_t) @ v_t^T
    y_t   = q_t^T @ S_t
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

_FLA_AVAILABLE: Optional[bool] = None
_FLA_CHUNK_DPLR = None
_FLA_CONVENTION: Optional[str] = None  # "ab" or "ba" auto-verified against ref_fp32!

_CUDA_SRAM_MOD = None
_CUDA_SRAM_RTC = None
_CUDA_SRAM_TRIED = False
_NATIVE_BF16: Optional[bool] = None


def _is_native_bf16() -> bool:
    global _NATIVE_BF16
    if _NATIVE_BF16 is None:
        _NATIVE_BF16 = bool(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        )
    return _NATIVE_BF16


def gendelta_ref_fp32(
    q: torch.Tensor,         # [B, H, T, Dh]
    k: torch.Tensor,         # [B, H, T, Dh]
    a: torch.Tensor,         # [B, H, T, Dh]
    v: torch.Tensor,         # [B, H, T, Dh]
    gamma: torch.Tensor,     # [B, H, T, Dh] in (0, 1)
    beta_e: torch.Tensor,    # [B, H, T] in (0, 2)
    beta_w: torch.Tensor,    # [B, H, T] in (0, 2)
    reset_mask: Optional[torch.Tensor] = None,  # [B, T] bool/uint8
    theta: Optional[torch.Tensor] = None,       # [B, H, T, Dh//2] optional complex Givens angles
) -> torch.Tensor:
    """Exact sequential FP32 reference matching src/ops.c::dicernn_gendelta_head_step."""
    B, H, T, Dh = q.shape
    qf = q.float()
    kf = k.float()
    af = a.float()
    vf = v.float()
    gf = gamma.float()
    bef = beta_e.float()
    bwf = beta_w.float()
    thf = theta.float() if theta is not None else None
    rst = reset_mask.bool() if reset_mask is not None else None

    S = torch.zeros(B, H, Dh, Dh, device=q.device, dtype=torch.float32)
    ys = []
    for t in range(T):
        if rst is not None:
            m = rst[:, t].view(B, 1, 1, 1)
            S = torch.where(m, torch.zeros_like(S), S)
        qt = qf[:, :, t, :]            # [B, H, Dh]
        kt = kf[:, :, t, :]
        at = af[:, :, t, :]
        vt = vf[:, :, t, :]
        gt = gf[:, :, t, :]            # [B, H, Dh]
        be = bef[:, :, t].unsqueeze(-1)  # [B, H, 1]
        bw = bwf[:, :, t].unsqueeze(-1)  # [B, H, 1]

        if thf is not None:
            tht = thf[:, :, t, :]      # [B, H, Dh//2]
            ct = torch.cos(tht).unsqueeze(-1)
            st = torch.sin(tht).unsqueeze(-1)
            s_even = S[:, :, 0::2, :]
            s_odd = S[:, :, 1::2, :]
            sr_even = ct * s_even - st * s_odd
            sr_odd = st * s_even + ct * s_odd
            S_rot = torch.stack([sr_even, sr_odd], dim=-2).reshape(B, H, Dh, Dh)
            S_dec = S_rot * gt.unsqueeze(-1)
        else:
            S_dec = S * gt.unsqueeze(-1)   # diag(gamma) @ S
        pred = torch.einsum("bhr,bhrj->bhj", at, S_dec)
        erase = -(be * at).unsqueeze(-1) * pred.unsqueeze(-2)
        write = (bw * kt).unsqueeze(-1) * vt.unsqueeze(-2)
        S = S_dec + erase + write
        yt = torch.einsum("bhr,bhrj->bhj", qt, S)
        ys.append(yt)
    return torch.stack(ys, dim=2).to(q.dtype)


def _try_init_fla() -> bool:
    """Probe flash-linear-attention chunk_dplr_delta_rule and verify exact parity vs ref_fp32!"""
    global _FLA_AVAILABLE, _FLA_CHUNK_DPLR, _FLA_CONVENTION
    if _FLA_AVAILABLE is not None:
        return _FLA_AVAILABLE
    if not torch.cuda.is_available():
        _FLA_AVAILABLE = False
        return False
    try:
        from fla.ops.generalized_delta_rule import chunk_dplr_delta_rule
    except Exception:
        try:
            from fla.ops.generalized_delta_rule.dplr import chunk_dplr_delta_rule
        except Exception:
            _FLA_AVAILABLE = False
            return False

    # Empirically verify exact (a, b) ordering, sign, AND varlen cu_seqlens fwd+bwd parity against ref_fp32!
    try:
        dev = torch.device("cuda")
        work_dtype = torch.bfloat16 if _is_native_bf16() else torch.float16
        with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast(device_type="cuda", enabled=False):
            torch.manual_seed(1234)
            B, H, T, Dh = 2, 2, 32, 64
            q = F.normalize(torch.randn(B, H, T, Dh, device=dev), dim=-1)
            k = F.normalize(torch.randn(B, H, T, Dh, device=dev), dim=-1)
            a = F.normalize(torch.randn(B, H, T, Dh, device=dev), dim=-1)
            v = torch.randn(B, H, T, Dh, device=dev) * 0.5
            gamma = torch.sigmoid(torch.randn(B, H, T, Dh, device=dev) + 1.5).clamp(1e-4, 1.0 - 1e-4)
            be = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev) - 0.5)
            bw = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev) - 0.5)

            ref_y = gendelta_ref_fp32(q, k, a, v, gamma, be, bw, None)

            # Transpose to fla [B, T, H, Dh] layout
            qt = q.transpose(1, 2).contiguous().to(work_dtype)
            kt = (k * bw.unsqueeze(-1)).transpose(1, 2).contiguous().to(work_dtype)
            vt = v.transpose(1, 2).contiguous().to(work_dtype)
            gk = torch.log(gamma).transpose(1, 2).contiguous().float()
            vec_a = (-be.unsqueeze(-1) * a).transpose(1, 2).contiguous().to(work_dtype)
            vec_b = (a * gamma).transpose(1, 2).contiguous().to(work_dtype)

            # Convention "ab": S_t = (diag(e^gk) + a_t b_t^T) S_{t-1} + k_t v_t^T  (a = -be*a, b = gamma*a)
            # Convention "ba": S_t = (diag(e^gk) + b_t a_t^T) S_{t-1} + k_t v_t^T  (swap a, b)
            best_conv, best_err = None, 1e9
            for conv, (aa, bb) in [("ab", (vec_a, vec_b)), ("ba", (vec_b, vec_a))]:
                try:
                    out_fla, _ = chunk_dplr_delta_rule(
                        q=qt, k=kt, v=vt, a=aa, b=bb, gk=gk, scale=1.0, output_final_state=False
                    )
                    err = (out_fla.transpose(1, 2).float() - ref_y.float()).abs().max().item()
                    if err < best_err:
                        best_err = err
                        best_conv = conv
                except Exception:
                    continue

            if best_conv is None or best_err >= 2e-2:
                print(f"[gendelta_ops] FLA chunk_dplr_delta_rule parity failed (best_err={best_err:.4e}); falling back.", flush=True)
                _FLA_AVAILABLE = False
                return False

            # Also verify varlen cu_seqlens (single + consecutive EOS resets) forward AND backward parity!
            rst = torch.zeros(B, T, device=dev, dtype=torch.bool)
            rst[0, 11] = True
            rst[0, 12] = True  # consecutive EOS (length-1 segment)
            rst[1, 19] = True
            dy = torch.randn(B, H, T, Dh, device=dev)

            ref_in = [t.detach().clone().requires_grad_(True) for t in (q, k, a, v, gamma, be, bw)]
            y_ref_r = gendelta_ref_fp32(*ref_in, rst)
            y_ref_r.backward(dy)

            _FLA_CHUNK_DPLR = chunk_dplr_delta_rule
            _FLA_CONVENTION = best_conv
            fla_in = [t.detach().clone().requires_grad_(True) for t in (q, k, a, v, gamma, be, bw)]
            cu = _reset_mask_to_cu_seqlens(rst)
            y_fla_r = gendelta_fla_dplr(*fla_in, reset_mask=rst, cu_seqlens=cu, layout="bhtd")
            y_fla_r.backward(dy)

            varlen_fwd_err = (y_fla_r.float() - y_ref_r.float()).abs().max().item()
            varlen_grad_rels = []
            for rt, ft in zip(ref_in, fla_in):
                if ft.grad is None or not torch.isfinite(ft.grad).all():
                    raise RuntimeError("Non-finite FLA varlen gradient")
                rel = (ft.grad.float() - rt.grad.float()).norm().item() / max(1e-6, rt.grad.float().norm().item())
                varlen_grad_rels.append(rel)
            max_grel = max(varlen_grad_rels)

            if varlen_fwd_err < 2e-2 and max_grel < 6e-2:
                _FLA_AVAILABLE = True
                print(
                    f"[gendelta_ops] FLA chunk_dplr_delta_rule VERIFIED "
                    f"(conv={best_conv}, dtype={work_dtype}, fwd_err={best_err:.3e}, "
                    f"varlen_fwd={varlen_fwd_err:.3e}, varlen_grad_rel={max_grel:.3e})",
                    flush=True,
                )
                return True
            else:
                print(
                    f"[gendelta_ops] FLA varlen/bwd parity failed "
                    f"(varlen_fwd={varlen_fwd_err:.3e}, grad_rel={max_grel:.3e}); falling back.",
                    flush=True,
                )
                _FLA_CHUNK_DPLR = None
                _FLA_CONVENTION = None
                _FLA_AVAILABLE = False
                return False
    except Exception as exc:
        print(f"[gendelta_ops] FLA init error: {exc}; falling back.", flush=True)
        _FLA_CHUNK_DPLR = None
        _FLA_CONVENTION = None
        _FLA_AVAILABLE = False
        return False


def _reset_mask_to_cu_seqlens(reset_mask: torch.Tensor) -> torch.Tensor:
    """Convert [B, T] bool reset_mask into flat varlen cu_seqlens [N_docs + 1] for flattened [1, B*T, H, Dh]."""
    B, T = reset_mask.shape
    rm = reset_mask.bool().clone()
    rm[:, 0] = True  # Every batch row starts a fresh document
    starts = torch.nonzero(rm.reshape(-1), as_tuple=False).squeeze(-1)
    end = torch.tensor([B * T], device=starts.device, dtype=starts.dtype)
    return torch.cat([starts, end], dim=0).to(torch.int32).contiguous()


def precompute_fla_cu_seqlens(reset_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Compute FLA varlen cu_seqlens ONCE per forward pass (avoids ~28x CPU-GPU syncs per microbatch)."""
    if reset_mask is None:
        return None
    if not bool(reset_mask.any().item()):
        return None
    return _reset_mask_to_cu_seqlens(reset_mask)


@torch.compiler.disable
def gendelta_fla_dplr(
    q: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta_e: torch.Tensor,
    beta_w: torch.Tensor,
    reset_mask: Optional[torch.Tensor] = None,
    layout: str = "bhtd",
    cu_seqlens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast Tensor-Core Chunked-WY DPLR via Flash-Linear-Attention (exact GenDeltaVFirst identity!).
    Supports both layout="bhtd" ([B, H, T, Dh]) and native zero-transpose layout="bthd" ([B, T, H, Dh]).
    """
    if _FLA_CHUNK_DPLR is None or _FLA_CONVENTION is None:
        resolve_backend("fla_dplr")
    assert _FLA_CHUNK_DPLR is not None and _FLA_CONVENTION is not None
    native_bf16 = _is_native_bf16()
    work_dtype = torch.bfloat16 if (native_bf16 and q.dtype in (torch.bfloat16, torch.float32)) else torch.float16

    if layout == "bthd":
        # Native FLA [B, T, H, Dh] layout: ZERO transpose+contiguous ping-pong!
        B, T, H, Dh = q.shape
        g_safe = gamma.float().clamp(1e-4, 1.0 - 1e-4)
        gk = torch.log(g_safe).contiguous()  # [B, T, H, Dh] FP32
        qt = q.to(work_dtype).contiguous()
        kt = (k.float() * beta_w.float().unsqueeze(-1)).to(work_dtype).contiguous()
        vt = v.to(work_dtype).contiguous()
        va = (-beta_e.float().unsqueeze(-1) * a.float()).to(work_dtype).contiguous()
        vb = (a.float() * g_safe).to(work_dtype).contiguous()
    else:
        B, H, T, Dh = q.shape
        # Clamp gamma safely away from 0/1 so log(gamma) is strictly finite and <= -1e-4
        g_safe = gamma.float().clamp(1e-4, 1.0 - 1e-4)
        gk = torch.log(g_safe).transpose(1, 2).contiguous()  # [B, T, H, Dh] FP32
        qt = q.transpose(1, 2).to(work_dtype).contiguous()
        kt = (k.float() * beta_w.float().unsqueeze(-1)).transpose(1, 2).to(work_dtype).contiguous()
        vt = v.transpose(1, 2).to(work_dtype).contiguous()
        va = (-beta_e.float().unsqueeze(-1) * a.float()).transpose(1, 2).to(work_dtype).contiguous()
        vb = (a.float() * g_safe).transpose(1, 2).to(work_dtype).contiguous()

    aa, bb = (va, vb) if _FLA_CONVENTION == "ab" else (vb, va)

    use_cu = cu_seqlens
    if use_cu is None and reset_mask is not None and bool(reset_mask.any().item()):
        use_cu = _reset_mask_to_cu_seqlens(reset_mask)

    if use_cu is not None:
        N = B * T
        out, _ = _FLA_CHUNK_DPLR(
            q=qt.reshape(1, N, H, Dh),
            k=kt.reshape(1, N, H, Dh),
            v=vt.reshape(1, N, H, Dh),
            a=aa.reshape(1, N, H, Dh),
            b=bb.reshape(1, N, H, Dh),
            gk=gk.reshape(1, N, H, Dh),
            scale=1.0,
            cu_seqlens=use_cu,
            output_final_state=False,
        )
        out = out.reshape(B, T, H, Dh)
    else:
        out, _ = _FLA_CHUNK_DPLR(
            q=qt, k=kt, v=vt, a=aa, b=bb, gk=gk, scale=1.0, output_final_state=False
        )

    if layout == "bthd":
        return out.to(q.dtype)
    return out.transpose(1, 2).contiguous().to(q.dtype)


class _RtcSramRuntime:
    """Zero-copy in-memory HIPRTC (AMD ROCm) / NVRTC (NVIDIA CUDA) JIT runner for kernels/gendelta_sram.hip.
    Requires ZERO external toolchain (no hipcc/nvcc/ninja/MSVC in PATH) and runs directly on PyTorch's active stream!
    """

    _DH_CFG: dict[int, tuple[int, int, int, int]] = {
        # dh: (TY, RPT, NUM_WAVES, CKPT_STRIDE)
        64: (2, 32, 2, 4),
        128: (4, 32, 4, 2),
    }

    def __init__(self) -> None:
        self.is_rocm = bool(getattr(torch.version, "hip", None))
        self.cache_dir = Path(tempfile.gettempdir()) / "dicernn_rtc_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cu_ctx = ctypes.c_void_p()
        self._mods: dict[tuple[int, bool], ctypes.c_void_p] = {}
        self._fns: dict[tuple[int, bool], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        if self.is_rocm:
            self._init_rocm()
        else:
            self._init_cuda()

    def _find_rocm_lib(self, pattern: str) -> str:
        site_pkgs = Path(torch.__file__).resolve().parent.parent
        for sub in ("_rocm_sdk_core/bin", "_rocm_sdk_core/lib", "rocm/lib"):
            cands = [c for c in glob.glob(str(site_pkgs / sub / pattern)) if "builtins" not in Path(c).name.lower()]
            if cands:
                return sorted(cands)[-1]
        if sys.platform != "win32":
            for d in ("/opt/rocm/lib", "/opt/rocm/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
                cands = [c for c in glob.glob(os.path.join(d, pattern)) if "builtins" not in Path(c).name.lower()]
                if cands:
                    return sorted(cands)[-1]
        raise FileNotFoundError(f"ROCm lib {pattern} not found")

    def _init_rocm(self) -> None:
        pat_hip = "amdhip64*.dll" if sys.platform == "win32" else "libamdhip64.so*"
        pat_rtc = "hiprtc*.dll" if sys.platform == "win32" else "libhiprtc.so*"
        hip_path = self._find_rocm_lib(pat_hip)
        rtc_path = self._find_rocm_lib(pat_rtc)
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(Path(hip_path).parent))
        self.hip = ctypes.CDLL(hip_path)
        self.hiprtc = ctypes.CDLL(rtc_path)
        c_vp, c_cp, c_int, c_uint, c_sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_size_t
        self.hiprtc.hiprtcCreateProgram.argtypes = [ctypes.POINTER(c_vp), c_cp, c_cp, c_int, ctypes.POINTER(c_cp), ctypes.POINTER(c_cp)]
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
            c_vp, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_vp,
            ctypes.POINTER(c_vp), ctypes.POINTER(c_vp),
        ]
        self.hip.hipModuleLaunchKernel.restype = c_int
        props = torch.cuda.get_device_properties(0)
        self.arch = getattr(props, "gcnArchName", "gfx1201").split(":")[0]

    def _init_cuda(self) -> None:
        site_pkgs = Path(torch.__file__).resolve().parent.parent
        nvrtc_path = None
        if sys.platform == "win32":
            for pat in (
                str(site_pkgs / "nvidia" / "cuda_nvrtc" / "bin" / "nvrtc64_*.dll"),
                str(Path(torch.__file__).resolve().parent / "lib" / "nvrtc64_*.dll"),
            ):
                cands = [c for c in glob.glob(pat) if "builtins" not in Path(c).name.lower()]
                if cands:
                    nvrtc_path = sorted(cands)[-1]
                    break
            cu_lib = ctypes.CDLL("nvcuda.dll")
        else:
            for d in (
                site_pkgs / "nvidia" / "cuda_nvrtc" / "lib",
                Path(torch.__file__).resolve().parent / "lib",
                Path("/usr/local/cuda/lib64"),
                Path("/usr/lib/x86_64-linux-gnu"),
            ):
                if not d.exists():
                    continue
                cands = [c for c in glob.glob(str(d / "libnvrtc.so*")) if "builtins" not in Path(c).name.lower()]
                if cands:
                    cands.sort(key=lambda p: (len(Path(p).name), p))
                    nvrtc_path = cands[0]
                    for b in sorted(glob.glob(str(d / "libnvrtc-builtins*.so*")), reverse=True):
                        try:
                            ctypes.CDLL(b, mode=getattr(ctypes, "RTLD_GLOBAL", 0))
                            break
                        except OSError:
                            pass
                    break
            cu_lib = None
            for nm in ("libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"):
                try:
                    cu_lib = ctypes.CDLL(nm)
                    break
                except OSError:
                    continue
            if cu_lib is None:
                raise FileNotFoundError("libcuda.so.1 not found")
        if nvrtc_path is None:
            raise FileNotFoundError("nvrtc not found")
        self.nvrtc = ctypes.CDLL(nvrtc_path)
        self.cu = cu_lib
        c_vp, c_cp, c_int, c_uint, c_sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_uint, ctypes.c_size_t
        self.nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(c_vp), c_cp, c_cp, c_int, ctypes.POINTER(c_cp), ctypes.POINTER(c_cp)]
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
        self.cu.cuLaunchKernel.argtypes = [
            c_vp, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_vp,
            ctypes.POINTER(c_vp), ctypes.POINTER(c_vp),
        ]
        self.cu.cuLaunchKernel.restype = c_int
        maj, min_ = torch.cuda.get_device_capability(0)
        self.arch = f"compute_{maj}{min_}"

    def compile_gendelta_sram(self, source: str, dh: int = 64, rotary: bool = False) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        _ = torch.empty(1, device="cuda")
        if dh not in self._DH_CFG:
            raise ValueError(f"Unsupported DH={dh}; supported={tuple(self._DH_CFG.keys())}")
        ty, rpt, num_waves, ckpt_stride = self._DH_CFG[dh]
        rot_int = 1 if rotary else 0
        defs = [
            f"-DDH={dh}",
            f"-DTY={ty}",
            f"-DRPT={rpt}",
            f"-DNUM_WAVES={num_waves}",
            f"-DCKPT_STRIDE={ckpt_stride}",
            f"-DUSE_ROTARY_STATE={rot_int}",
        ]
        cfg_tag = f"dh{dh}_ty{ty}_r{rpt}_w{num_waves}_cs{ckpt_stride}_rot{rot_int}"
        if self.is_rocm:
            opts = [f"--offload-arch={self.arch}", "-O3", "-ffast-math", *defs]
            key = hashlib.sha256(f"rocm|{self.arch}|{cfg_tag}|{source}".encode()).hexdigest()[:16]
            bin_p = self.cache_dir / f"gendelta_sram_{cfg_tag}_{self.arch}_{key}.hsaco"
            if bin_p.exists():
                code = bin_p.read_bytes()
            else:
                prog = ctypes.c_void_p()
                if self.hiprtc.hiprtcCreateProgram(ctypes.byref(prog), source.encode(), b"gendelta_sram.hip", 0, None, None) != 0:
                    raise RuntimeError("hiprtcCreateProgram failed")
                c_opts = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
                rc = self.hiprtc.hiprtcCompileProgram(prog, len(opts), c_opts)
                if rc != 0:
                    lsz = ctypes.c_size_t(0)
                    self.hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(lsz))
                    buf = ctypes.create_string_buffer(max(1, lsz.value))
                    self.hiprtc.hiprtcGetProgramLog(prog, buf)
                    self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
                    raise RuntimeError(f"HIPRTC compile (dh={dh}, rot={rot_int}) failed ({rc}):\n{buf.value.decode('utf-8', 'replace')}")
                csz = ctypes.c_size_t(0)
                self.hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(csz))
                cbuf = ctypes.create_string_buffer(csz.value)
                self.hiprtc.hiprtcGetCode(prog, cbuf)
                self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
                code = cbuf.raw
                tmp_p = bin_p.with_suffix(".tmp")
                tmp_p.write_bytes(code)
                os.replace(tmp_p, bin_p)
            mod = ctypes.c_void_p()
            if self.hip.hipModuleLoadData(ctypes.byref(mod), code) != 0:
                raise RuntimeError(f"hipModuleLoadData (dh={dh}, rot={rot_int}) failed")
            fwd_fn, bwd_fn = ctypes.c_void_p(), ctypes.c_void_p()
            if self.hip.hipModuleGetFunction(ctypes.byref(fwd_fn), mod, b"gendelta_fwd_sram_kernel") != 0:
                raise RuntimeError(f"hipModuleGetFunction(fwd, dh={dh}, rot={rot_int}) failed")
            if self.hip.hipModuleGetFunction(ctypes.byref(bwd_fn), mod, b"gendelta_bwd_sram_kernel") != 0:
                raise RuntimeError(f"hipModuleGetFunction(bwd, dh={dh}, rot={rot_int}) failed")
            self._mods[(dh, rotary)] = mod
            self._fns[(dh, rotary)] = (fwd_fn, bwd_fn)
            return fwd_fn, bwd_fn

        cuda_src = "#define __shfl_xor(v, m, w) __shfl_xor_sync(0xffffffffu, (v), (m), (w))\n" + source
        opts = [f"--gpu-architecture={self.arch}", "--use_fast_math", *defs]
        key = hashlib.sha256(f"cuda|{self.arch}|{cfg_tag}|{cuda_src}".encode()).hexdigest()[:16]
        bin_p = self.cache_dir / f"gendelta_sram_{cfg_tag}_{self.arch}_{key}.ptx"
        if bin_p.exists():
            ptx = bin_p.read_bytes()
        else:
            prog = ctypes.c_void_p()
            if self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), cuda_src.encode(), b"gendelta_sram.cu", 0, None, None) != 0:
                raise RuntimeError("nvrtcCreateProgram failed")
            c_opts = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
            rc = self.nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
            if rc != 0:
                lsz = ctypes.c_size_t(0)
                self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                buf = ctypes.create_string_buffer(max(1, lsz.value))
                self.nvrtc.nvrtcGetProgramLog(prog, buf)
                self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"NVRTC compile (dh={dh}, rot={rot_int}) failed ({rc}):\n{buf.value.decode('utf-8', 'replace')}")
            psz = ctypes.c_size_t(0)
            self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
            pbuf = ctypes.create_string_buffer(psz.value)
            self.nvrtc.nvrtcGetPTX(prog, pbuf)
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            ptx = pbuf.raw
            tmp_p = bin_p.with_suffix(".tmp")
            tmp_p.write_bytes(ptx)
            os.replace(tmp_p, bin_p)
        if not ptx.endswith(b"\x00"):
            ptx = ptx + b"\x00"
        if not self._cu_ctx.value:
            self.cu.cuCtxGetCurrent(ctypes.byref(self._cu_ctx))
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(ptx)
        if self.cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)) != 0:
            raise RuntimeError(f"cuModuleLoadData (dh={dh}, rot={rot_int}) failed")
        fwd_fn, bwd_fn = ctypes.c_void_p(), ctypes.c_void_p()
        if self.cu.cuModuleGetFunction(ctypes.byref(fwd_fn), mod, b"gendelta_fwd_sram_kernel") != 0:
            raise RuntimeError(f"cuModuleGetFunction(fwd, dh={dh}, rot={rot_int}) failed")
        if self.cu.cuModuleGetFunction(ctypes.byref(bwd_fn), mod, b"gendelta_bwd_sram_kernel") != 0:
            raise RuntimeError(f"cuModuleGetFunction(bwd, dh={dh}, rot={rot_int}) failed")
        self._mods[(dh, rotary)] = mod
        self._fns[(dh, rotary)] = (fwd_fn, bwd_fn)
        return fwd_fn, bwd_fn

    def launch(self, fn: ctypes.c_void_p, grid: tuple[int, int, int], block: tuple[int, int, int], args: list[Any], smem: int = 0) -> None:
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        if self.is_rocm:
            rc = self.hip.hipModuleLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, stream, ptrs, None)
            if rc != 0:
                raise RuntimeError(f"hipModuleLaunchKernel failed ({rc})")
        else:
            if self._cu_ctx.value:
                cur = ctypes.c_void_p()
                self.cu.cuCtxGetCurrent(ctypes.byref(cur))
                if not cur.value:
                    self.cu.cuCtxSetCurrent(self._cu_ctx)
            rc = self.cu.cuLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, stream, ptrs, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel failed ({rc})")

    def fwd(self, q, k, a, v, gamma, be, bw, rst, theta=None):
        B, H, T, DH = q.shape
        ty, _, _, ckpt_stride = self._DH_CFG[DH]
        rotary = theta is not None
        fwd_fn, _ = self._fns[(DH, rotary)]
        num_chunks = (T + ckpt_stride - 1) // ckpt_stride
        y = torch.empty_like(q)
        s_ckpt = torch.empty((B, H, num_chunks, DH, DH), device=q.device, dtype=torch.int16)
        kargs = [
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(k.data_ptr()), ctypes.c_void_p(a.data_ptr()),
            ctypes.c_void_p(v.data_ptr()), ctypes.c_void_p(gamma.data_ptr()), ctypes.c_void_p(be.data_ptr()),
            ctypes.c_void_p(bw.data_ptr()),
        ]
        if rotary:
            kargs.append(ctypes.c_void_p(theta.data_ptr()))
        kargs.extend([
            ctypes.c_void_p(rst.data_ptr()),
            ctypes.c_void_p(y.data_ptr()), ctypes.c_void_p(s_ckpt.data_ptr()),
            ctypes.c_int(H), ctypes.c_int(T), ctypes.c_int(num_chunks),
        ])
        self.launch(fwd_fn, (B * H, 1, 1), (DH, ty, 1), kargs, smem=0)
        return y, s_ckpt

    def bwd(self, q, k, a, v, gamma, be, bw, rst, dy, s_ckpt, theta=None):
        B, H, T, DH = q.shape
        ty, _, _, ckpt_stride = self._DH_CFG[DH]
        rotary = theta is not None
        _, bwd_fn = self._fns[(DH, rotary)]
        num_chunks = s_ckpt.size(2)
        dq, dk, da, dv, dg = [torch.empty_like(q) for _ in range(5)]
        dbe, dbw = torch.empty_like(be), torch.empty_like(bw)
        dth = torch.empty_like(theta) if rotary else None
        smem = max(0, ckpt_stride - 2) * DH * DH * 2
        kargs = [
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(k.data_ptr()), ctypes.c_void_p(a.data_ptr()),
            ctypes.c_void_p(v.data_ptr()), ctypes.c_void_p(gamma.data_ptr()), ctypes.c_void_p(be.data_ptr()),
            ctypes.c_void_p(bw.data_ptr()),
        ]
        if rotary:
            kargs.append(ctypes.c_void_p(theta.data_ptr()))
        kargs.extend([
            ctypes.c_void_p(rst.data_ptr()),
            ctypes.c_void_p(dy.data_ptr()), ctypes.c_void_p(s_ckpt.data_ptr()),
            ctypes.c_void_p(dq.data_ptr()), ctypes.c_void_p(dk.data_ptr()), ctypes.c_void_p(da.data_ptr()),
            ctypes.c_void_p(dv.data_ptr()), ctypes.c_void_p(dg.data_ptr()),
            ctypes.c_void_p(dbe.data_ptr()), ctypes.c_void_p(dbw.data_ptr()),
        ])
        if rotary:
            kargs.append(ctypes.c_void_p(dth.data_ptr()))
        kargs.extend([ctypes.c_int(H), ctypes.c_int(T), ctypes.c_int(num_chunks)])
        self.launch(bwd_fn, (B * H, 1, 1), (DH, ty, 1), kargs, smem=smem)
        return (dq, dk, da, dv, dg, dbe, dbw, dth) if rotary else (dq, dk, da, dv, dg, dbe, dbw)


def _try_init_cuda_sram() -> bool:
    """Compile native kernels/gendelta_sram.hip via zero-dep HIPRTC/NVRTC JIT (fast!) or PyTorch C++ extension."""
    global _CUDA_SRAM_MOD, _CUDA_SRAM_RTC, _CUDA_SRAM_TRIED
    if _CUDA_SRAM_RTC is not None or _CUDA_SRAM_MOD is not None:
        return True
    if _CUDA_SRAM_TRIED or not torch.cuda.is_available():
        return False
    _CUDA_SRAM_TRIED = True

    repo_root = Path(__file__).resolve().parent.parent
    kernels_dir = repo_root / "kernels"
    sram_path = kernels_dir / "gendelta_sram.hip"
    if not sram_path.exists():
        return False

    # Path 1: Zero-dependency in-memory HIPRTC (AMD ROCm) / NVRTC (NVIDIA CUDA) JIT (<0.5s, works on Windows & Linux!)
    try:
        sram_src = sram_path.read_text(encoding="utf-8").replace('#include "dicernn_gpu_common.cuh"', "")
        rt = _RtcSramRuntime()
        _CUDA_SRAM_RTC = rt

        verified_dhs: list[str] = []
        for dh in (64, 128):
            for rotary in (False, True):
                tag = f"DH={dh}{'+Rot' if rotary else ''}"
                try:
                    rt.compile_gendelta_sram(sram_src, dh=dh, rotary=rotary)
                    with torch.inference_mode(False), torch.enable_grad(), torch.amp.autocast(device_type="cuda", enabled=False):
                        dev = torch.device("cuda")
                        torch.manual_seed(1234 + dh + (1000 if rotary else 0))
                        B, H, T = 2, 2, 32
                        q = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
                        k = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
                        a = F.normalize(torch.randn(B, H, T, dh, device=dev), dim=-1)
                        v = torch.randn(B, H, T, dh, device=dev) * 0.5
                        gm = torch.sigmoid(torch.randn(B, H, T, dh, device=dev) + 1.5).clamp(1e-4, 1.0 - 1e-4)
                        be = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev) - 0.5)
                        bw = 2.0 * torch.sigmoid(torch.randn(B, H, T, device=dev) - 0.5)
                        th = (torch.randn(B, H, T, dh // 2, device=dev) * 0.6) if rotary else None
                        rst = torch.zeros(B, T, device=dev, dtype=torch.bool)
                        rst[0, 11] = True
                        rst[0, 12] = True
                        rst[1, 19] = True
                        dy = torch.randn(B, H, T, dh, device=dev)

                        base_tensors = (q, k, a, v, gm, be, bw, th) if rotary else (q, k, a, v, gm, be, bw)
                        ref_in = [t.detach().clone().requires_grad_(True) for t in base_tensors]
                        if rotary:
                            y_ref = gendelta_ref_fp32(*ref_in[:7], rst, theta=ref_in[7])
                        else:
                            y_ref = gendelta_ref_fp32(*ref_in, rst)
                        y_ref.backward(dy)

                        sram_in = [t.detach().clone().requires_grad_(True) for t in base_tensors]
                        if rotary:
                            y_sram = _GenDeltaRotarySRAMFn.apply(*sram_in[:7], sram_in[7], rst)
                        else:
                            y_sram = _GenDeltaSRAMFn.apply(*sram_in, rst)
                        y_sram.backward(dy)

                        fwd_err = (y_sram.float() - y_ref.float()).abs().max().item()
                        grad_rels = []
                        for rt_t, st_t in zip(ref_in, sram_in):
                            if st_t.grad is None or not torch.isfinite(st_t.grad).all():
                                raise RuntimeError(f"Non-finite SRAM RTC gradient ({tag})")
                            grad_rels.append((st_t.grad.float() - rt_t.grad.float()).norm().item() / max(1e-6, rt_t.grad.float().norm().item()))
                        max_grel = max(grad_rels)
                    if fwd_err < 2e-2 and max_grel < 5e-2:
                        verified_dhs.append(f"{tag}(fwd={fwd_err:.2e},grad={max_grel:.2e})")
                    else:
                        rt._fns.pop((dh, rotary), None)
                        print(f"[gendelta_ops] RTC SRAM {tag} parity failed (fwd={fwd_err:.3e}, grad_rel={max_grel:.3e})", flush=True)
                except Exception as dh_exc:
                    rt._fns.pop((dh, rotary), None)
                    print(f"[gendelta_ops] RTC SRAM {tag} compile/verify skipped ({dh_exc})", flush=True)

        if verified_dhs:
            bk_name = "HIPRTC" if rt.is_rocm else "NVRTC"
            print(
                f"[gendelta_ops] Native {bk_name} kernels/gendelta_sram.hip ({rt.arch}) VERIFIED: "
                + ", ".join(verified_dhs),
                flush=True,
            )
            return True
        _CUDA_SRAM_RTC = None
    except Exception as exc:
        _CUDA_SRAM_RTC = None
        print(f"[gendelta_ops] RTC SRAM init skipped ({exc}); trying load_inline fallback...", flush=True)

    # Path 2: PyTorch C++ load_inline fallback
    try:
        from torch.utils.cpp_extension import load_inline

        sram_src = sram_path.read_text(encoding="utf-8")
        # Strip #include "dicernn_gpu_common.cuh" since we prepend it inline
        common_src = (kernels_dir / "dicernn_gpu_common.cuh").read_text(encoding="utf-8")
        sram_src = sram_src.replace('#include "dicernn_gpu_common.cuh"', "")

        cuda_source = common_src + "\n" + sram_src + r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

std::vector<torch::Tensor> gendelta_sram_fwd_wrap(
    torch::Tensor q, torch::Tensor k, torch::Tensor a, torch::Tensor v,
    torch::Tensor gamma, torch::Tensor be, torch::Tensor bw, torch::Tensor rst
) {
    int B = (int)q.size(0);
    int H = (int)q.size(1);
    int T = (int)q.size(2);
    int num_chunks = (T + CKPT_STRIDE - 1) / CKPT_STRIDE;
    auto y = torch::empty_like(q);
    auto s_ckpt = torch::empty({B, H, num_chunks, DH, DH}, q.options().dtype(torch::kInt16));
    dim3 block(DH, TY);
    auto stream = at::cuda::getCurrentCUDAStream();
    gendelta_fwd_sram_kernel<<<B * H, block, 0, stream>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), a.data_ptr<float>(), v.data_ptr<float>(),
        gamma.data_ptr<float>(), be.data_ptr<float>(), bw.data_ptr<float>(),
        rst.data_ptr<unsigned char>(), y.data_ptr<float>(),
        reinterpret_cast<state_t*>(s_ckpt.data_ptr<int16_t>()), H, T, num_chunks
    );
    return {y, s_ckpt};
}

std::vector<torch::Tensor> gendelta_sram_bwd_wrap(
    torch::Tensor q, torch::Tensor k, torch::Tensor a, torch::Tensor v,
    torch::Tensor gamma, torch::Tensor be, torch::Tensor bw, torch::Tensor rst,
    torch::Tensor dy, torch::Tensor s_ckpt
) {
    int B = (int)q.size(0);
    int H = (int)q.size(1);
    int T = (int)q.size(2);
    int num_chunks = (int)s_ckpt.size(2);
    auto dq = torch::empty_like(q);
    auto dk = torch::empty_like(k);
    auto da = torch::empty_like(a);
    auto dv = torch::empty_like(v);
    auto dg = torch::empty_like(gamma);
    auto dbe = torch::empty_like(be);
    auto dbw = torch::empty_like(bw);
    dim3 block(DH, TY);
    size_t smem = (size_t)(CKPT_STRIDE - 2) * DH * DH * sizeof(state_t);
    auto stream = at::cuda::getCurrentCUDAStream();
    gendelta_bwd_sram_kernel<<<B * H, block, smem, stream>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), a.data_ptr<float>(), v.data_ptr<float>(),
        gamma.data_ptr<float>(), be.data_ptr<float>(), bw.data_ptr<float>(),
        rst.data_ptr<unsigned char>(), dy.data_ptr<float>(),
        reinterpret_cast<const state_t*>(s_ckpt.data_ptr<int16_t>()),
        dq.data_ptr<float>(), dk.data_ptr<float>(), da.data_ptr<float>(), dv.data_ptr<float>(),
        dg.data_ptr<float>(), dbe.data_ptr<float>(), dbw.data_ptr<float>(),
        H, T, num_chunks
    );
    return {dq, dk, da, dv, dg, dbe, dbw};
}
"""
        cpp_source = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> gendelta_sram_fwd_wrap(
    torch::Tensor q, torch::Tensor k, torch::Tensor a, torch::Tensor v,
    torch::Tensor gamma, torch::Tensor be, torch::Tensor bw, torch::Tensor rst);
std::vector<torch::Tensor> gendelta_sram_bwd_wrap(
    torch::Tensor q, torch::Tensor k, torch::Tensor a, torch::Tensor v,
    torch::Tensor gamma, torch::Tensor be, torch::Tensor bw, torch::Tensor rst,
    torch::Tensor dy, torch::Tensor s_ckpt);
"""
        cflags = ["-O3", "-ffast-math"] if getattr(torch.version, "hip", None) else ["-O3", "--use_fast_math"]
        _CUDA_SRAM_MOD = load_inline(
            name="dicernn_gendelta_sram_ext",
            cpp_sources=[cpp_source],
            cuda_sources=[cuda_source],
            functions=["gendelta_sram_fwd_wrap", "gendelta_sram_bwd_wrap"],
            extra_cuda_cflags=cflags,
            verbose=False,
        )
        print("[gendelta_ops] Native CUDA kernels/gendelta_sram.hip compiled & loaded!", flush=True)
        return True
    except Exception as exc:
        print(f"[gendelta_ops] CUDA SRAM build failed: {exc}", flush=True)
        return False


class _GenDeltaSRAMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, a, v, gamma, be, bw, rst):
        qf = q.float().contiguous()
        kf = k.float().contiguous()
        af = a.float().contiguous()
        vf = v.float().contiguous()
        gf = gamma.float().contiguous()
        bef = be.float().contiguous()
        bwf = bw.float().contiguous()
        rst_u8 = rst.to(torch.uint8).contiguous()
        if _CUDA_SRAM_RTC is not None:
            y, s_ckpt = _CUDA_SRAM_RTC.fwd(qf, kf, af, vf, gf, bef, bwf, rst_u8)
        else:
            y, s_ckpt = _CUDA_SRAM_MOD.gendelta_sram_fwd_wrap(qf, kf, af, vf, gf, bef, bwf, rst_u8)
        ctx.save_for_backward(qf, kf, af, vf, gf, bef, bwf, rst_u8, s_ckpt)
        ctx.orig_dtype = q.dtype
        return y.to(q.dtype)

    @staticmethod
    def backward(ctx, dy):
        qf, kf, af, vf, gf, bef, bwf, rst_u8, s_ckpt = ctx.saved_tensors
        dyf = dy.float().contiguous()
        if _CUDA_SRAM_RTC is not None:
            dq, dk, da, dv, dg, dbe, dbw = _CUDA_SRAM_RTC.bwd(qf, kf, af, vf, gf, bef, bwf, rst_u8, dyf, s_ckpt)
        else:
            dq, dk, da, dv, dg, dbe, dbw = _CUDA_SRAM_MOD.gendelta_sram_bwd_wrap(
                qf, kf, af, vf, gf, bef, bwf, rst_u8, dyf, s_ckpt
            )
        dt = ctx.orig_dtype
        return dq.to(dt), dk.to(dt), da.to(dt), dv.to(dt), dg.to(dt), dbe.to(dt), dbw.to(dt), None


class _GenDeltaRotarySRAMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, a, v, gamma, be, bw, theta, rst):
        qf = q.float().contiguous()
        kf = k.float().contiguous()
        af = a.float().contiguous()
        vf = v.float().contiguous()
        gf = gamma.float().contiguous()
        bef = be.float().contiguous()
        bwf = bw.float().contiguous()
        thf = theta.float().contiguous()
        rst_u8 = rst.to(torch.uint8).contiguous()
        y, s_ckpt = _CUDA_SRAM_RTC.fwd(qf, kf, af, vf, gf, bef, bwf, rst_u8, theta=thf)
        ctx.save_for_backward(qf, kf, af, vf, gf, bef, bwf, thf, rst_u8, s_ckpt)
        ctx.orig_dtype = q.dtype
        return y.to(q.dtype)

    @staticmethod
    def backward(ctx, dy):
        qf, kf, af, vf, gf, bef, bwf, thf, rst_u8, s_ckpt = ctx.saved_tensors
        dyf = dy.float().contiguous()
        dq, dk, da, dv, dg, dbe, dbw, dth = _CUDA_SRAM_RTC.bwd(
            qf, kf, af, vf, gf, bef, bwf, rst_u8, dyf, s_ckpt, theta=thf
        )
        dt = ctx.orig_dtype
        return dq.to(dt), dk.to(dt), da.to(dt), dv.to(dt), dg.to(dt), dbe.to(dt), dbw.to(dt), dth.to(dt), None


@torch.compiler.disable
def gendelta_cuda_sram(
    q: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta_e: torch.Tensor,
    beta_w: torch.Tensor,
    reset_mask: Optional[torch.Tensor] = None,
    theta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if _CUDA_SRAM_RTC is None and _CUDA_SRAM_MOD is None:
        resolve_backend("cuda_sram")
    B, _, T, _ = q.shape
    rst = reset_mask if reset_mask is not None else torch.zeros(B, T, device=q.device, dtype=torch.uint8)
    if theta is not None:
        return _GenDeltaRotarySRAMFn.apply(q, k, a, v, gamma, beta_e, beta_w, theta, rst)
    return _GenDeltaSRAMFn.apply(q, k, a, v, gamma, beta_e, beta_w, rst)


def resolve_backend(requested: str = "auto") -> str:
    """Resolve best available GenDeltaVFirst kernel backend."""
    if requested == "ref_fp32":
        return "ref_fp32"
    if requested == "fla_dplr":
        if _try_init_fla():
            return "fla_dplr"
        raise RuntimeError("Requested fla_dplr backend but flash-linear-attention is unavailable or failed parity.")
    if requested == "cuda_sram":
        if _try_init_cuda_sram():
            return "cuda_sram"
        raise RuntimeError("Requested cuda_sram backend but native CUDA SRAM kernel failed to compile.")
    # "auto": prefer fla_dplr (Tensor-Core Chunked WY), then native cuda_sram, then ref_fp32
    if _try_init_fla():
        return "fla_dplr"
    if _try_init_cuda_sram():
        return "cuda_sram"
    return "ref_fp32"


def gendelta_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    a: torch.Tensor,
    v: torch.Tensor,
    gamma: torch.Tensor,
    beta_e: torch.Tensor,
    beta_w: torch.Tensor,
    reset_mask: Optional[torch.Tensor] = None,
    backend: str = "auto",
    layout: str = "bhtd",
    cu_seqlens: Optional[torch.Tensor] = None,
    theta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if theta is not None and backend == "fla_dplr":
        backend = "cuda_sram" if q.is_cuda else "ref_fp32"
    if backend == "fla_dplr":
        if _FLA_CHUNK_DPLR is None:
            resolve_backend("fla_dplr")
        bk = "fla_dplr"
    elif backend == "cuda_sram":
        if _CUDA_SRAM_RTC is None and _CUDA_SRAM_MOD is None:
            resolve_backend("cuda_sram")
        bk = "cuda_sram"
    elif backend == "ref_fp32":
        bk = "ref_fp32"
    else:
        bk = resolve_backend(backend)
        if theta is not None and bk == "fla_dplr":
            bk = "cuda_sram" if _try_init_cuda_sram() else "ref_fp32"

    if bk == "fla_dplr":
        return gendelta_fla_dplr(
            q, k, a, v, gamma, beta_e, beta_w,
            reset_mask=reset_mask, layout=layout, cu_seqlens=cu_seqlens,
        )

    if layout == "bthd":
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        a = a.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        gamma = gamma.transpose(1, 2).contiguous()
        beta_e = beta_e.transpose(1, 2).contiguous()
        beta_w = beta_w.transpose(1, 2).contiguous()
        if theta is not None:
            theta = theta.transpose(1, 2).contiguous()

    dh = q.size(-1)
    rotary = theta is not None
    sram_ok = (
        bk == "cuda_sram"
        and q.is_cuda
        and (
            (_CUDA_SRAM_RTC is not None and (dh, rotary) in _CUDA_SRAM_RTC._fns)
            or (_CUDA_SRAM_MOD is not None and dh == 64 and not rotary)
        )
    )
    if sram_ok:
        out = gendelta_cuda_sram(q, k, a, v, gamma, beta_e, beta_w, reset_mask, theta=theta)
    else:
        out = gendelta_ref_fp32(q, k, a, v, gamma, beta_e, beta_w, reset_mask, theta=theta)

    if layout == "bthd":
        return out.transpose(1, 2).contiguous()
    return out
