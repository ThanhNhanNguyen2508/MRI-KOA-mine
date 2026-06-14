"""
src/models/vim3d.py
====================
Building blocks cho Vision Mamba 3D (Task 1 — Train from Scratch).

Phần MỚI dựa trên paper "Vision Mamba" + Vim-main:
  - build_3d_sinusoidal_pos_embed   : pos embed factorized theo (D, H, W)
  - BidirVimBlock                    : block bidirectional thay cho MambaBlock 1 chiều
  - DropPath                          : stochastic depth (regularization)

KHÁC BIỆT vs MambaBlock của mae3d.py:
  
- mae3d.MambaBlock   : norm + 1 chiều SSM + MLP   (kiểu ViT block)  
= vim3d.BidirVimBlock: norm + 2 chiều SSM (fwd + bwd.flip), pure SSM

"""

from __future__ import annotations

import math
from typing import Literal, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn


def _triple(value: Union[int, Tuple[int, int, int]]) -> Tuple[int, int, int]:
    """Helper: chuyển int → (int,int,int). Y hệt mae3d.py để pattern nhất quán."""
    if isinstance(value, tuple):
        return value
    return (value, value, value)


# 1. PatchEmbed3D
#    (Conv3d, kernel=stride=patch_size, non-overlapping patches)

class PatchEmbed3D(nn.Module):
    """3D volume → flattened patch tokens.

    Input : (B, C, D, H, W)
    Output: (B, N, embed_dim)   với N = (D/pd) * (H/ph) * (W/pw)
    """

    def __init__(
        self,
        volume_size: Tuple[int, int, int],
        patch_size: Tuple[int, int, int],
        in_channels: int,
        embed_dim: int,
    ) -> None:
        super().__init__()
        self.volume_size = volume_size
        self.patch_size = patch_size
        self.grid_size = tuple(v // p for v, p in zip(volume_size, patch_size))
        self.num_patches = self.grid_size[0] * self.grid_size[1] * self.grid_size[2]
        self.proj = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        tokens = self.proj(volume)              # (B, E, gD, gH, gW)
        return tokens.flatten(2).transpose(1, 2)  # (B, N, E)


# 2. 3D Sinusoidal Position Embedding — MỚI cho ViM 3D
#
#    Lý do dùng sinusoidal thay vì learnable Parameter (như mae3d.py):
#      - Train from scratch với data y tế ít → fixed pos embed ổn định hơn
#      - Factorized theo 3 trục giúp model bắt được spatial structure 3D
#      - Không tốn tham số (vì là buffer, không gradient)

def build_3d_sinusoidal_pos_embed(
    embed_dim: int,
    grid_size: Tuple[int, int, int],
) -> torch.Tensor:
    """Tạo position embedding 3D dạng sinusoidal, factorized theo (D, H, W).

    Mỗi trục dùng (embed_dim // 3) chiều, phần dư cho trục W.
    Trả về tensor shape (1, gD*gH*gW, embed_dim) — sẵn sàng cộng vào tokens.
    """
    assert embed_dim % 6 == 0, (
        f"embed_dim must be divisible by 6 for 3D sinusoidal PE, got {embed_dim}. "
        f"Default dims 192 and 384 both satisfy this."
    )
    gD, gH, gW = grid_size
    dim_per_axis = embed_dim // 3      # guaranteed even since embed_dim % 6 == 0
    dim_d = dim_per_axis
    dim_h = dim_per_axis
    dim_w = embed_dim - dim_d - dim_h  # == dim_per_axis; handles remainder cleanly

    def _sincos_1d(length: int, dim: int) -> torch.Tensor:
        """Sinusoidal PE chuẩn cho 1 trục."""
        assert dim % 2 == 0, f"dim ({dim}) phải chẵn"
        pos = torch.arange(length, dtype=torch.float32)
        inv_freq = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / dim)
        )
        pe = torch.zeros(length, dim)
        pe[:, 0::2] = torch.sin(pos[:, None] * inv_freq[None, :])
        pe[:, 1::2] = torch.cos(pos[:, None] * inv_freq[None, :])
        return pe

    pe_d = _sincos_1d(gD, dim_d)   # (gD, dim_d)
    pe_h = _sincos_1d(gH, dim_h)   # (gH, dim_h)
    pe_w = _sincos_1d(gW, dim_w)   # (gW, dim_w)

    # Broadcast về cùng grid 3D rồi concat trên feature dim
    pe_d = pe_d[:, None, None, :].expand(gD, gH, gW, dim_d)
    pe_h = pe_h[None, :, None, :].expand(gD, gH, gW, dim_h)
    pe_w = pe_w[None, None, :, :].expand(gD, gH, gW, dim_w)

    pe = torch.cat([pe_d, pe_h, pe_w], dim=-1)        # (gD, gH, gW, embed_dim)
    pe = pe.reshape(gD * gH * gW, embed_dim)           # (N, embed_dim)
    return pe.unsqueeze(0)                              # (1, N, embed_dim)


# 3. SSM Mixer
#
# SAFETY POLICY (mirrors MAE_pretrain-finetune/vim3d_true_encoder.py):
#   Official training:  backend != "fallback", allow_debug_fallback=False (default)
#                       → raises RuntimeError if mamba_ssm is not installed.
#   Debug/smoke only:   allow_debug_fallback=True (set via --allow-debug-fallback or --synthetic)
#                       → uses DebugFallbackBidirSSM; WARNING printed on every forward.
#                       → Results have NO scientific validity.

class DebugFallbackBidirSSM(nn.Module):
    """Conv1d approximation — NOT true Mamba SSM.

    Only for Windows/CPU shape/smoke checks when allow_debug_fallback=True.
    Prints a WARNING on every forward pass as a reminder.
    DO NOT use for any real experiment.
    """

    def __init__(self, dim: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim * 2)
        self.depthwise = nn.Conv1d(
            dim, dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        print(
            "WARNING: DebugFallbackBidirSSM forward — this is NOT true Mamba. "
            "Do NOT use for real experiments.",
            flush=True,
        )
        signal, gate = self.in_proj(x).chunk(2, dim=-1)
        signal = self.depthwise(signal.transpose(1, 2)).transpose(1, 2)
        return self.out_proj(F.silu(signal) * torch.sigmoid(gate))


def _build_ssm_mixer(
    dim: int,
    backend: Literal["auto", "mamba_ssm", "fallback"],
    *,
    allow_debug_fallback: bool = False,
):
    """Create one directional SSM mixer. Returns (module, resolved_backend_name).

    Policy:
      backend="mamba_ssm" → require mamba_ssm; fail if unavailable.
      backend="fallback"  → require allow_debug_fallback=True; fail otherwise.
      backend="auto"      → try mamba_ssm first; if unavailable and
                            allow_debug_fallback=True use DebugFallback; else fail.
    """
    if backend == "fallback":
        if not allow_debug_fallback:
            raise RuntimeError(
                "backend='fallback' (DebugFallbackBidirSSM) is NOT true Mamba and "
                "may only be used for debug/shape checks.\n"
                "Pass --allow-debug-fallback or --synthetic to opt in explicitly."
            )
        return DebugFallbackBidirSSM(dim), "fallback"

    # backend in {"auto", "mamba_ssm"}
    try:
        from mamba_ssm import Mamba
        return Mamba(d_model=dim, d_state=16, d_conv=4, expand=2), "mamba_ssm"
    except Exception as exc:
        if not allow_debug_fallback:
            raise RuntimeError(
                "mamba_ssm not found. Install it on Linux/Kaggle for real training:\n"
                "  pip install mamba-ssm causal-conv1d\n"
                "For shape-only smoke checks on Windows/CPU, pass --allow-debug-fallback "
                "or --synthetic."
            ) from exc
        import warnings
        warnings.warn(
            "mamba_ssm not available — falling back to DebugFallbackBidirSSM. "
            "Results are NOT scientifically valid. Use only for debug/smoke/shape checks.",
            RuntimeWarning,
            stacklevel=3,
        )
        return DebugFallbackBidirSSM(dim), "fallback"


# 4. DropPath — Stochastic depth

class DropPath(nn.Module):
    """Drop entire residual paths trong batch với probability p.

    Tăng dần theo depth → block sau drop nhiều hơn block trước.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        # Mask theo batch dim, broadcast các dim còn lại
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep, device=x.device)) / keep
        return x * mask


# 5. BidirVimBlock — Bidirectional Vision Mamba Block
#
#    Lý thuyết (paper Algo 1, view BLOCK level):
#         norm(x) → SSM_forward + SSM_backward.flip → x + residual
#    Mỗi `mamba_ssm.Mamba` đã chứa internal:
#         in_proj → Conv1d depthwise → selective_scan (S6) → out_proj
#    Nên ở block-level chỉ cần norm + 2 hướng + residual.
#    Pattern giống mae3d.MambaBlock (norm + mixer + residual) NHƯNG có 2 mixer:
#      - ssm_fwd : process sequence theo chiều 0 → N
#      - ssm_bwd : process sequence theo chiều N → 0 (qua flip)

class BidirVimBlock(nn.Module):
    """Bidirectional ViM block.

    Args:
        dim                : hidden dim of tokens (= embed_dim of patch embed)
        backend            : "auto" / "mamba_ssm" / "fallback"
        drop_path          : stochastic depth drop probability for this block
        allow_debug_fallback: if True, permit DebugFallbackBidirSSM when mamba_ssm
                              is unavailable.  False by default — official training
                              must NOT silently fall back to a non-SSM kernel.
    """

    def __init__(
        self,
        dim: int,
        backend: Literal["auto", "mamba_ssm", "fallback"] = "auto",
        drop_path: float = 0.0,
        allow_debug_fallback: bool = False,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        # Two independent SSMs, one per direction.
        self.ssm_fwd, self.backend = _build_ssm_mixer(
            dim, backend, allow_debug_fallback=allow_debug_fallback
        )
        self.ssm_bwd, _ = _build_ssm_mixer(
            dim, self.backend, allow_debug_fallback=allow_debug_fallback
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, dim)
        residual = x
        h = self.norm(x)

        # Hướng forward: scan sequence từ token 0 → token N-1
        y_fwd = self.ssm_fwd(h)

        # Hướng backward: flip → scan → flip lại để align về thứ tự gốc
        y_bwd = self.ssm_bwd(h.flip(dims=(1,))).flip(dims=(1,))

        # Merge 2 hướng (sum) + residual
        return residual + self.drop_path(y_fwd + y_bwd)