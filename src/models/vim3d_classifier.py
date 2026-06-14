
from __future__ import annotations

from typing import Literal, Tuple, Union

import torch
from torch import nn

from .vim3d import (
    BidirVimBlock,
    PatchEmbed3D,
    _triple,
    build_3d_sinusoidal_pos_embed,
)


class VisionMamba3DClassifier(nn.Module):
    """KL-grade classifier dùng Vision Mamba 3D encoder (random init).

    Pipeline:
        volume (B,1,D,H,W)
            → PatchEmbed3D            → tokens (B, N, E)
            → + sinusoidal pos_embed  → tokens (B, N, E)
            → BidirVimBlock × depth   → tokens (B, N, E)
            → encoder_norm + pool     → features (B, E)
            → head (LN+Dropout+Linear)→ logits (B, num_classes)
    """

    def __init__(
        self,
        *,
        volume_size: Tuple[int, int, int] = (120, 160, 160),
        patch_size: Tuple[int, int, int] = (12, 16, 16),
        in_channels: int = 1,
        num_classes: int = 5,
        encoder_dim: int = 192,        # ViM Tiny (paper); Small=384
        encoder_depth: int = 12,        # number of BidirVimBlocks
        head_dropout: float = 0.2,
        drop_path_rate: float = 0.1,    # stochastic depth max rate (ramps up by block)
        mamba_backend: Literal["auto", "mamba_ssm", "fallback"] = "auto",
        allow_debug_fallback: bool = False,
        pool: Literal["mean", "max"] = "mean",
    ) -> None:
        super().__init__()
        volume_size = _triple(volume_size)
        patch_size = _triple(patch_size)

        # Validate divisibility 
        if any(v % p != 0 for v, p in zip(volume_size, patch_size)):
            raise ValueError(
                f"volume_size {volume_size} phải chia hết cho patch_size {patch_size}"
            )

        self.volume_size = volume_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.encoder_dim = encoder_dim
        self.encoder_depth = encoder_depth
        self.pool = pool

        #  A. Patch Embedding 
        self.patch_embed = PatchEmbed3D(volume_size, patch_size, in_channels, encoder_dim)
        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches

        #  B. Position Embedding 3D (sinusoidal, KHÔNG học) 
        # Khác classifier3d.py: ở đó dùng nn.Parameter (learnable, init zeros)
        # Ở đây dùng register_buffer cho sinusoidal — stable hơn khi train scratch
        pos_embed = build_3d_sinusoidal_pos_embed(encoder_dim, self.grid_size)
        self.register_buffer("pos_embed", pos_embed)

        #  C. Stack Bidirectional ViM Blocks
        # Stochastic depth rate ramps linearly over depth (DeiT/ViM convention).
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, encoder_depth)]
        self.encoder_blocks = nn.ModuleList([
            BidirVimBlock(
                dim=encoder_dim,
                backend=mamba_backend,
                allow_debug_fallback=allow_debug_fallback,
                drop_path=dpr[i],
            )
            for i in range(encoder_depth)
        ])
        # Lưu backend từ block đầu tiên (để inspection / log)
        self.encoder_backend = (
            self.encoder_blocks[0].backend if self.encoder_blocks else mamba_backend
        )

        #  D. Output Norm trước pool — chuẩn ViT/DeiT
        self.encoder_norm = nn.LayerNorm(encoder_dim)

        #  E. Classification Head 
        # Cấu trúc y hệt classifier3d.py: LayerNorm → Dropout → Linear
        self.head = nn.Sequential(
            nn.LayerNorm(encoder_dim),
            nn.Dropout(head_dropout),
            nn.Linear(encoder_dim, num_classes),
        )

        self.initialize_weights()

    def initialize_weights(self) -> None:
        """Init weights theo paper (ViT/DeiT scheme + GPT-2 style cho transformer).

        Khác classifier3d.py:
          - classifier3d.py dùng xavier_uniform cho Linear
          - ở đây dùng trunc_normal_ (chuẩn ViM/DeiT) để gradient flow tốt hơn
            cho deep stack of SSM blocks
        """
        # pos_embed là buffer sinusoidal cố định, không cần init
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.Conv3d, nn.Conv1d)):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_features(self, volume: torch.Tensor) -> torch.Tensor:
        """Encode volume → 1 vector feature (B, encoder_dim)."""
        tokens = self.patch_embed(volume)            # (B, N, E)
        tokens = tokens + self.pos_embed             # broadcast (1,N,E) → (B,N,E)

        for block in self.encoder_blocks:
            tokens = block(tokens)                    # (B, N, E)

        tokens = self.encoder_norm(tokens)
        if self.pool == "mean":
            return tokens.mean(dim=1)                 # (B, E)
        if self.pool == "max":
            return tokens.max(dim=1).values
        raise ValueError(f"Unknown pool type: {self.pool}")

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        """Volume → KL-grade logits (B, num_classes)."""
        features = self.forward_features(volume)
        return self.head(features)

    # Param group helpers — dùng cho optimizer 2 nhóm lr (encoder vs head)
    # API y hệt classifier3d.py để training script tương thích

    def encoder_parameters(self):
        """Mọi params trừ head — encoder backbone."""
        for name, parameter in self.named_parameters():
            if not name.startswith("head."):
                yield parameter

    def head_parameters(self):
        yield from self.head.parameters()


def build_vim3d_classifier(**kwargs) -> VisionMamba3DClassifier:
    """Factory — consistent with build_mae3d_classifier pattern.

    Key safety kwarg: allow_debug_fallback=True enables DebugFallbackBidirSSM
    for Windows/CPU smoke tests.  Default (False) requires mamba_ssm.
    """
    return VisionMamba3DClassifier(**kwargs)