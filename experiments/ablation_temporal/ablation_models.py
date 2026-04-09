from __future__ import annotations

"""三种时序模块的统一模型封装。

唯一核心变量是 temporal head：
- mstcn：纯 MS-TCN
- mstcn_transformer：MS-TCN + Transformer
- mstcn_mamba：MS-TCN + Mamba-style block
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ablation_common import SUPPORTED_MODEL_TYPES
from ablation_runtime import MSBlock


class IdentityTemporalHead(nn.Module):
    """纯 MS-TCN 实验使用的恒等头，不再增加额外时序模块。"""

    def forward(self, x):
        return x


class TransformerTemporalHead(nn.Module):
    """在 MS-TCN 后接轻量 Transformer 编码器。"""

    def __init__(self, channels: int, d_model: int, nhead: int, nlayers: int):
        super().__init__()
        self.proj_in = nn.Conv1d(channels, d_model, 1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.tf = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.proj_out = nn.Conv1d(d_model, channels, 1)

    def forward(self, x):
        """输入输出都保持 [B, C, T] 形状。"""
        z = self.proj_in(x).transpose(1, 2)
        z = self.tf(z)
        return self.proj_out(z.transpose(1, 2))


class MinimalMambaBlock(nn.Module):
    """
    最小可运行的 Mamba-style selective state block。

    注意：
    这不是官方外部 `mamba_ssm` 实现，而是一个自包含、可运行、便于复现的轻量近似版本，
    目的是在不增加额外依赖的前提下完成时序模块消融。
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dt_proj = nn.Linear(d_model, d_model)
        self.b_proj = nn.Linear(d_model, d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.a_log = nn.Parameter(torch.zeros(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """按时间步递推状态，并把输出残差回原输入。"""
        residual = x
        x_norm = self.norm(x)
        x_main, x_gate = self.in_proj(x_norm).chunk(2, dim=-1)
        x_main = F.silu(x_main)
        x_conv = self.dw_conv(x_main.transpose(1, 2)).transpose(1, 2)

        dt = F.softplus(self.dt_proj(x_conv))
        b = torch.tanh(self.b_proj(x_conv))
        c = torch.sigmoid(self.c_proj(x_conv))
        gate = torch.sigmoid(x_gate)

        batch, seq_len, dim = x_conv.shape
        state = x_conv.new_zeros(batch, dim)
        a = -torch.exp(self.a_log).view(1, dim)
        outputs = []
        for t in range(seq_len):
            decay = torch.exp(a * dt[:, t, :])
            state = decay * state + (1.0 - decay) * b[:, t, :]
            y_t = c[:, t, :] * state
            outputs.append(y_t.unsqueeze(1))

        y = torch.cat(outputs, dim=1)
        y = self.out_proj(y * gate)
        return residual + self.dropout(y)


class MambaTemporalHead(nn.Module):
    """在 MS-TCN 后接若干层 Mamba-style block。"""

    def __init__(self, channels: int, d_model: int, nlayers: int, dropout: float = 0.1):
        super().__init__()
        self.proj_in = nn.Conv1d(channels, d_model, 1)
        self.layers = nn.ModuleList([MinimalMambaBlock(d_model, dropout=dropout) for _ in range(nlayers)])
        self.proj_out = nn.Conv1d(d_model, channels, 1)

    def forward(self, x):
        """输入输出都保持 [B, C, T] 形状。"""
        z = self.proj_in(x).transpose(1, 2)
        for layer in self.layers:
            z = layer(z)
        return self.proj_out(z.transpose(1, 2))


class TemporalAblationModel(nn.Module):
    """统一的时序消融模型骨架。"""

    def __init__(
        self,
        model_type: str,
        in_dim: int,
        n_classes: int,
        channels: int = 128,
        n_blocks: int = 8,
        dropout: float = 0.1,
        transformer_d_model: int = 128,
        transformer_nhead: int = 4,
        transformer_layers: int = 2,
        mamba_d_model: int = 128,
        mamba_layers: int = 2,
    ):
        super().__init__()
        if model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"unsupported model_type={model_type}")

        self.model_type = model_type
        self.stem = nn.Conv1d(in_dim, channels, 1)
        self.tcn = nn.Sequential(
            *[MSBlock(channels, channels, ks=3, dilations=(1, 2, 4, 8), dropout=dropout) for _ in range(n_blocks)]
        )

        if model_type == "mstcn":
            self.temporal_head = IdentityTemporalHead()
        elif model_type == "mstcn_transformer":
            self.temporal_head = TransformerTemporalHead(
                channels=channels,
                d_model=transformer_d_model,
                nhead=transformer_nhead,
                nlayers=transformer_layers,
            )
        else:
            self.temporal_head = MambaTemporalHead(
                channels=channels,
                d_model=mamba_d_model,
                nlayers=mamba_layers,
                dropout=dropout,
            )

        self.head = nn.Conv1d(channels, n_classes, 1)

    def forward(self, x):
        """接收 [B, T, F]，返回 [B, T, C]。"""
        x = x.transpose(1, 2)
        h = self.stem(x)
        h = self.tcn(h)
        h = self.temporal_head(h)
        return self.head(h).transpose(1, 2)


def build_ablation_model(model_type: str, in_dim: int, n_classes: int, cfg) -> TemporalAblationModel:
    """根据配置构建三种候选模型之一。"""
    return TemporalAblationModel(
        model_type=model_type,
        in_dim=in_dim,
        n_classes=n_classes,
        channels=cfg.tcn_channels,
        n_blocks=cfg.tcn_blocks,
        dropout=cfg.dropout,
        transformer_d_model=cfg.transformer_d_model,
        transformer_nhead=cfg.transformer_nhead,
        transformer_layers=cfg.transformer_layers,
        mamba_d_model=cfg.mamba_d_model,
        mamba_layers=cfg.mamba_layers,
    )


def count_parameters(model: nn.Module) -> int:
    """统计模型总参数量。"""
    return sum(param.numel() for param in model.parameters())
