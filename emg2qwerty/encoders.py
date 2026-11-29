"""Sequence encoders for the generic EMG -> CTC model (`EMGCTCModule`).

Every encoder here takes features of shape (T, N, num_features) plus optional
per-item lengths (N,) and returns (T', N, out_features). Encoders expose:

  * ``out_features``       -- feature size of the output.
  * ``length_preserving``  -- True if T' == T (needed for chunked inference).

Added for the ECE C247A final project on top of the original emg2qwerty code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from emg2qwerty.modules import TDSConvEncoder


def _padding_mask(lengths: torch.Tensor | None, T: int, device) -> torch.Tensor | None:
    """(N, T) bool mask that is True on padded frames."""
    if lengths is None:
        return None
    steps = torch.arange(T, device=device)[None, :]
    return steps >= lengths.to(device)[:, None]


# --------------------------------------------------------------------------- #
# Baseline TDS (wrapped so it plugs into the generic module)
# --------------------------------------------------------------------------- #
class TDSEncoder(nn.Module):
    length_preserving = False

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()
        self.tds = TDSConvEncoder(num_features, block_channels, kernel_width)
        self.out_features = num_features

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None):
        return self.tds(x)


# --------------------------------------------------------------------------- #
# Recurrent encoders: vanilla RNN / LSTM / GRU, uni- or bi-directional
# --------------------------------------------------------------------------- #
class RNNEncoder(nn.Module):
    length_preserving = True
    _RNN = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(
        self,
        num_features: int,
        rnn_type: str = "lstm",
        hidden_size: int = 256,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.2,
        input_proj: int | None = None,
    ) -> None:
        super().__init__()
        assert rnn_type in self._RNN, f"Unknown rnn_type {rnn_type}"
        in_size = num_features
        self.input_proj: nn.Module = nn.Identity()
        if input_proj:
            self.input_proj = nn.Sequential(
                nn.Linear(num_features, input_proj), nn.ReLU(), nn.Dropout(dropout)
            )
            in_size = input_proj

        kwargs = dict(
            input_size=in_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        if rnn_type == "rnn":
            kwargs["nonlinearity"] = "tanh"
        self.rnn = self._RNN[rnn_type](**kwargs)
        self.out_features = hidden_size * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(self.out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None):
        T = x.shape[0]
        x = self.input_proj(x)
        if lengths is not None and bool((lengths < T).any()):
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.clamp(min=1).cpu(), enforce_sorted=False
            )
            out, _ = self.rnn(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, total_length=T)
        else:
            out, _ = self.rnn(x)
        return self.norm(self.dropout(out))


# --------------------------------------------------------------------------- #
# CNN + RNN hybrid: TDS convolutional blocks followed by an RNN
# --------------------------------------------------------------------------- #
class TDSRNNEncoder(nn.Module):
    length_preserving = False

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24),
        kernel_width: int = 32,
        rnn_type: str = "lstm",
        hidden_size: int = 256,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.tds = TDSConvEncoder(num_features, block_channels, kernel_width)
        self.rnn = RNNEncoder(
            num_features,
            rnn_type=rnn_type,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )
        self.out_features = self.rnn.out_features

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None):
        T_in = x.shape[0]
        x = self.tds(x)
        if lengths is not None:
            lengths = lengths - (T_in - x.shape[0])
        return self.rnn(x, lengths)


# --------------------------------------------------------------------------- #
# Transformer and Conformer encoders
# --------------------------------------------------------------------------- #
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 20000) -> None:
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(pos * div)
        pe[:, 0, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (T, N, d)
        return x + self.pe[: x.shape[0]]


class TransformerEncoder(nn.Module):
    """Pre-LN Transformer encoder. Optional depthwise conv before the stack
    injects local (relative) position information."""

    length_preserving = True

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        conv_kernel: int = 0,
        positional_encoding: bool = True,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(num_features, d_model)
        self.local_conv = None
        if conv_kernel > 0:
            self.local_conv = nn.Conv1d(
                d_model, d_model, conv_kernel, padding=conv_kernel // 2, groups=d_model
            )
        self.pos = SinusoidalPositionalEncoding(d_model) if positional_encoding else None
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward,
            dropout,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.out_features = d_model

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None):
        T = x.shape[0]
        mask = _padding_mask(lengths, T, x.device)
        x = self.in_proj(x)
        if self.local_conv is not None:
            if mask is not None:
                x = x.masked_fill(mask.T.unsqueeze(-1), 0.0)
            # (T, N, d) -> (N, d, T) -> conv -> (T, N, d)
            x = x + self.local_conv(x.permute(1, 2, 0))[..., :T].permute(2, 0, 1)
        if self.pos is not None:
            x = self.pos(x)
        x = self.encoder(self.drop(x), src_key_padding_mask=mask)
        return self.norm(x)


class _FeedForward(nn.Module):
    def __init__(self, d: int, mult: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d * mult, d),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class _ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):  # x: (T, N, d), mask: (N, T) or None
        T = x.shape[0]
        y = self.norm(x)
        if mask is not None:
            y = y.masked_fill(mask.T.unsqueeze(-1), 0.0)
        y = y.permute(1, 2, 0)  # (N, d, T)
        y = nn.functional.glu(self.pw1(y), dim=1)
        y = self.dw(y)[..., :T]
        y = self.pw2(nn.functional.silu(self.bn(y)))
        return self.drop(y.permute(2, 0, 1))


class ConformerBlock(nn.Module):
    def __init__(
        self, d: int, nhead: int, ff_mult: int, conv_kernel: int, dropout: float
    ) -> None:
        super().__init__()
        self.ff1 = _FeedForward(d, ff_mult, dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = _ConvModule(d, conv_kernel, dropout)
        self.ff2 = _FeedForward(d, ff_mult, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, mask):
        x = x + 0.5 * self.ff1(x)
        y = self.attn_norm(x)
        y, _ = self.attn(y, y, y, key_padding_mask=mask, need_weights=False)
        x = x + self.attn_drop(y)
        x = x + self.conv(x, mask)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class ConformerEncoder(nn.Module):
    length_preserving = True

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        ff_mult: int = 4,
        conv_kernel: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(num_features, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(d_model, nhead, ff_mult, conv_kernel, dropout)
                for _ in range(num_layers)
            ]
        )
        self.out_features = d_model

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None):
        mask = _padding_mask(lengths, x.shape[0], x.device)
        x = self.drop(self.pos(self.in_proj(x)))
        for block in self.blocks:
            x = block(x, mask)
        return x
