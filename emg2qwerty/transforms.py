# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torchaudio


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class Lambda:
    """Applies a custom lambda function as a transform.

    Args:
        lambd (lambda): Lambda to wrap within.
    """

    lambd: Transform[Any, Any]

    def __call__(self, data: Any) -> Any:
        return self.lambd(data)


@dataclass
class ForEach:
    """Applies the provided ``transform`` over each item of a batch
    independently. By default, assumes the input is of shape (T, N, ...).

    Args:
        transform (Callable): The transform to apply to each batch item of
            the input tensor.
        batch_dim (int): The bach dimension, i.e., the dim along which to
            unstack/unbind the input tensor prior to mapping over
            ``transform`` and restacking. (default: 1)
    """

    transform: Transform[torch.Tensor, torch.Tensor]
    batch_dim: int = 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.transform(t) for t in tensor.unbind(self.batch_dim)],
            dim=self.batch_dim,
        )


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


@dataclass
class RandomBandRotation:
    """Applies band rotation augmentation by shifting the electrode channels
    by an offset value randomly chosen from ``offsets``. By default, assumes
    the input is of shape (..., C).

    NOTE: If the input is 3D with batch dim (TNC), then this transform
    applies band rotation for all items in the batch with the same offset.
    To apply different rotations each batch item, use the ``ForEach`` wrapper.

    Args:
        offsets (list): List of integers denoting the offsets by which the
            electrodes are allowed to be shift. A random offset from this
            list is chosen for each application of the transform.
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    offsets: Sequence[int] = (-1, 0, 1)
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        offset = np.random.choice(self.offsets) if len(self.offsets) > 0 else 0
        return tensor.roll(offset, dims=self.channel_dim)


@dataclass
class TemporalAlignmentJitter:
    """Applies a temporal jittering augmentation that randomly jitters the
    alignment of left and right EMG data by up to ``max_offset`` timesteps.
    The input must be of shape (T, ...).

    Args:
        max_offset (int): The maximum amount of alignment jittering in terms
            of number of timesteps.
        stack_dim (int): The dimension along which the left and right data
            are stacked. See ``ToTensor()``. (default: 1)
    """

    max_offset: int
    stack_dim: int = 1

    def __post_init__(self) -> None:
        assert self.max_offset >= 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[self.stack_dim] == 2
        left, right = tensor.unbind(self.stack_dim)

        offset = np.random.randint(-self.max_offset, self.max_offset + 1)
        if offset > 0:
            left = left[offset:]
            right = right[:-offset]
        if offset < 0:
            left = left[:offset]
            right = right[-offset:]

        return torch.stack([left, right], dim=self.stack_dim)


@dataclass
class LogSpectrogram:
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16

    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)  # (T, ..., C) -> (..., C, T)
        spec = self.spectrogram(x)  # (..., C, freq, T)
        logspec = torch.log10(spec + 1e-6)  # (..., C, freq, T)
        return logspec.movedim(-1, 0)  # (T, ..., C, freq)


@dataclass
class SpecAugment:
    """Applies time and frequency masking as per the paper
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
    Recognition, Park et al" (https://arxiv.org/abs/1904.08779).

    Args:
        n_time_masks (int): Maximum number of time masks to apply,
            uniformly sampled from 0. (default: 0)
        time_mask_param (int): Maximum length of each time mask,
            uniformly sampled from 0. (default: 0)
        iid_time_masks (int): Whether to apply different time masks to
            each band/channel (default: True)
        n_freq_masks (int): Maximum number of frequency masks to apply,
            uniformly sampled from 0. (default: 0)
        freq_mask_param (int): Maximum length of each frequency mask,
            uniformly sampled from 0. (default: 0)
        iid_freq_masks (int): Whether to apply different frequency masks to
            each band/channel (default: True)
        mask_value (float): Value to assign to the masked columns (default: 0.)
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    iid_time_masks: bool = True
    n_freq_masks: int = 0
    freq_mask_param: int = 0
    iid_freq_masks: bool = True
    mask_value: float = 0.0

    def __post_init__(self) -> None:
        self.time_mask = torchaudio.transforms.TimeMasking(
            self.time_mask_param, iid_masks=self.iid_time_masks
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            self.freq_mask_param, iid_masks=self.iid_freq_masks
        )

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # (T, ..., C, freq) -> (..., C, freq, T)
        x = specgram.movedim(0, -1)

        # Time masks
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            x = self.time_mask(x, mask_value=self.mask_value)

        # Frequency masks
        n_f_masks = np.random.randint(self.n_freq_masks + 1)
        for _ in range(n_f_masks):
            x = self.freq_mask(x, mask_value=self.mask_value)

        # (..., C, freq, T) -> (T, ..., C, freq)
        return x.movedim(-1, 0)


# --------------------------------------------------------------------------- #
# Transforms added for the ECE C247A final project.
# Raw-EMG transforms expect (T, bands=2, C=16) tensors (output of ``ToTensor``);
# spectrogram transforms expect (T, bands, C, freq) (output of ``LogSpectrogram``).
# Every transform is an exact identity at its default arguments and does not
# touch the RNG when disabled, so the baseline pipeline is unchanged.
# --------------------------------------------------------------------------- #


@dataclass
class ChannelMask:
    """Zeroes out electrodes / bands that are *not* kept, to emulate a device
    with fewer electrodes (channel ablation). Applied in train, val and test.

    Args:
        keep_channels: electrode indices (0-15) to keep on every band.
            ``None`` keeps all.
        keep_bands: band indices to keep (0 = left, 1 = right). ``None``
            keeps both.
    """

    keep_channels: Sequence[int] | None = None
    keep_bands: Sequence[int] | None = None

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.keep_channels is None and self.keep_bands is None:
            return tensor
        bands, C = tensor.shape[-2:]
        mask = torch.zeros(bands, C, dtype=tensor.dtype)
        chans = list(range(C)) if self.keep_channels is None else list(self.keep_channels)
        bnds = list(range(bands)) if self.keep_bands is None else list(self.keep_bands)
        for b in bnds:
            mask[b, chans] = 1.0
        return tensor * mask


@dataclass
class Resample:
    """Downsamples raw EMG by an integer ``factor`` with a windowed-sinc
    anti-aliasing filter (sampling-rate study). factor=1 is a no-op."""

    factor: int = 1
    orig_freq: int = 2000

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.factor == 1:
            return tensor
        x = tensor.movedim(0, -1).float()  # (..., T)
        y = torchaudio.functional.resample(
            x, orig_freq=self.orig_freq, new_freq=self.orig_freq // self.factor
        )
        return y.movedim(-1, 0)


@dataclass
class RandomChannelGain:
    """Multiplies every electrode by an i.i.d. log-uniform gain in
    [1/max_gain, max_gain] with probability ``p`` (simulates changes in
    electrode-skin contact impedance between sessions)."""

    max_gain: float = 1.0
    p: float = 0.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or self.max_gain <= 1.0 or np.random.rand() >= self.p:
            return tensor
        log_g = np.log(self.max_gain)
        gains = np.exp(np.random.uniform(-log_g, log_g, size=tensor.shape[1:]))
        return tensor * torch.as_tensor(gains, dtype=tensor.dtype)


@dataclass
class GaussianNoise:
    """Adds white Gaussian noise at a random SNR in [min_snr_db, max_snr_db]
    (relative to each channel's power) with probability ``p``."""

    min_snr_db: float = 10.0
    max_snr_db: float = 30.0
    p: float = 0.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or np.random.rand() >= self.p:
            return tensor
        snr_db = np.random.uniform(self.min_snr_db, self.max_snr_db)
        power = tensor.float().pow(2).mean(dim=0, keepdim=True)
        noise_std = torch.sqrt(power / (10 ** (snr_db / 10)))
        noise = torch.randn(tensor.shape, generator=_torch_gen()) * noise_std
        return tensor + noise.to(tensor.dtype)


@dataclass
class RandomChannelDropout:
    """Zeroes each electrode independently with probability ``drop_prob``
    (applied to a sample with probability ``p``). Encourages redundancy
    across electrodes / robustness to electrode failure."""

    drop_prob: float = 0.0
    p: float = 1.0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0 or np.random.rand() >= self.p:
            return tensor
        keep = np.random.rand(*tensor.shape[1:]) >= self.drop_prob
        return tensor * torch.as_tensor(keep, dtype=tensor.dtype)


@dataclass
class SpecTimeStretch:
    """Stretches the spectrogram along time by a random rate in
    [1 - max_rate, 1 + max_rate] with probability ``p`` (simulates faster or
    slower typing; frequency content is untouched)."""

    max_rate: float = 0.0
    p: float = 0.0

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        if self.p <= 0 or self.max_rate <= 0 or np.random.rand() >= self.p:
            return specgram
        rate = np.random.uniform(1 - self.max_rate, 1 + self.max_rate)
        T = specgram.shape[0]
        new_T = max(2, int(round(T * rate)))
        x = specgram.movedim(0, -1)  # (..., T)
        shape = x.shape
        x = torch.nn.functional.interpolate(
            x.reshape(1, -1, T), size=new_T, mode="linear", align_corners=False
        )
        return x.reshape(*shape[:-1], new_T).movedim(-1, 0)


def _torch_gen() -> torch.Generator:
    # Seed torch noise from numpy so the dataloader worker seeding
    # (pl.seed_everything(workers=True)) keeps runs reproducible.
    g = torch.Generator()
    g.manual_seed(int(np.random.randint(0, 2**31 - 1)))
    return g
