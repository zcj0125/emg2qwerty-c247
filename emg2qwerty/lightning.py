# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty import encoders  # noqa: F401  (hydra targets)
from emg2qwerty.modules import (
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
)
from emg2qwerty.transforms import Transform


def _loader_kwargs(num_workers: int) -> dict[str, Any]:
    # persistent_workers=True is invalid with num_workers=0 (e.g. CPU smoke tests)
    return dict(
        num_workers=num_workers,
        collate_fn=WindowedEMGDataset.collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
        max_train_sessions: int | None = None,
        train_fraction: float = 1.0,
    ) -> None:
        super().__init__()

        # Training-data-efficiency knobs (project direction (d)):
        #   max_train_sessions -- keep only the first k training sessions
        #   train_fraction     -- keep only the first fraction of windows of
        #                         every kept session (contiguous prefix)
        self.max_train_sessions = max_train_sessions
        self.train_fraction = train_fraction

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        train_sessions = list(self.train_sessions)
        if self.max_train_sessions is not None:
            train_sessions = train_sessions[: self.max_train_sessions]
        train_datasets = []
        for hdf5_path in train_sessions:
            ds = WindowedEMGDataset(
                hdf5_path,
                transform=self.train_transform,
                window_length=self.window_length,
                padding=self.padding,
                jitter=True,
            )
            if self.train_fraction < 1.0:
                n = max(1, int(round(len(ds) * self.train_fraction)))
                ds = Subset(ds, range(n))
            train_datasets.append(ds)
        self.train_dataset = ConcatDataset(train_datasets)
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            **_loader_kwargs(self.num_workers),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            **_loader_kwargs(self.num_workers),
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            **_loader_kwargs(self.num_workers),
        )


class CTCModuleBase(pl.LightningModule):
    """Shared CTC training / evaluation logic. Subclasses build ``self`` 's
    network in ``__init__`` and implement ``forward(inputs, input_lengths)``."""

    def _init_ctc(self, decoder: DictConfig) -> None:
        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class, zero_infinity=True)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs, input_lengths)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class TDSConvCTCModule(CTCModuleBase):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            TDSConvEncoder(
                num_features=num_features,
                block_channels=block_channels,
                kernel_width=kernel_width,
            ),
            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self._init_ctc(decoder)

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.model(inputs)


class EMGCTCModule(CTCModuleBase):
    """Generic EMG -> CTC model used for the architecture comparison.

    Pipeline: log-spectrogram (from transforms) -> SpectrogramNorm ->
    per-band rotation-invariant MLP -> ``encoder`` (any module from
    ``emg2qwerty.encoders``) -> Linear -> LogSoftmax.

    ``inference_chunk`` / ``inference_context`` (in spectrogram frames, 125 Hz):
    at val/test time, length-preserving encoders (RNN, Transformer, Conformer)
    are run over long inputs in overlapping chunks so that test-time sequence
    lengths match the ~5 s windows seen in training (full self-attention over
    a whole multi-minute session would also not fit in GPU memory).
    """

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        encoder: DictConfig,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        inference_chunk: int | None = 1000,
        inference_context: int = 250,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]
        self.frontend = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
        )
        self.encoder = instantiate(encoder, num_features=num_features)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )
        self.inference_chunk = inference_chunk
        self.inference_context = inference_context
        self._init_ctc(decoder)

    def _chunked_encode(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        chunk, ctx = self.inference_chunk, self.inference_context
        outs = []
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            s0, e0 = max(0, start - ctx), min(T, end + ctx)
            y = self.encoder(x[s0:e0])
            outs.append(y[start - s0 : end - s0])
        return torch.cat(outs, dim=0)

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.frontend(inputs)  # (T, N, num_features)
        use_chunks = (
            not self.training
            and self.inference_chunk is not None
            and getattr(self.encoder, "length_preserving", False)
            and x.shape[0] > self.inference_chunk + 2 * self.inference_context
            and x.shape[1] == 1  # whole-session test batches (batch_size=1)
        )
        x = self._chunked_encode(x) if use_chunks else self.encoder(x, input_lengths)
        return self.head(x)
