"""Evaluation harness for weight-space programming (WSP) on the trained Conformer.

Reproduces exactly the val/test evaluation that ``emg2qwerty.train`` runs
(same transforms, windowing, chunked inference, decoder and CER metric), but
without a Lightning Trainer so it can be called many times from Python while
weights are being read and edited.

Speed trick: the encoder output (input to the final Linear head) is cached once
per split. Edits that only touch the head are then re-scored in seconds; edits
to deeper layers re-run the encoder (``EvalCache.refresh``).

Every scored validation pass is appended to ``wsp/runs/ledger.jsonl`` so the
forward-pass budget used during weight editing is auditable. Test-set scoring
is also logged and should be done once, on the final edited checkpoint.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "wsp" / "runs" / "ledger.jsonl"


# --------------------------------------------------------------------------- config


def load_config(run_dir: str | Path | None = None, extra: list[str] | None = None) -> DictConfig:
    """Composed config for the Conformer. If the training run's saved hydra config
    is available, its transforms/datamodule/module sections are used so the
    evaluation matches what training saw."""
    overrides = [
        "model=conformer",
        f"dataset.root={REPO / 'data_by_session'}",  # symlinks named by each file's internal session_name (data/ filenames are shuffled)
        *(extra or []),
    ]
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "config")):
        cfg = compose(config_name="base", overrides=overrides)
    if run_dir is not None:
        saved = Path(run_dir) / "hydra_configs" / "config.yaml"
        if saved.exists():
            run_cfg = OmegaConf.load(saved)
            for key in ("transforms", "datamodule"):
                if key in run_cfg:
                    cfg[key] = run_cfg[key]
    return cfg


def decoder_cfg(kind: str) -> DictConfig:
    if kind == "greedy":
        return OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"})
    if kind == "beam":
        y = OmegaConf.load(REPO / "config/decoder/ctc_beam.yaml")["decoder"]
        y["lm_path"] = str(REPO / "models/lm/wikitext-103-6gram-charlm.bin")
        return y
    raise ValueError(kind)


# --------------------------------------------------------------------------- model


def load_module(ckpt: str | Path, cfg: DictConfig, device: str = "cuda"):
    from emg2qwerty.lightning import EMGCTCModule

    # Our own training checkpoints store OmegaConf hparams, which torch>=2.6's
    # weights_only loader rejects; these files are trusted (we trained them).
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    hp = dict(state["hyper_parameters"])
    hp.update(optimizer=cfg.optimizer, lr_scheduler=cfg.lr_scheduler, decoder=decoder_cfg("greedy"))
    module = EMGCTCModule(**hp)
    module.load_state_dict(state["state_dict"], strict=True)
    # same as train.py: inference-only knobs follow the current config
    for key in ("inference_chunk", "inference_context"):
        if key in cfg.module and hasattr(module, key):
            setattr(module, key, cfg.module[key])
    return module.to(device).eval()


def encode(module, inputs: torch.Tensor, input_lengths: torch.Tensor) -> torch.Tensor:
    """module.forward without the head: returns pre-head features (T, N, d)."""
    x = module.frontend(inputs)
    use_chunks = (
        module.inference_chunk is not None
        and getattr(module.encoder, "length_preserving", False)
        and x.shape[0] > module.inference_chunk + 2 * module.inference_context
        and x.shape[1] == 1
    )
    return module._chunked_encode(x) if use_chunks else module.encoder(x, input_lengths)


# --------------------------------------------------------------------------- data


def build_datamodule(cfg: DictConfig):
    from emg2qwerty import transforms

    def sessions(split):
        return [Path(cfg.dataset.root) / f"{s['session']}.hdf5" for s in cfg.dataset[split]]

    def tf(confs):
        return transforms.Compose([instantiate(c) for c in confs])

    dm = instantiate(
        cfg.datamodule,
        batch_size=cfg.batch_size,
        num_workers=0,
        train_sessions=sessions("val"),  # placeholder: setup() rejects an empty list; never iterated
        val_sessions=sessions("val"),
        test_sessions=sessions("test"),
        train_transform=tf(cfg.transforms.train),
        val_transform=tf(cfg.transforms.val),
        test_transform=tf(cfg.transforms.test),
        _convert_="object",
    )
    dm.setup()
    return dm


# --------------------------------------------------------------------------- cache + eval


@dataclass
class Batch:
    inputs: torch.Tensor  # (T, N, ...) on CPU
    input_lengths: torch.Tensor
    targets: np.ndarray  # (T, N)
    target_lengths: np.ndarray
    feats: torch.Tensor | None = None  # (T', N, d) pre-head features, on device
    emission_lengths: np.ndarray | None = None


@dataclass
class EvalCache:
    split: str
    batches: list[Batch] = field(default_factory=list)

    @classmethod
    def build(cls, module, dm, split: str) -> "EvalCache":
        loader = dm.val_dataloader() if split == "val" else dm.test_dataloader()
        cache = cls(split)
        for b in loader:
            cache.batches.append(
                Batch(
                    inputs=b["inputs"],
                    input_lengths=b["input_lengths"],
                    targets=b["targets"].numpy(),
                    target_lengths=b["target_lengths"].numpy(),
                )
            )
        cache.refresh(module)
        return cache

    @torch.no_grad()
    def refresh(self, module) -> None:
        """Re-run frontend+encoder (needed after editing anything below the head)."""
        dev = next(module.parameters()).device
        module.eval()
        for b in self.batches:
            feats = encode(module, b.inputs.to(dev), b.input_lengths.to(dev))
            b.feats = feats
            T_diff = b.inputs.shape[0] - feats.shape[0]
            b.emission_lengths = (b.input_lengths - T_diff).numpy()


@torch.no_grad()
def score(
    module,
    cache: EvalCache,
    decoder: str = "greedy",
    label: str = "",
    log: bool = True,
    return_preds: bool = False,
) -> dict[str, Any]:
    """CER etc. from cached features through the module's *current* head."""
    from emg2qwerty.data import LabelData
    from emg2qwerty.metrics import CharacterErrorRates

    dec = instantiate(decoder_cfg(decoder))
    metric = CharacterErrorRates()
    preds, refs = [], []
    t0 = time.time()
    for b in cache.batches:
        emissions = module.head(b.feats).float().cpu().numpy()
        out = dec.decode_batch(emissions=emissions, emission_lengths=b.emission_lengths)
        for i in range(len(out)):
            tgt = LabelData.from_labels(b.targets[: b.target_lengths[i], i])
            metric.update(prediction=out[i], target=tgt)
            if return_preds:
                preds.append(out[i].text)
                refs.append(tgt.text)
    m = {k: round(float(v), 4) for k, v in metric.compute().items()}
    # Original code names IER/DER from the target's view (see PROJECT_README);
    # report both conventions explicitly.
    m["ins_conventional"] = m["DER"]
    m["del_conventional"] = m["IER"]
    res = {"split": cache.split, "decoder": decoder, "label": label, **m, "secs": round(time.time() - t0, 1)}
    if log:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **res}) + "\n")
    if return_preds:
        res["preds"], res["refs"] = preds, refs
    return res


def budget_used() -> int:
    """Number of validation scoring passes logged so far (the WSP feedback budget)."""
    if not LEDGER.exists():
        return 0
    return sum(1 for l in LEDGER.read_text().splitlines() if json.loads(l)["split"] == "val")
