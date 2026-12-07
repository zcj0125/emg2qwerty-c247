"""Session re-normalisation (AdaBN) edit: re-estimate BatchNorm running
statistics on the *unlabeled* EMG of the session being decoded.

Reading the network: session-dependent statistics live in the BatchNorm buffers
(frontend SpectrogramNorm BatchNorm2d over 32 electrode channels, and one
BatchNorm1d in each Conformer conv module), which were frozen at training-session
averages. This edit overwrites only those buffers (no weights, no gradients, no
labels). Variants: 'front' (input normaliser only) or 'all'.

    python wsp/adabn.py front all          # score on VAL (budget passes)
"""

import copy
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

RUN = "logs/arch/2026-11-25_10-22-30_conformer_s1501"
CKPT = "checkpoints/conformer_s1501_ORIGINAL.ckpt"


def bn_layers(mod, which: str):
    bns = [(n, m) for n, m in mod.named_modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    return bns if which == "all" else [(n, m) for n, m in bns if n.startswith("frontend")]


@torch.no_grad()
def adapt(mod, cache: H.EvalCache, which: str) -> dict:
    """Return a state_dict whose selected BN buffers are re-estimated on cache's inputs."""
    mod = copy.deepcopy(mod).eval()
    dev = next(mod.parameters()).device
    layers = bn_layers(mod, which)
    for _, m in layers:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all batches
        m.train()
    for b in cache.batches:
        H.encode(mod, b.inputs.to(dev), b.input_lengths.to(dev))
    return mod.state_dict()


def main(variants):
    cfg = H.load_config(RUN)
    mod = H.load_module(CKPT, cfg)
    original = copy.deepcopy(mod.state_dict())
    cache = H.EvalCache.build(mod, H.build_datamodule(cfg), "val")
    decoders = ["beam"] if "--beam" in variants else ["greedy"]
    for v in [x for x in variants if x != "--beam"]:
        mod.load_state_dict(original)
        mod.load_state_dict(adapt(mod, cache, v))
        cache.refresh(mod)
        for dec in decoders:
            r = H.score(mod, cache, dec, f"adabn_{v}" + ("" if dec == "greedy" else " [beam+LM]"))
            print(f"adabn_{v:6s} {dec:6s} CER {r['CER']:6.3f}  sub {r['SER']:5.2f}  ins {r['ins_conventional']:5.2f}  "
                  f"del {r['del_conventional']:5.2f}  [budget used: {H.budget_used()}]")


if __name__ == "__main__":
    main(sys.argv[1:])
