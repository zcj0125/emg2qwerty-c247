"""Score candidate edits on VALIDATION (each scored combo = 1 logged budget pass).

    python wsp/try_edits.py session_blind_k1 session_blind_k2 "session_blind_k2+other_edit"

Each argument is a '+'-joined list of edits from wsp/edits.py applied to a fresh
copy of the ORIGINAL weights. Head-only edits reuse cached encoder features;
anything touching other tensors re-runs the encoder.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402
from edits import EDITS  # noqa: E402

RUN = "logs/arch/2026-11-25_10-22-30_conformer_s1501"
CKPT = "checkpoints/conformer_s1501_ORIGINAL.ckpt"


def main(combos: list[str], decoder: str = "greedy"):
    cfg = H.load_config(RUN)
    mod = H.load_module(CKPT, cfg)
    original = copy.deepcopy(mod.state_dict())
    cache = H.EvalCache.build(mod, H.build_datamodule(cfg), "val")
    encoder_dirty = False
    for combo in combos:
        names = [n for n in combo.split("+") if n]
        sd = copy.deepcopy(original)
        for n in names:
            EDITS[n][0](sd)
        touched = [k for k in sd if not k.startswith("head.") and not (sd[k] == original[k]).all()]
        mod.load_state_dict(sd)
        if touched or encoder_dirty:
            cache.refresh(mod)
        encoder_dirty = bool(touched)
        r = H.score(mod, cache, decoder, combo + ("" if decoder == "greedy" else " [beam+LM]"))
        print(f"{combo:45s} CER {r['CER']:6.3f}  sub {r['SER']:5.2f}  ins {r['ins_conventional']:5.2f}  "
              f"del {r['del_conventional']:5.2f}   {r['secs']:.0f}s [budget used: {H.budget_used()}]")


if __name__ == "__main__":
    args = sys.argv[1:]
    dec = "beam" if "--beam" in args else "greedy"
    main([a for a in args if a != "--beam"], dec)
