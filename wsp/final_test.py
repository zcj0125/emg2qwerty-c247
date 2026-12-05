"""FINAL, run once: score ORIGINAL and the selected edited checkpoint on TEST.

    python wsp/final_test.py checkpoints/conformer_s1501_wsp.ckpt

Greedy and beam+LM for both checkpoints; results appended to the ledger and
written to wsp/runs/final_test.json. Uses the same chunked full-session test
inference as emg2qwerty.train.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

RUN = "logs/arch/2026-11-25_10-22-30_conformer_s1501"


def main(edited: str):
    out = H.REPO / "wsp/runs/final_test.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the test set was already used. Not re-running.")
    cfg = H.load_config(RUN)
    dm = H.build_datamodule(cfg)
    results = {}
    for name, ck in [("original", "checkpoints/conformer_s1501_ORIGINAL.ckpt"), ("wsp_edited", edited)]:
        mod = H.load_module(ck, cfg)
        for split in ("val", "test"):
            cache = H.EvalCache.build(mod, dm, split)
            for dec in ("greedy", "beam"):
                r = H.score(mod, cache, dec, f"FINAL {name}")
                results[f"{name}/{split}/{dec}"] = r
                print(f"{name:11s} {split:4s} {dec:6s} CER {r['CER']:6.3f}  sub {r['SER']:5.2f}  "
                      f"ins {r['ins_conventional']:5.2f}  del {r['del_conventional']:5.2f}")
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
