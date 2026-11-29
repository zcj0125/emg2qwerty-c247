"""Reuse a finished run as a data point of another study, without retraining.

The default configuration of every ablation (augment/default, channels/c16,
data/sess16, sampling/2000Hz, robust/plain) is exactly the run already
trained in the architecture sweep, so we copy that run directory and relabel
its results.json instead of spending another GPU run on it.

    python scripts/reuse_run.py logs/arch/<run_dir> augment gru_default
"""

import argparse
import json
import re
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="finished run dir (has results.json)")
    ap.add_argument("exp", help="target exp_name, e.g. augment")
    ap.add_argument("tag", help="target tag WITHOUT the _s<seed> suffix")
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    args = ap.parse_args()

    src = args.src.resolve()
    res = json.loads((src / "results.json").read_text())
    seed = re.search(r"_s(\d+)$", res["tag"]).group(1)
    stamp = src.name.split("_")[0] + "_" + src.name.split("_")[1]
    dst = args.logs / args.exp / f"{stamp}_{args.tag}_s{seed}"
    if (dst / "results.json").exists():
        print(f"exists: {dst}")
        return
    shutil.copytree(src, dst, dirs_exist_ok=True)
    res.update(exp_name=args.exp, tag=f"{args.tag}_s{seed}", reused_from=str(src))
    if res.get("best_checkpoint"):
        res["best_checkpoint"] = str(
            dst.resolve() / "checkpoints" / Path(res["best_checkpoint"]).name
        )
    (dst / "results.json").write_text(json.dumps(res, indent=2))
    print(f"{src.name} -> {dst}")


if __name__ == "__main__":
    main()
