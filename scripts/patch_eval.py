"""Replace the test metrics of a training run with those of a later eval-only
re-run of the SAME checkpoint (e.g. after fixing the inference chunk size).
The original numbers are kept under "test_original".

    python scripts/patch_eval.py logs/arch/<train_run> logs/arch_eval/<eval_run>
"""

import json
import sys
from pathlib import Path

train_dir, eval_dir = map(Path, sys.argv[1:3])
r = json.loads((train_dir / "results.json").read_text())
e = json.loads((eval_dir / "results.json").read_text())
assert Path(e["checkpoint"]).name == Path(r["best_checkpoint"]).name, "different checkpoints"
if "test_original" not in r:
    r["test_original"] = r["test"]
r["test"] = e["test"]
r["test_reeval"] = {"from": str(eval_dir), "overrides": e["overrides"]}
(train_dir / "results.json").write_text(json.dumps(r, indent=2))
print(f"{train_dir.name}: test CER {r['test_original']['test/CER']:.2f} -> {r['test']['test/CER']:.2f}")
