"""Compose registered edits onto the ORIGINAL checkpoint and save a new one.

    python wsp/apply_edits.py --edits blank_prior,qwerty_sep --out conformer_s1501_wsp

Reads checkpoints/conformer_s1501_ORIGINAL.ckpt (checksum-verified), applies the
named edits from wsp/edits.py to a copy, writes checkpoints/<out>.ckpt plus a
JSON manifest listing the edits and how many weights changed. Refuses to write
to the *_ORIGINAL path.
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edits import EDITS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def load_original(name: str) -> dict:
    src = REPO / "checkpoints" / f"{name}_ORIGINAL.ckpt"
    want = (REPO / "checkpoints" / f"{name}_ORIGINAL.sha256").read_text().split()[0]
    got = hashlib.sha256(src.read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"ORIGINAL checkpoint checksum mismatch ({got} != {want}); refusing to continue")
    return torch.load(src, map_location="cpu", weights_only=False)


def apply(ckpt: dict, names: list[str]) -> tuple[dict, dict]:
    new = copy.deepcopy(ckpt)
    sd = new["state_dict"]
    for n in names:
        EDITS[n][0](sd)
    orig = ckpt["state_dict"]
    changed = {
        k: int((sd[k] != orig[k]).sum())
        for k in orig
        if orig[k].is_floating_point() and not torch.equal(sd[k], orig[k])
    }
    buffers = ("running_mean", "running_var", "num_batches_tracked", "metrics")
    total = sum(
        v.numel() for k, v in orig.items() if v.is_floating_point() and not any(b in k for b in buffers)
    )
    return new, {"changed_per_tensor": changed, "changed_total": sum(changed.values()), "params_total": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="conformer_s1501")
    ap.add_argument("--edits", required=True, help="comma-separated names from wsp/edits.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.out.endswith("_ORIGINAL"):
        raise SystemExit("refusing to overwrite the ORIGINAL checkpoint")

    names = [n for n in args.edits.split(",") if n]
    unknown = [n for n in names if n not in EDITS]
    if unknown:
        raise SystemExit(f"unknown edits {unknown}; available: {list(EDITS)}")

    new, stats = apply(load_original(args.name), names)
    out = REPO / "checkpoints" / f"{args.out}.ckpt"
    torch.save(new, out)
    manifest = {"source": f"{args.name}_ORIGINAL.ckpt", "edits": {n: EDITS[n][1] for n in names}, **stats}
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    pct = 100 * stats["changed_total"] / stats["params_total"]
    print(f"wrote {out}: {stats['changed_total']:,} of {stats['params_total']:,} weights changed ({pct:.4f}%)")


if __name__ == "__main__":
    main()
