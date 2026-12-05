"""Make a read-only, checksummed copy of the best Conformer checkpoint.

    python wsp/backup_checkpoint.py logs/arch/2026-11-25_10-22-30_conformer_s1501

Copies <run_dir>/checkpoints/epoch=*.ckpt (the best-val-CER checkpoint saved by
ModelCheckpoint, not last.ckpt) to checkpoints/<name>_ORIGINAL.ckpt, chmod 444,
and writes its SHA-256 next to it. Never overwrites an existing backup. All
weight edits are made on in-memory copies and saved under new filenames; this
file is never modified.
"""

import argparse
import hashlib
import shutil
import stat
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--name", default="conformer_s1501")
    args = ap.parse_args()

    ckpts = sorted((args.run_dir / "checkpoints").glob("epoch=*.ckpt"))
    if len(ckpts) != 1:
        raise SystemExit(f"expected exactly one epoch=*.ckpt in {args.run_dir}/checkpoints, found {ckpts}")
    src = ckpts[0]

    out_dir = REPO / "checkpoints"
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{args.name}_ORIGINAL.ckpt"
    if dst.exists():
        ok = (out_dir / f"{args.name}_ORIGINAL.sha256").read_text().split()[0] == sha256(dst)
        raise SystemExit(f"{dst} already exists (checksum {'OK' if ok else 'MISMATCH!'}); not overwriting.")

    shutil.copy2(src, dst)
    digest = sha256(dst)
    if digest != sha256(src):
        dst.unlink()
        raise SystemExit("copy checksum mismatch; aborted")
    dst.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    (out_dir / f"{args.name}_ORIGINAL.sha256").write_text(f"{digest}  {dst.name}  (from {src})\n")
    print(f"backed up {src}\n      -> {dst} (read-only)\n  sha256 {digest}")


if __name__ == "__main__":
    main()
