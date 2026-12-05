"""For keyboard_smooth(alpha): find the scalar key-bias offset that restores the
original model's keystroke rate (mean P(non-blank) per frame) on TRAINING
sessions (unlabeled). Writes wsp/runs/kbd_comp.json. No validation data used.

    python wsp/calibrate_keyrate.py 0.2 0.3 0.4
"""

import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402
from diagnose_sessions import session_stats  # noqa: E402
from edits import BLANK, HEAD_B, HEAD_W, keyboard_smooth  # noqa: E402

RUN = "logs/arch/2026-11-25_10-22-30_conformer_s1501"


def key_rate(F, W, b):
    return (1 - torch.softmax(F @ W.T + b, dim=-1)[:, BLANK]).mean().item()


def main(alphas):
    from emg2qwerty import transforms
    from hydra.utils import instantiate

    cfg = H.load_config(RUN)
    mod = H.load_module("checkpoints/conformer_s1501_ORIGINAL.ckpt", cfg)
    tf = transforms.Compose([instantiate(c) for c in cfg.transforms.val])
    root = Path(cfg.dataset.root)
    train = [p for p in (root / f"{s['session']}.hdf5" for s in cfg.dataset.train) if p.exists()][::3]
    F = torch.cat([session_stats(mod, cfg, p, tf)[1] for p in train]).cuda()
    sd0 = {k: v.clone() for k, v in mod.state_dict().items() if k.startswith("head.")}
    target = key_rate(F, sd0[HEAD_W], sd0[HEAD_B])
    out_path = H.REPO / "wsp/runs/kbd_comp.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    keys = torch.tensor([c for c in range(sd0[HEAD_W].shape[0]) if c != BLANK])
    for a in alphas:
        sd = copy.deepcopy(sd0)
        keyboard_smooth(a)(sd)
        lo, hi = -5.0, 5.0
        for _ in range(40):
            mid = (lo + hi) / 2
            b = sd[HEAD_B].clone()
            b[keys] += mid
            lo, hi = (mid, hi) if key_rate(F, sd[HEAD_W], b) < target else (lo, mid)
        out[str(a)] = mid
        print(f"alpha={a}: key-rate target {target:.4f} (train, {len(F)} frames); "
              f"uncompensated {key_rate(F, sd[HEAD_W], sd[HEAD_B]):.4f}; offset {mid:+.3f}")
    out_path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main([float(a) for a in sys.argv[1:]])
