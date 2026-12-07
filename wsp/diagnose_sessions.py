"""WSP step 1b -- READ: is there a session-identity direction the readout depends on?

Uses only the model's activations on TRAINING sessions (no labels) to estimate a
"between-session" subspace of the final 256-d features, then reports how much of
the readout (head) weight lies in that subspace and how far the (unlabeled)
validation session is displaced along it. Also compares the input normaliser's
running statistics with per-session statistics. No validation scoring passes.

    python wsp/diagnose_sessions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

RUN = "logs/arch/2026-11-25_10-22-30_conformer_s1501"
WINDOWS = 40  # first 40 four-second windows (~2.7 min) per session


@torch.no_grad()
def session_stats(mod, cfg, session_path: Path, transform):
    from emg2qwerty.data import WindowedEMGDataset

    ds = WindowedEMGDataset(session_path, transform=transform, window_length=cfg.datamodule.window_length,
                            padding=tuple(cfg.datamodule.padding), jitter=False)
    ds = Subset(ds, range(min(WINDOWS, len(ds))))
    dl = DataLoader(ds, batch_size=20, collate_fn=WindowedEMGDataset.collate)
    feats, chan = [], []
    dev = next(mod.parameters()).device
    for b in dl:
        x = b["inputs"].to(dev)  # (T, N, 2, 16, freq) log-spectrogram
        chan.append(x.mean(dim=(0, 1, 4)).reshape(-1).cpu())  # per-channel mean (32)
        f = H.encode(mod, x, b["input_lengths"].to(dev))
        L = (b["input_lengths"] - (x.shape[0] - f.shape[0])).tolist()
        for i, l in enumerate(L):
            feats.append(f[:l, i].float().cpu())
    F = torch.cat(feats)
    return F.mean(0), F, torch.stack(chan).mean(0)


def main():
    from emg2qwerty import transforms
    from hydra.utils import instantiate

    cfg = H.load_config(RUN)
    mod = H.load_module("checkpoints/conformer_s1501_ORIGINAL.ckpt", cfg)
    tf = transforms.Compose([instantiate(c) for c in cfg.transforms.val])
    root = Path(cfg.dataset.root)
    train = [root / f"{s['session']}.hdf5" for s in cfg.dataset.train]
    train = [p for p in train if p.exists()]
    val = root / f"{cfg.dataset.val[0]['session']}.hdf5"

    means, chans, allF = [], [], []
    for p in train:
        m, F, c = session_stats(mod, cfg, p, tf)
        means.append(m), chans.append(c), allF.append(F[::10])
    vm, vF, vc = session_stats(mod, cfg, val, tf)
    M = torch.stack(means)  # (S, 256)
    mu = M.mean(0)
    Fall = torch.cat(allF)

    sd = mod.state_dict()
    W = sd["head.0.weight"].float().cpu()  # (99, 256)

    # between-session subspace (PCA of per-session means)
    U, S, _ = torch.linalg.svd((M - mu).T, full_matrices=False)  # U: (256, S)
    between_var = (S**2).sum() / len(M)
    within_var = Fall.var(0).sum()
    print(f"train sessions used: {len(train)}; frames/session ~{len(Fall)*10//len(train)}")
    print(f"between-session variance / total frame variance: {between_var/within_var:.3%}")
    ev = (S**2) / (S**2).sum()
    print("between-session PCs, variance share:", " ".join(f"{v:.2f}" for v in ev[:8]))
    Wfro = W.norm() ** 2
    shift = vm - mu
    for k in (1, 2, 4, 8):
        Uk = U[:, :k]
        load = (W @ Uk).norm() ** 2 / Wfro
        rand = k / W.shape[1]
        sh = (Uk.T @ shift).norm() ** 2 / shift.norm() ** 2
        # logit change caused by the val shift along Uk vs total
        dl_k = (W @ (Uk @ (Uk.T @ shift))).norm()
        dl = (W @ shift).norm()
        print(f"k={k}: head weight share in subspace {load:.3%} (random-subspace expectation {rand:.3%}); "
              f"val-session shift share {sh:.1%}; logit-shift share {dl_k/dl:.1%}")
    print(f"|val mean - train mean| = {shift.norm():.3f}  vs typical train-session deviation "
          f"{(M - mu).norm(dim=1).mean():.3f} (max {(M - mu).norm(dim=1).max():.3f})")
    print(f"logit displacement from val shift |W shift| = {(W @ shift).norm():.3f}; "
          f"typical train-session |W (m_s - mu)| = {(W @ (M - mu).T).norm(dim=0).mean():.3f}")

    # input normaliser (SpectrogramNorm BatchNorm2d running stats) vs sessions
    rm = sd["frontend.0.batch_norm.running_mean"].float().cpu()
    C = torch.stack(chans)
    print("\nper-channel log-spectrogram mean minus BN running_mean (in running-std units):")
    rs = sd["frontend.0.batch_norm.running_var"].float().cpu().sqrt()
    dz_train = ((C - rm) / rs).abs()
    dz_val = ((vc - rm) / rs).abs()
    print(f"  train sessions: mean |dz|={dz_train.mean():.3f}, max={dz_train.max():.3f}")
    print(f"  val session:    mean |dz|={dz_val.mean():.3f}, max={dz_val.max():.3f} "
          f"(channel {int(dz_val.argmax())}, band {'L' if int(dz_val.argmax())<16 else 'R'})")

    torch.save({"U": U, "S": S, "mu": mu, "train_means": M, "val_mean": vm}, H.REPO / "wsp/runs/session_subspace.pt")


if __name__ == "__main__":
    main()
