"""WSP step 1 -- READ: dump what the Conformer's readout encodes and how it fails.

    python wsp/read_model.py [--ckpt checkpoints/conformer_s1501_ORIGINAL.ckpt]

Writes wsp/runs/read_report.txt (human/LLM-readable) and wsp/runs/read_cache.pt
(val emissions + predictions) used by later edit experiments. Uses one
validation pass (logged in the ledger as the baseline).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import Levenshtein
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H  # noqa: E402

RUN = "logs/arch/2026-11-25_10-22-30_conformer_s1501"
OUT = H.REPO / "wsp" / "runs"

QWERTY = ["`1234567890-=", "qwertyuiop[]\\", "asdfghjkl;'", "zxcvbnm,./"]
POS = {c: (r, i + 0.25 * r) for r, row in enumerate(QWERTY) for i, c in enumerate(row)}
LEFT = set("`12345qwertasdfgzxcvb")


def key_dist(a: str, b: str) -> float | None:
    a, b = a.lower(), b.lower()
    if a in POS and b in POS:
        (r1, c1), (r2, c2) = POS[a], POS[b]
        return float(np.hypot(r1 - r2, c1 - c2))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/conformer_s1501_ORIGINAL.ckpt")
    args = ap.parse_args()

    from emg2qwerty.charset import charset

    cs = charset()
    labels = [cs.label_to_char(i) if i != cs.null_class else "<blank>" for i in range(cs.num_classes)]

    cfg = H.load_config(RUN)
    mod = H.load_module(args.ckpt, cfg)
    dm = H.build_datamodule(cfg)
    cache = H.EvalCache.build(mod, dm, "val")
    res = H.score(mod, cache, "greedy", "READ: original baseline", return_preds=True)
    preds, refs = res.pop("preds"), res.pop("refs")

    L: list[str] = []
    p = L.append
    p(f"BASELINE val greedy: {res}")

    # ------------------------------------------------------------------ readout weights
    sd = mod.state_dict()
    W, b = sd["head.0.weight"].float().cpu(), sd["head.0.bias"].float().cpu()
    g, beta = sd["encoder.blocks.3.out_norm.weight"].float().cpu(), sd["encoder.blocks.3.out_norm.bias"].float().cpu()
    p("\n== HEAD: logit_c = W_c . LN(x) + b_c, LN(x) = gamma*xhat + beta  (xhat unit-variance)")
    eff_b = W @ beta + b  # logit when xhat = 0
    eff_W = W * g  # effective readout on normalised features
    norms = eff_W.norm(dim=1)
    p(f"blank: bias={b[cs.null_class]:.3f} effective_bias={eff_b[cs.null_class]:.3f} |W_eff|={norms[cs.null_class]:.3f}")
    order = torch.argsort(eff_b, descending=True)
    p("effective bias, top 10: " + ", ".join(f"{labels[i]!r}:{eff_b[i]:.2f}" for i in order[:10]))
    p("effective bias, bottom 10: " + ", ".join(f"{labels[i]!r}:{eff_b[i]:.2f}" for i in order[-10:]))
    p(f"|W_eff| mean={norms.mean():.3f} min={norms.min():.3f} ({labels[norms.argmin()]!r}) max={norms.max():.3f} ({labels[norms.argmax()]!r})")
    Wn = eff_W / eff_W.norm(dim=1, keepdim=True)
    cos = Wn @ Wn.T
    cos.fill_diagonal_(-1)
    pairs = [(cos[i, j].item(), labels[i], labels[j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
    pairs.sort(reverse=True)
    p("most collinear readout rows (cos): " + ", ".join(f"{a!r}/{c!r}:{s:.2f}" for s, a, c in pairs[:12]))

    # ------------------------------------------------------------------ emissions
    emis = []
    for bt in cache.batches:
        with torch.no_grad():
            e = mod.head(bt.feats).float().cpu()
        for i in range(e.shape[1]):
            emis.append(e[: bt.emission_lengths[i], i])
    E = torch.cat(emis)  # (frames, C) log-probs
    P = E.exp()
    am = E.argmax(1)
    p(f"\n== EMISSIONS over {len(E)} val frames")
    p(f"argmax==blank fraction: {(am == cs.null_class).float().mean():.3f}; mean P(blank)={P[:, cs.null_class].mean():.3f}")
    nonblank = am != cs.null_class
    p(f"non-blank argmax frames: {int(nonblank.sum())}; their mean max-prob={P[nonblank].max(1).values.mean():.3f}")
    top2 = P.topk(2, dim=1).values
    p(f"frames with top1-top2 margin < 0.2: {(top2[:, 0] - top2[:, 1] < 0.2).float().mean():.3f}")
    # runs of consecutive identical non-blank argmax (peak width)
    runs, cur = [], 0
    prev = -1
    for a in am.tolist():
        if a != cs.null_class and a == prev:
            cur += 1
        else:
            if cur:
                runs.append(cur)
            cur = 1 if a != cs.null_class else 0
        prev = a
    p(f"non-blank peak width (frames): mean={np.mean(runs):.2f}, hist={dict(sorted(Counter(runs).items())[:8])}")

    # ------------------------------------------------------------------ errors
    subs, dels, ins = Counter(), Counter(), Counter()
    dbl_total = dbl_del = 0
    dist_hist, same_hand = Counter(), Counter()
    for pr, rf in zip(preds, refs):
        for op, i, j in Levenshtein.editops(pr, rf):
            if op == "replace":
                subs[(rf[j], pr[i])] += 1  # (true, predicted)
                d = key_dist(rf[j], pr[i])
                dist_hist["n/a" if d is None else ("<=1.1 (adjacent)" if d <= 1.15 else "<=2.3" if d <= 2.3 else ">2.3")] += 1
                if rf[j].lower() in POS and pr[i].lower() in POS:
                    same_hand["same hand" if (rf[j].lower() in LEFT) == (pr[i].lower() in LEFT) else "other hand"] += 1
            elif op == "insert":  # char of ref missing from prediction  -> conventional deletion
                dels[rf[j]] += 1
                if (j > 0 and rf[j - 1] == rf[j]) or (j + 1 < len(rf) and rf[j + 1] == rf[j]):
                    dbl_del += 1
            elif op == "delete":  # extra char in prediction -> conventional insertion
                ins[pr[i]] += 1
        dbl_total += sum(1 for k in range(1, len(rf)) if rf[k] == rf[k - 1])
    nref = sum(len(r) for r in refs)
    p(f"\n== ERRORS on {len(refs)} val windows, {nref} reference chars")
    p(f"substitutions={sum(subs.values())} deletions={sum(dels.values())} insertions={sum(ins.values())}")
    p("top substitutions (true->pred): " + ", ".join(f"{a!r}->{c!r}:{n}" for (a, c), n in subs.most_common(25)))
    p(f"substitution key distance: {dict(dist_hist)}; hand: {dict(same_hand)}")
    p("top deleted chars: " + ", ".join(f"{c!r}:{n}" for c, n in dels.most_common(12)))
    p(f"deletions inside a doubled letter: {dbl_del} of {sum(dels.values())} deletions (doubled-letter positions in ref: {dbl_total})")
    p("top inserted chars: " + ", ".join(f"{c!r}:{n}" for c, n in ins.most_common(12)))
    ref_counts = Counter("".join(refs))
    pred_counts = Counter("".join(preds))
    over = sorted(((pred_counts[c] - ref_counts[c]) / max(ref_counts[c], 1), c) for c in ref_counts if ref_counts[c] >= 30)
    p("under-predicted (pred/ref-1): " + ", ".join(f"{c!r}:{v:+.2f}" for v, c in over[:10]))
    p("over-predicted: " + ", ".join(f"{c!r}:{v:+.2f}" for v, c in over[-10:]))
    p("\nsample (ref | pred):")
    for k in range(0, len(refs), max(1, len(refs) // 6))[:6]:
        p(f"  REF  {refs[k][:110]!r}\n  PRED {preds[k][:110]!r}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "read_report.txt").write_text("\n".join(L) + "\n")
    torch.save({"preds": preds, "refs": refs, "labels": labels}, OUT / "read_cache.pt")
    print("\n".join(L))


if __name__ == "__main__":
    main()
