"""Makes the report figures from results/summary.csv + training curves.

    python scripts/plot_results.py [--summary results/summary.csv] [--out report/figures]

Figures (each only if its experiment has results):
  arch_cer.pdf        test/val CER per architecture (+ #params)
  arch_curves.pdf     val CER vs epoch per architecture (from lightning logs)
  channels_cer.pdf    CER vs electrodes per band (+ single-hand points)
  sampling_cer.pdf    CER vs sampling rate
  data_cer.pdf        CER vs number of training sessions
  augment_cer.pdf     CER per augmentation variant
  robust_cer.pdf      CER vs electrodes kept at test time (train w/ vs w/o dropout)
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
W = 3.3  # single NeurIPS column-ish width (inches)


def _err(g, col):
    s = g[col.replace("CER", "std")] if col.replace("CER", "std") in g else None
    return None if s is None or s.isna().all() else s


def bar(df, out, title, order=None):
    if order:
        df = df.set_index("tag").reindex([o for o in order if o in set(df.tag)]).reset_index()
    fig, ax = plt.subplots(figsize=(W * 1.6, 2.4))
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df.val_CER, 0.4, yerr=_err(df, "val_CER"), label="val")
    ax.bar([i + 0.2 for i in x], df.test_CER, 0.4, yerr=_err(df, "test_CER"), label="test")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df.tag, rotation=30, ha="right")
    ax.set_ylabel("CER (%)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def line(df, xcol, out, xlabel, title, logx=False, extra=None):
    df = df.sort_values(xcol)
    fig, ax = plt.subplots(figsize=(W, 2.4))
    for col, lab in (("val_CER", "val"), ("test_CER", "test")):
        ax.errorbar(df[xcol], df[col], yerr=_err(df, col), marker="o", ms=3, label=lab)
    if extra is not None:
        for _, r in extra.iterrows():
            ax.axhline(r.test_CER, ls="--", lw=0.8, color="gray")
            ax.text(ax.get_xlim()[0], r.test_CER, f" {r.label}", va="bottom", fontsize=7)
    if logx:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(df[xcol].unique()))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CER (%)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def num(tag, pat):
    m = re.search(pat, tag)
    return float(m.group(1)) if m else None


def curves(all_csv, out):
    runs = pd.read_csv(all_csv)
    runs = runs[(runs.exp_name == "arch") & (runs.seed == runs.seed.min())]
    fig, ax = plt.subplots(figsize=(W * 1.3, 2.6))
    for _, r in runs.iterrows():
        mf = list(Path(r.run_dir).glob("lightning_logs/version_*/metrics.csv"))
        if not mf:
            continue
        m = pd.read_csv(mf[0])
        if "val/CER" not in m:
            continue
        m = m.dropna(subset=["val/CER"])
        ax.plot(m["epoch"], m["val/CER"], label=r.tag, lw=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val CER (%)")
    ax.set_ylim(top=100)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/summary.csv")
    ap.add_argument("--all", default="results/all_results.csv")
    ap.add_argument("--out", default="report/figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(args.summary)
    E = lambda name: s[s.exp_name == name].copy()  # noqa: E731

    if len(a := E("arch")):
        bar(a, out / "arch_cer.pdf", "Architecture comparison",
            order=["tds_conv_ctc", "rnn", "gru", "lstm", "lstm_uni",
                   "tds_lstm", "tds_gru", "transformer", "conformer"])
        curves(args.all, out / "arch_curves.pdf")
    if len(c := E("channels")):
        c["k"] = c.tag.map(lambda t: num(t, r"_c(\d+)$"))
        single = c[c.k.isna()].assign(label=lambda d: d.tag.str.extract(r"_(left_only|right_only)$")[0])
        line(c.dropna(subset=["k"]), "k", out / "channels_cer.pdf",
             "electrodes per band", "Channel ablation", logx=True, extra=single)
    if len(r := E("sampling")):
        r["fs"] = r.tag.map(lambda t: num(t, r"_(\d+)Hz$"))
        line(r, "fs", out / "sampling_cer.pdf", "sampling rate (Hz)", "Sampling rate", logx=True)
    if len(d := E("data")):
        d["k"] = d.tag.map(lambda t: num(t, r"_sess(\d+)$"))
        line(d, "k", out / "data_cer.pdf", "# training sessions", "Data efficiency", logx=True)
    if len(g := E("augment")):
        g["tag"] = g.tag.str.replace(r"^.*?_(default|none|no_\w+|gain|noise|chan_dropout|time_stretch|all_new)$", r"\1", regex=True)
        bar(g, out / "augment_cer.pdf", "Augmentation ablation",
            order=["none", "no_rotation", "no_jitter", "no_specaug", "default",
                   "gain", "noise", "chan_dropout", "time_stretch", "all_new"])
    if len(rb := E("robust_eval")):
        rb["k"] = rb.tag.map(lambda t: num(t, r"_test(\d+)$"))
        rb["train"] = rb.tag.str.extract(r"_(plain|chdrop)_")[0]
        fig, ax = plt.subplots(figsize=(W, 2.4))
        for name, grp in rb.groupby("train"):
            grp = grp.sort_values("k")
            ax.plot(grp.k, grp.test_CER, marker="o", ms=3,
                    label={"plain": "no dropout", "chdrop": "channel dropout"}.get(name, name))
        ax.set_xlabel("electrodes per band at test time")
        ax.set_ylabel("test CER (%)")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out / "robust_cer.pdf")
        plt.close(fig)
    print("figures in", out, ":", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
