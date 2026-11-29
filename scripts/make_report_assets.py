"""Builds the compact figures and tables used in report/main.tex from
results/summary.csv and results/all_results.csv (run collect_results.py first).

    python scripts/make_report_assets.py

Writes report/figures/{fig_curves,fig_studies,fig_aug_robust}.pdf and
report/tables/tab_arch.tex.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42})
FIG, TAB = Path("report/figures"), Path("report/tables")
S = pd.read_csv("results/summary.csv")
A = pd.read_csv("results/all_results.csv")

NAMES = {"tds_conv_ctc": "TDS (baseline)", "rnn": "RNN", "gru": "GRU", "lstm": "LSTM",
         "lstm_uni": "LSTM (unidir.)", "tds_lstm": "TDS+LSTM", "tds_gru": "TDS+GRU",
         "transformer": "Transformer", "conformer": "Conformer"}
ORDER = ["tds_conv_ctc", "rnn", "gru", "lstm", "lstm_uni", "tds_gru", "tds_lstm",
         "transformer", "conformer"]
C_TEST, C_VAL = "#d55e00", "#0072b2"


def E(exp):
    return S[S.exp_name == exp].copy()


def row(exp, tag):
    return E(exp).set_index("tag").loc[tag]


def pm(m, s, bold=False):
    t = f"{m:.1f}" if pd.isna(s) else f"{m:.1f}\\,$\\pm$\\,{s:.1f}"
    return f"\\textbf{{{t}}}" if bold else t


# ---------------------------------------------------------------- table 1
def arch_table():
    a = E("arch").set_index("tag")
    d = E("decode").set_index("tag")
    best = a.test_CER.min()
    best_lm = d.test_CER.min()
    groups = [["tds_conv_ctc"], ["rnn", "gru", "lstm", "lstm_uni"], ["tds_gru", "tds_lstm"],
              ["transformer", "conformer"]]
    lines = [r"\begin{tabular}{lrcccc}", r"\toprule",
             r"Encoder & Params & Val CER & Test CER & Test S\,/\,I\,/\,D & Test CER \\",
             r" & (M) & \multicolumn{2}{c}{(greedy)} & (greedy) & (beam + LM) \\", r"\midrule"]
    for gi, grp in enumerate(groups):
        for t in grp:
            r = a.loc[t]
            lm = d.test_CER.get(f"{t}_beamlm")
            lm_s = "--" if lm is None or pd.isna(lm) else (
                f"\\textbf{{{lm:.1f}}}" if lm == best_lm else f"{lm:.1f}")
            n = "" if r.n == 1 else f"$^{{({int(r.n)})}}$"
            lines.append(
                f"{NAMES[t]}{n} & {r.params_M:.2f} & {pm(r.val_CER, r.val_std)} & "
                f"{pm(r.test_CER, r.test_std, r.test_CER == best)} & "
                f"{r.test_SER:.1f}\\,/\\,{r.test_ins:.1f}\\,/\\,{r.test_del:.1f} & {lm_s} \\\\")
        if gi < len(groups) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (TAB / "tab_arch.tex").write_text("\n".join(lines))


# ---------------------------------------------------------------- figure 1
def curves():
    runs = A[(A.exp_name == "arch") & (A.seed == 1501)]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    cmap = plt.get_cmap("tab10")
    for i, t in enumerate(ORDER):
        r = runs[runs.tag == t]
        if r.empty:
            continue
        mf = sorted(Path(r.iloc[0].run_dir).glob("lightning_logs/version_*/metrics.csv"))
        if not mf:
            continue
        m = pd.read_csv(mf[-1]).dropna(subset=["val/CER"])
        ax.plot(m["epoch"] + 1, m["val/CER"], lw=1.1, color=cmap(i), label=NAMES[t],
                ls="--" if t == "tds_conv_ctc" else "-")
    ax.set(xlabel="epoch", ylabel="val CER (%)", ylim=(10, 100), xlim=(1, 40))
    ax.legend(fontsize=5.5, ncol=2, loc="upper right", handlelength=1.4, columnspacing=0.8, labelspacing=0.25)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def studies():
    gru_std = row("arch", "gru").test_std
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.0))

    def panel(ax, df, xcol, xlabel, title):
        df = df.sort_values(xcol)
        ax.plot(df[xcol], df.val_CER, "o-", ms=3, lw=1, color=C_VAL, alpha=0.6, label="val")
        ax.plot(df[xcol], df.test_CER, "o-", ms=3, lw=1.3, color=C_TEST, label="test")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(df[xcol].unique()))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set(xlabel=xlabel, title=title)

    c = E("channels")
    c["k"] = c.tag.str.extract(r"_c(\d+)$")[0].astype(float)
    panel(axs[0], c.dropna(subset=["k"]), "k", "electrodes per band", "(a) Electrodes")
    for hand, ls in (("left", ":"), ("right", "--")):
        v = row("channels", f"gru_{hand}_only").test_CER
        axs[0].axhline(v, color="gray", lw=0.8, ls=ls)
        axs[0].text(16, v + 1.5, f"{hand} hand only", ha="right", va="bottom", fontsize=6.5,
                    color="dimgray")
    axs[0].set_ylabel("CER (%)")
    axs[0].legend(loc="lower left", fontsize=7)

    r = E("sampling")
    r["fs"] = r.tag.str.extract(r"_(\d+)Hz$")[0].astype(float)
    panel(axs[1], r, "fs", "sampling rate (Hz)", "(b) Sampling rate")
    base = row("arch", "gru").test_CER
    axs[1].axhspan(base - gru_std, base + gru_std, color=C_TEST, alpha=0.12, lw=0)

    d = E("data")
    d["k"] = d.tag.str.extract(r"_sess(\d+)$")[0].astype(float)
    panel(axs[2], d, "k", "training sessions (×16 min)", "(c) Training data")
    axs[2].set_ylim(top=100)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(FIG / "fig_studies.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def aug_robust():
    g = E("augment")
    g["v"] = g.tag.str.replace("gru_", "", regex=False)
    labels = {"none": "no augmentation", "no_rotation": "− band rotation",
              "no_jitter": "− time jitter", "no_specaug": "− SpecAugment",
              "default": "baseline recipe", "gain": "+ electrode gain",
              "noise": "+ Gaussian noise", "chan_dropout": "+ electrode dropout",
              "time_stretch": "+ time stretch", "all_new": "+ all four new"}
    order = list(labels)[::-1]
    g = g.set_index("v").loc[[o for o in order if o in set(g.v)]]
    base = g.loc["default"].test_CER
    std = row("arch", "gru").test_std
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    y = range(len(g))
    cols = ["#999999" if v == "default" else ("#009e73" if c < base - std else
            (C_TEST if c > base + std else "#bbbbbb")) for v, c in zip(g.index, g.test_CER)]
    ax.barh(list(y), g.test_CER, color=cols, height=0.65)
    ax.axvspan(base - std, base + std, color="gray", alpha=0.15, lw=0)
    ax.axvline(base, color="gray", lw=0.8)
    for i, v in enumerate(g.test_CER):
        ax.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=6.5)
    ax.set_yticks(list(y))
    ax.set_yticklabels([labels[v] for v in g.index])
    ax.set(xlabel="test CER (%)", xlim=(12, 25), title="(a) Augmentation (GRU)")
    ax.grid(axis="y", visible=False)

    ax = axs[1]
    rb = E("robust_eval")
    rb["k"] = rb.tag.str.extract(r"_test(\d+)$")[0].astype(float)
    rb["train"] = rb.tag.str.extract(r"_(plain|chdrop)_")[0]
    for name, lab, col in (("plain", "trained w/o dropout", C_TEST),
                           ("chdrop", "trained w/ electrode dropout", C_VAL)):
        grp = rb[rb.train == name].sort_values("k")
        ax.plot(grp.k, grp.test_CER, "o-", ms=3, lw=1.3, color=col, label=lab)
    ax.set(xlabel="intact electrodes per band at test time", ylabel="test CER (%)",
           title="(b) Electrode failure (test only)", xticks=[4, 8, 12, 16], ylim=(0, 105))
    ax.legend(fontsize=6.5, loc="center left")
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(FIG / "fig_aug_robust.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    arch_table()
    curves()
    studies()
    aug_robust()
    print("ok")
