"""Collects every logs/<exp>/<run>/results.json into results/all_results.csv
and prints a mean ± std table per (exp_name, tag) across seeds.

    python scripts/collect_results.py [--logs logs] [--out results]
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--exclude", nargs="*", default=["smoke", "arch_eval"])
    ap.add_argument("--tex", default="report/tables", help="dir for LaTeX tables")
    args = ap.parse_args()

    rows = []
    for f in sorted(Path(args.logs).glob("*/*/results.json")):
        r = json.loads(f.read_text())
        if r.get("exp_name") in args.exclude:
            continue
        tag = r.get("tag") or ""
        m = re.match(r"(.*)_s(\d+)$", tag)
        rows.append(
            {
                "exp_name": r.get("exp_name"),
                "tag": m.group(1) if m else tag,
                "seed": int(m.group(2)) if m else None,
                "num_params": r.get("num_params"),
                "epochs": r.get("epochs"),
                "decoder": (r.get("decoder") or "").split(".")[-1],
                "val_CER": r["val"].get("val/CER"),
                "test_CER": r["test"].get("test/CER"),
                "test_SER": r["test"].get("test/SER"),
                # NOTE: emg2qwerty.metrics computes Levenshtein.editops(pred, target),
                # so its "IER"/"DER" are named from the target's point of view.
                # Standard convention: insertion = model emitted an extra char.
                # We therefore swap them here: ins <- DER, del <- IER.
                "test_ins": r["test"].get("test/DER"),
                "test_del": r["test"].get("test/IER"),
                "run_dir": str(f.parent),
            }
        )
    if not rows:
        print("no results found")
        return
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "all_results.csv", index=False)

    agg = (
        df.groupby(["exp_name", "tag"])
        .agg(
            n=("seed", "count"),
            params_M=("num_params", lambda x: x.iloc[0] / 1e6),
            val_CER=("val_CER", "mean"),
            val_std=("val_CER", "std"),
            test_CER=("test_CER", "mean"),
            test_std=("test_CER", "std"),
            test_SER=("test_SER", "mean"),
            test_ins=("test_ins", "mean"),
            test_del=("test_del", "mean"),
        )
        .reset_index()
        .round(2)
    )
    agg.to_csv(out / "summary.csv", index=False)
    for exp, g in agg.groupby("exp_name"):
        print(f"\n## {exp}\n")
        print(g.drop(columns="exp_name").to_markdown(index=False))
    tex = Path(args.tex)
    tex.mkdir(parents=True, exist_ok=True)
    for exp, g in agg.groupby("exp_name"):
        (tex / f"{exp}.tex").write_text(_latex(g))
    print(f"\nwrote {out/'all_results.csv'}, {out/'summary.csv'} and LaTeX tables in {tex}")


def _pm(m, s) -> str:
    return f"{m:.1f}" if pd.isna(s) else f"{m:.1f} $\\pm$ {s:.1f}"


def _latex(g: pd.DataFrame) -> str:
    best = g.test_CER.min()
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Run & Params (M) & Val CER & Test CER & Sub / Ins / Del \\",
        r"\midrule",
    ]
    for _, r in g.iterrows():
        test = _pm(r.test_CER, r.test_std)
        if r.test_CER == best:
            test = r"\textbf{" + test + "}"
        tag = str(r.tag).replace("_", r"\_")
        lines.append(
            f"{tag} & {r.params_M:.2f} & {_pm(r.val_CER, r.val_std)} & {test} & "
            f"{r.test_SER:.1f} / {r.test_ins:.1f} / {r.test_del:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
