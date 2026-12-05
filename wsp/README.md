# Weight-space programming (WSP) on the Conformer

**Results and report notes: [RESULTS.md](RESULTS.md)** (negative result: test beam+LM 7.22 → 7.50).

Direction (f): instead of more gradient training, an LLM (Claude, see AI Usage
Statement) reads the trained Conformer's weights, diagnoses its errors, and
edits weights directly, after Takehi et al., "Sparks of Weight-Space
Programming" (2026). Validation is the only feedback; test is scored once.

## Environment

```bash
<conda-base>/bin/python -m venv --system-site-packages .venv   # reuses conda torch 2.11+cu128 (RTX 5060 needs >= cu128)
.venv/bin/pip install pytorch-lightning==1.8.6 hydra-core==1.3.2 omegaconf==2.3.0 torchmetrics==0.11.4 \
    "python-levenshtein>=0.25" unidecode==1.3.8 lightning-bolts==0.7.0 hydra-submitit-launcher==1.2.0 cython
# kenlm: the shipped Cython C++ does not compile on Python 3.13; regenerate it first
curl -L -o kenlm.zip https://github.com/kpu/kenlm/archive/master.zip && unzip kenlm.zip && cd kenlm-master
../.venv/bin/python -m cython --cplus -3 python/kenlm.pyx -o python/kenlm.cpp && ../.venv/bin/python -m pip install .
```

## Workflow

1. `python wsp/backup_checkpoint.py logs/arch/2026-11-25_10-22-30_conformer_s1501`
   copies the best-val checkpoint to `checkpoints/conformer_s1501_ORIGINAL.ckpt`
   (read-only, SHA-256 recorded). It is never modified.
2. `wsp/harness.py` loads a checkpoint, caches pre-head encoder features for
   val/test, and scores CER exactly as `emg2qwerty.train` does (greedy or
   beam+LM). Every scored pass is logged to `wsp/runs/ledger.jsonl`.
3. Edits are written as functions in `wsp/edits.py`, each with its rationale.
4. `python wsp/apply_edits.py --edits a,b --out conformer_s1501_wsp` writes the
   edited checkpoint plus a manifest (`.json`) of what changed and how many weights.
5. Final: score the original and the edited checkpoint once on test.

Note: `IER`/`DER` from `emg2qwerty.metrics` are named from the target's view;
the harness also reports `ins_conventional` / `del_conventional`.
