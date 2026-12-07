# Weight-Space Programming (WSP) on the Conformer: methods, results, discussion

Notes for writing the report section (direction (f), "Further Exploration").
All numbers below come from `wsp/runs/ledger.jsonl` (every scored pass, in order)
and `wsp/runs/final_test.json`.

**Bottom line: no improvement.** The validation-selected edit made test CER
slightly worse (beam+LM 7.22 → 7.50; greedy 15.82 → 16.79). The original
Conformer remains our best model. This is a negative result with a mechanistic
explanation.

## 1. Idea and source

Takehi et al. [1] propose *weight-space programming*: an LLM reads a trained
network's raw weights, reasons about what they compute, and edits them directly
-- usually without gradients or further training -- using only a small budget
of forward passes as feedback. Their most relevant result (Exp. 8) removes one
harmful direction from two MLP layers of an 0.8B-parameter language model
(0.016% of weights) and greatly improves its benchmark scores; they also report
that editing "can remove an obstacle but cannot add a missing ability".

We asked: **can an LLM, reading our trained Conformer's weights and its error
patterns, find a small weight edit that lowers CER?** The LLM was Claude
(Anthropic, Claude Code, model Opus 5.5), with a Python sandbox.

## 2. Protocol

- Model: Conformer, seed 1501 (`logs/arch/2026-11-25_10-22-30_conformer_s1501`,
  best-val checkpoint `epoch=36-step=4440.ckpt`); val CER 13.93 / test 15.82
  greedy, 9.04 / 7.22 beam+LM. Seed 1501 rather than 1502 (val 13.40) because
  the gap is ~1 std of the seed spread (0.38) and seed 1501 is the checkpoint
  behind our beam+LM table row.
- The original checkpoint is kept as a read-only, SHA-256-verified copy
  (`checkpoints/conformer_s1501_ORIGINAL.ckpt`, not in git: 80 MB). Edits are
  applied to copies (`wsp/apply_edits.py`).
- Feedback budget: at most 50 scored **validation** passes, all logged. 17 were
  used during exploration. **Test was scored once**, at the end
  (`wsp/final_test.py` refuses to run twice).
- No gradients, no training, no labels from val/test inside any edit.
  Statistics used to construct edits come from **training** sessions only
  (exception: the AdaBN control, which uses unlabeled EMG of the evaluated session).
- Evaluation is identical to `emg2qwerty.train` (same transforms, windowing,
  chunked test inference, decoders and CER metric); the harness reproduces the
  table numbers exactly (val 13.9344, test 15.8202, beam+LM test 7.2185).

## 3. Reading the model (no edits)

`wsp/read_model.py` → `wsp/runs/read_report.txt`;
`wsp/diagnose_sessions.py` (training sessions only).

| Observation | Number |
|---|---|
| Error mix on val (greedy) | 415 substitutions, 126 deletions, 88 insertions (of 4,514 chars) |
| Substitutions between adjacent keys | 272 of 402 main-block substitutions (68%) |
| Substitutions within the same hand | 355 of 402 (88%) |
| Most frequent confusions (true→pred) | t→r 20, l→p 19, r→t 13, u→i 12, g→t 11, m→n 11, c→d 10, b→n 10 |
| Mean probability of non-blank predictions | 0.91; only 0.3% of frames have top-2 margin < 0.2 |
| Deletions inside doubled letters | 13 of 126 (no CTC repeated-letter collapse problem) |
| Between-session variance of final features | 0.93% of frame variance |
| Head weight in top-2 between-session directions | 2.79% vs 0.78% for a random 2-D subspace (3.6×) |
| Val-session offset explained by those 2 directions | 70% of the offset, causing 92% of the resulting logit shift |
| Input normaliser (BatchNorm) stats of val session | within the spread of the 15 training sessions |

Interpretation: errors are dominated by confident confusions between keys
struck by the same finger/hand -- plausibly a limit of what the wrist sEMG
resolves, not a mis-set weight. The readout does lean on session-identity
directions, which looked like an "obstacle" in the sense of [1].

## 4. Edits tried (validation, CER %; Sub / Ins / Del)

Baseline: greedy **13.93** (9.19 / 1.95 / 2.79); beam+LM **9.04** (4.56 / 2.46 / 2.02).

| # | Edit (hypothesis) | Decoder | Val CER | Sub / Ins / Del |
|---|---|---|---|---|
| H1 | Head blind to top-k between-session directions, W ← W(I − UUᵀ), bias-compensated (Exp-8 style) k=1 / 2 / 4 | greedy | 16.70 / 18.81 / 20.43 | del rose to 6.89 / 9.35 / 11.79 |
| H1b | Same, but only key-vs-key differences made blind (blank-vs-key kept), k=1 / 2 / 4 | greedy | 14.78 / 15.18 / 15.46 | 9.53 / 1.91 / 3.35 (k=1) |
| H2 | Keyboard smoothing: pull each letter/digit readout row α toward the mean of its QWERTY neighbours, α=0.2 / 0.4 | greedy | 15.33 / 21.82 | del 5.65 / 12.56 |
| H2c | H2 + one scalar key-bias offset restoring the train keystroke rate (3.14%), α=0.2 / 0.4 | greedy | 14.02 / 16.06 | 8.99 / 1.62 / 3.41 (α=0.2) |
| H2c | same, α=0.2 / **0.3** | beam+LM | 9.11 / **8.97** | 4.50 / 2.33 / 2.28; **4.63 / 2.13 / 2.22** |
| ctrl | Uniform temperature T=1.5 on the head | beam+LM | 10.99 | 4.59 / 4.41 / 1.99 |
| H3 | AdaBN: re-estimate BatchNorm stats on the unlabeled evaluated session — input normaliser only / all BN | greedy | 15.22 / 14.91 | 10.12 / 1.77 / 3.32; 9.90 / 1.99 / 3.01 |

What each told us:
- **H1 falsified.** The session directions also carry the *keystroke vs blank*
  decision (sessions differ in typing activity), so removing them suppresses
  keystrokes. Its fall in substitutions is an artefact: deleted characters
  cannot be substituted.
- **H1b falsified.** Even restricted to the key-vs-key readout, those
  directions carry real key information.
- **H2/H2c neutral.** Softening only between keyboard neighbours does not hurt
  beam+LM (unlike uniform softening, which doubles insertions), but the LM does
  not use the extra uncertainty: substitutions did not fall.
- **H3 falsified**, consistent with the reading: the val session's input
  statistics are not shifted, so re-estimation from ~19 min of one session
  only adds noise.

## 5. Final edit and test result (test scored once)

Selected by val beam+LM: **H2c, α = 0.3**
(`python wsp/apply_edits.py --edits kbd_smooth_comp_0.3 --out conformer_s1501_wsp`).

What it changes (output layer only; everything before it is untouched):
1. For each of the 36 letter/digit keys c: W_c ← W_c + 0.3·(mean_{n∈N(c)} W_n − W_c),
   same for b_c, where N(c) = physically adjacent keys on the staggered QWERTY
   grid (centre distance ≤ 1.15 key widths: left/right plus the nearest diagonal
   above and below; e.g. N(t) = 5, r, y, g; N(n) = h, b, m).
2. +1.350 added to all 98 non-blank biases, chosen so the mean P(non-blank) on
   training sessions equals the original's (0.0314).

Size: 9,216 weights + 98 biases = **9,314 of 6,720,419 parameters (0.14%)**.

| Split / decoder | Original | WSP-edited | Δ | Sub / Ins / Del (orig → edited) |
|---|---|---|---|---|
| Val greedy | 13.93 | 14.84 | +0.91 | 9.19/1.95/2.79 → 9.37/1.51/3.97 |
| Val beam+LM | 9.04 | 8.97 | −0.07 | 4.56/2.46/2.02 → 4.63/2.13/2.22 |
| **Test greedy** | **15.82** | 16.79 | **+0.97** | 11.35/2.20/2.27 → 11.91/1.73/3.16 |
| **Test beam+LM** | **7.22** | 7.50 | **+0.28** | 4.19/0.82/2.20 → 4.34/0.89/2.27 |

The val gain (−0.07, ≈3 characters) was noise, and it came from fewer
**insertions**, not fewer substitutions, i.e. not from the intended mechanism.
Test has few insertions to remove (0.82), so it did not transfer.

## 6. Discussion points

1. **Reading the weights was more useful than writing them.** The analysis
   localised the residual error: same-finger/same-hand neighbour confusions made
   with high confidence. The only fix for these that worked in our project is
   external context (the 6-gram character LM: 15.8 → 7.2 test CER).
2. **This agrees with the caveat in [1]:** edits can remove an obstacle but not
   add a missing ability. Our failures look like missing ability (finger-level
   resolution), not an obstacle.
3. **Entangled directions.** The directions that differ between sessions also
   encode typing activity and key identity, so "remove the nuisance direction"
   (the Exp-8 recipe) does not carry over to sEMG: the session effect is not a
   separable nuisance at the readout.
4. **Model already well calibrated for CTC.** Peaks are sharp (mean width 1.2
   frames), blank behaviour is sane (doubled letters mostly survive), and input
   statistics of a new session lie inside the training range -- there was no
   simple calibration bug to edit away.
5. **Selection noise.** With one val session (4,514 chars), differences below
   ~0.2 CER points are within noise; the selected edit illustrates how a tiny
   val gain can reverse on test.
6. **Limits:** one seed, one subject, one val session; head-level and BN-level
   edits only (edits inside the attention/conv blocks were not attempted).

## 7. Data issue found (affects anyone training locally)

The locally downloaded `data/*.hdf5` files were **misnamed**: in all 17 files the
session stored inside (`emg2qwerty.attrs['session_name']`, confirmed by the
recording start timestamps to within 1 s) differs from the filename. The
"val" filename actually contained the test session, and the "test" filename a
training session. VM/Colab runs used correctly named data, so the report's
numbers are unaffected. `data_by_session/` (symlinks by internal session name;
not in git) is what the WSP harness uses. Check your copy with:

```python
import h5py, glob, os
for f in sorted(glob.glob("data/*.hdf5")):
    s = h5py.File(f)["emg2qwerty"].attrs["session_name"]
    print("OK " if os.path.basename(f)[:-5] == s else "BAD", f)
```

## 8. AI usage (for the AI Usage Statement)

Claude (Anthropic; Claude Code, Opus 5.5) was the "weight-reading LLM" of this
experiment: it wrote the analysis scripts, read the weight/error dumps, proposed
the hypotheses and the edits, and ran the evaluations under the protocol above.
It also set up the local environment and recovered the checkpoint from GCP.
All numbers were produced by the scripts in `wsp/` and can be reproduced.

## 9. Reproduce

```bash
python wsp/backup_checkpoint.py logs/arch/2026-11-25_10-22-30_conformer_s1501
python wsp/read_model.py                 # reading report
python wsp/diagnose_sessions.py          # session subspace (train only)
python wsp/try_edits.py session_blind_k1 session_blind_keys_k1 kbd_smooth_comp_0.2
python wsp/calibrate_keyrate.py 0.2 0.3 0.4
python wsp/try_edits.py --beam kbd_smooth_comp_0.3
python wsp/adabn.py front all
python wsp/apply_edits.py --edits kbd_smooth_comp_0.3 --out conformer_s1501_wsp
python wsp/final_test.py checkpoints/conformer_s1501_wsp.ckpt   # once only
```
Environment setup: `wsp/README.md`.

## References

[1] Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab. "Sparks of
Weight-Space Programming: LLMs can natively read & write neural network
weights." Blog post, MIT CSAIL, November 2026.
https://rikiyat.github.io/blog/weight-space-programming/

```bibtex
@misc{takehi2026weightspace,
  title        = {{Sparks of Weight-Space Programming: LLMs can natively read \& write neural network weights}},
  author       = {Takehi, Rikiya and Teoh, Jayden and Zhang, Alex and Khattab, Omar},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://rikiyat.github.io/blog/weight-space-programming/}},
  note         = {Blog post}
}
```
