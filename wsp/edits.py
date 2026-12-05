"""Weight edits for the Conformer, written by reading the weights (WSP).

Each edit is a function ``edit(sd: dict[str, Tensor]) -> None`` that modifies a
state_dict *in place* (the caller always passes a fresh copy of the original).
Register an edit in ``EDITS`` with a one-line rationale; ``apply_edits.py``
composes registered edits and writes a new checkpoint.

Helper primitives below are generic; the registered edits are the
model-specific programs derived from inspecting this checkpoint.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

HEAD_W = "head.0.weight"  # (num_classes=99, d_model=256)
HEAD_B = "head.0.bias"  # (99,)
BLANK = 98  # charset().null_class


# --------------------------------------------------------------------------- primitives


def shift_bias(sd, classes: list[int], delta: float, key: str = HEAD_B) -> None:
    """Add ``delta`` to output logits of ``classes`` (log-prior shift)."""
    sd[key][classes] += delta


def project_out_rows(sd, key: str, direction: torch.Tensor, rows=None) -> None:
    """W[rows] <- W[rows] (I - u u^T): remove the component of each selected
    output row along input direction u (unit-normalised)."""
    u = direction / direction.norm()
    W = sd[key]
    idx = slice(None) if rows is None else rows
    W[idx] -= (W[idx] @ u)[:, None] * u[None, :]


def project_out_outputs(sd, key: str, direction: torch.Tensor, bias_key: str | None = None) -> None:
    """W <- (I - u u^T) W: stop a layer from writing along output direction u
    (the Exp-8 style 'subtract a direction from output columns')."""
    u = direction / direction.norm()
    W = sd[key]
    W -= u[:, None] * (u[None, :] @ W)
    if bias_key is not None:
        sd[bias_key] -= u * (u @ sd[bias_key])


def blend_rows(sd, key: str, dst: int, src: int, alpha: float) -> None:
    """Move class ``dst``'s readout row toward/away from ``src`` (alpha<0 = separate)."""
    W = sd[key]
    W[dst] = W[dst] + alpha * (W[src] - W[dst])


# --------------------------------------------------------------------------- model-specific edits

_SUBSPACE = Path(__file__).resolve().parent / "runs" / "session_subspace.pt"


def session_blind_head(k: int) -> Callable[[dict], None]:
    """Exp-8-style direction removal. diagnose_sessions.py found that the head
    reads 3-4x more than chance from the top between-session principal directions
    of the final features (estimated on TRAINING sessions only), and that a new
    session's offset along them produces ~90% of its logit shift. Make the
    readout blind to the top-k such directions:  W <- W (I - U U^T), with the
    bias compensated so logits at the training-feature mean are unchanged:
    b <- b + W U U^T mu."""

    def edit(sd):
        d = torch.load(_SUBSPACE)
        W = sd[HEAD_W]
        U, mu = d["U"][:, :k].to(W), d["mu"].to(W)
        P = U @ U.T
        sd[HEAD_B] += W @ P @ mu
        sd[HEAD_W] = W - W @ P

    return edit


def session_blind_keys(k: int) -> Callable[[dict], None]:
    """Refinement after session_blind_k* (val: substitutions fell 9.19->8.04 but
    deletions rose 2.79->11.79): the between-session directions also carry the
    blank-vs-keystroke decision. So only make the *choice between keys* blind:
    for every non-blank row c,  W_c <- W_c - (W_c - m) U U^T  with m the mean
    non-blank row. All key logits then move together along U (blank-vs-key
    contrast along U is preserved), but their differences no longer depend on U.
    Bias compensated at the training mean as before. Blank row untouched."""

    def edit(sd):
        d = torch.load(_SUBSPACE)
        W = sd[HEAD_W]
        U, mu = d["U"][:, :k].to(W), d["mu"].to(W)
        P = U @ U.T
        keys = [c for c in range(W.shape[0]) if c != BLANK]
        D = W[keys] - W[keys].mean(0, keepdim=True)  # key rows relative to their mean
        sd[HEAD_B][keys] += D @ P @ mu
        W[keys] = W[keys] - D @ P

    return edit


_QWERTY = ["1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm"]
_POS = {c: (r, i + 0.25 * r) for r, row in enumerate(_QWERTY) for i, c in enumerate(row)}


def _neighbors() -> dict[int, list[int]]:
    """class index -> class indices of physically adjacent letter keys."""
    from emg2qwerty.charset import charset

    cs = charset()
    lab = {c: cs.str_to_labels(c)[0] for c in _POS}
    out = {}
    for a, (r1, c1) in _POS.items():
        nb = [lab[b] for b, (r2, c2) in _POS.items() if b != a and ((r1 - r2) ** 2 + (c1 - c2) ** 2) ** 0.5 <= 1.15]
        out[lab[a]] = nb
    return out


def keyboard_smooth(alpha: float) -> Callable[[dict], None]:
    """read_model.py: 66% of val errors are substitutions, 68% of those between
    physically adjacent keys, made with ~0.91 confidence, so the beam+LM decoder
    cannot overrule them. Pull every key's readout row (and bias) a fraction
    alpha toward the mean of its keyboard neighbours' rows:
        W_c <- W_c + alpha (mean_{n in N(c)} W_n - W_c)
    This shrinks logit margins only between confusable neighbours (structured
    uncertainty for the LM to resolve); blank and non-letter rows untouched."""

    def edit(sd):
        W, b = sd[HEAD_W], sd[HEAD_B]
        W0, b0 = W.clone(), b.clone()
        for c, nb in _neighbors().items():
            W[c] = W0[c] + alpha * (W0[nb].mean(0) - W0[c])
            b[c] = b0[c] + alpha * (b0[nb].mean() - b0[c])

    return edit


def keyboard_smooth_comp(alpha: float) -> Callable[[dict], None]:
    """keyboard_smooth(alpha) + one scalar added to all key biases so the
    keystroke rate on TRAINING sessions equals the original model's (greedy val
    showed uncompensated smoothing turns peaks into blanks: del 2.79->5.65 at
    alpha=0.2). Offset from calibrate_keyrate.py (train-only, label-free)."""

    def edit(sd):
        import json

        off = json.loads((_SUBSPACE.parent / "kbd_comp.json").read_text())[str(alpha)]
        keyboard_smooth(alpha)(sd)
        keys = [c for c in range(sd[HEAD_W].shape[0]) if c != BLANK]
        sd[HEAD_B][keys] += off

    return edit


def temperature(T: float) -> Callable[[dict], None]:
    """Control for keyboard_smooth: uniform softening logits/T. Greedy output is
    invariant; under beam+LM this is ~equivalent to raising the LM weight, i.e.
    a decoder-hyperparameter change rather than a structural one."""

    def edit(sd):
        sd[HEAD_W] /= T
        sd[HEAD_B] /= T

    return edit


# --------------------------------------------------------------------------- registered edits

EDITS: dict[str, tuple[Callable[[dict], None], str]] = {
    "identity": (lambda sd: None, "no-op; sanity check that the pipeline reproduces the original CER"),
    **{
        f"session_blind_k{k}": (session_blind_head(k), f"head blind to top-{k} between-session feature directions (train-estimated)")
        for k in (1, 2, 4)
    },
    **{
        f"session_blind_keys_k{k}": (session_blind_keys(k), f"key-vs-key readout blind to top-{k} between-session directions; blank-vs-key kept")
        for k in (1, 2, 4, 8)
    },
    **{f"kbd_smooth_{a}": (keyboard_smooth(a), f"pull key readout rows {a:.0%} toward keyboard neighbours") for a in (0.1, 0.2, 0.3, 0.4, 0.5)},
    **{f"kbd_smooth_comp_{a}": (keyboard_smooth_comp(a), f"keyboard smoothing {a:.0%} + train-calibrated keystroke-rate compensation") for a in (0.2, 0.3, 0.4)},
    **{f"temp_{t}": (temperature(t), f"uniform logit temperature {t} (control)") for t in (1.5, 2.0)},
}
