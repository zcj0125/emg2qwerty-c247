"""Writes small *synthetic* HDF5 sessions with the same format and session
names as config/user/single_user.yaml, for CPU smoke-testing the pipeline
without the real dataset. Never use these for reported results.

    python scripts/make_fake_data.py --out data_fake --seconds 30
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_fake")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--config", default="config/user/single_user.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))["dataset"]
    sessions = [s["session"] for split in ("train", "val", "test") for s in cfg[split]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    fs = 2000
    letters = list("abcdefghijklmnopqrstuvwxyz")

    for name in sessions:
        T = int(args.seconds * fs)
        t0 = 1.6e9
        dt = np.dtype(
            [("emg_left", "<f4", (16,)), ("emg_right", "<f4", (16,)), ("time", "<f8")]
        )
        ts = np.zeros(T, dtype=dt)
        ts["time"] = t0 + np.arange(T) / fs
        ts["emg_left"] = rng.normal(0, 1, (T, 16)).astype("f4")
        ts["emg_right"] = rng.normal(0, 1, (T, 16)).astype("f4")
        keys, t = [], t0 + 0.5
        while t < t0 + args.seconds - 0.5:
            k = rng.choice(letters)
            keys.append({"key": k, "start": t, "end": t + 0.08})
            # make the synthetic EMG weakly informative about the key
            i = int((t - t0) * fs)
            ch = letters.index(k) % 16
            ts["emg_left"][i : i + 100, ch] += 5.0
            t += rng.uniform(0.15, 0.4)
        with h5py.File(out / f"{name}.hdf5", "w") as f:
            g = f.create_group("emg2qwerty")
            g.create_dataset("timeseries", data=ts)
            g.attrs["keystrokes"] = json.dumps(keys)
            g.attrs["prompts"] = json.dumps([])
            g.attrs["session_name"] = name
            g.attrs["user"] = "89335547"
            g.attrs["condition"] = "on_keyboard"
            g.attrs["duration_mins"] = args.seconds / 60
    print(f"wrote {len(sessions)} fake sessions to {out}")


if __name__ == "__main__":
    main()
