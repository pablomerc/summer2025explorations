"""Download + preprocess the CAMELS Multifield Dataset maps used here.

Maps_Mcdm_IllustrisTNG_LH_z=0.00.npy: (15000, 256, 256) float32, ~3.9 GB.
URL scheme verified 2026-08-06 (see CMD docs if it 404s again — the data dir
gained per-suite subdirectories in 2024, so older flat URLs are stale).
"""

import argparse
import os
import subprocess
import sys

import numpy as np

import data as data_mod

BASE = ("https://users.flatironinstitute.org/~fvillaescusa/priv/"
        "DEPnzxoWlaTQ6CjrXqsm0vYi8L7Jy/CMD/2D_maps/data/IllustrisTNG")
FILES = [data_mod.RAW_NAME, data_mod.PARAMS_NAME]
EXPECTED_SHAPE = (15000, 256, 256)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=data_mod.DEFAULT_DATA_DIR)
    p.add_argument("--res", type=int, default=64)
    p.add_argument("--prepare", action="store_true",
                   help="also build processed splits + stats at --res")
    args = p.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    for name in FILES:
        dst = os.path.join(args.data_dir, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            print(f"[download] {name} present")
            continue
        url = f"{BASE}/{name}"
        print(f"[download] {url}")
        subprocess.check_call(["curl", "-L", "-C", "-", "-o", dst, url])

    maps = np.load(os.path.join(args.data_dir, data_mod.RAW_NAME), mmap_mode="r")
    assert maps.shape == EXPECTED_SHAPE, f"unexpected shape {maps.shape}"
    assert np.asarray(maps[:10]).min() > 0, "maps must be strictly positive"
    print(f"[download] verified {maps.shape} {maps.dtype}")

    if args.prepare:
        out = data_mod.prepare(args.data_dir, args.res)
        print(f"[download] processed -> {out}")


if __name__ == "__main__":
    main()
