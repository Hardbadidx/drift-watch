"""Record SHA-256 hashes of the files that decide every alert.

Run once after dev tuning. tests/test_reproduce.py and CI fail if any of
these files changes afterwards. Line endings are normalised so a Windows
checkout gives the same hashes.
"""
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = ["driftwatch/config.py", "driftwatch/monitor.py", "driftwatch/stats.py", "driftwatch/data.py"]


def digest(rel: str) -> str:
    with open(os.path.join(ROOT, rel), "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def read_frozen() -> dict:
    out = {}
    with open(os.path.join(ROOT, "eval", "FROZEN.txt")) as fh:
        for line in fh:
            if line.strip() and not line.startswith("#"):
                h, rel = line.split()
                out[rel] = h
    return out


if __name__ == "__main__":
    if os.path.exists(os.path.join(ROOT, "eval", "FROZEN.txt")) and "--force" not in sys.argv:
        sys.exit("FROZEN.txt already exists; the rules are frozen.")
    with open(os.path.join(ROOT, "eval", "FROZEN.txt"), "w") as fh:
        fh.write("# Frozen after dev tuning, before the held-out set was written.\n")
        for rel in FROZEN:
            fh.write(f"{digest(rel)}  {rel}\n")
    print(open(os.path.join(ROOT, "eval", "FROZEN.txt")).read())
