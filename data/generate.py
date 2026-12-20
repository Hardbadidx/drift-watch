"""Write the sample files: reference.csv, schema.json and a few example batches.

The full dev set (200 batches) is generated in memory by eval/run_dev.py, so
it does not need to live in the repository.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from driftwatch import data  # noqa: E402
from driftwatch.monitor import write_csv  # noqa: E402

SAMPLES = [
    ("clean", None, None),
    ("mean_shift", "income", 0.8),
    ("missing_spike", "credit_score", 0.25),
    ("new_category", "country", 0.08),
    ("out_of_range", "age", 0.06),
    ("category_mix", "device", 0.30),
]


def main():
    write_csv(data.reference(), os.path.join(HERE, "reference.csv"))
    with open(os.path.join(HERE, "schema.json"), "w") as fh:
        json.dump(data.SCHEMA, fh, indent=1)
    os.makedirs(os.path.join(HERE, "samples"), exist_ok=True)
    for i, (kind, col, level) in enumerate(SAMPLES):
        rng = np.random.default_rng([99, i])
        t = data.sample(rng, 2000, data.jitter_pop(rng, data.DEFAULT_POP))
        name = "clean" if kind == "clean" else f"{kind}_{col}"
        if kind != "clean":
            data.apply_drift(rng, t, kind, col, level)
        write_csv(data.to_strings(t), os.path.join(HERE, "samples", f"{name}.csv"))
        print("wrote", name)


if __name__ == "__main__":
    main()
