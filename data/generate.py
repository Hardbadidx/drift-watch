"""Write sample CSVs to try the command line on:
  data/reference.csv       10,000 reference orders (the same as the experiments use)
  data/batch_clean.csv     1,000 orders from a normal weekday
  data/batch_drifted.csv   1,000 orders where 3% of delivery_km arrived in metres
                           and 4% of payments use a new method, 'crypto'
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from driftwatch.data import COLUMNS, apply_drift, generate_clean_batch, generate_reference, write_csv  # noqa: E402

if __name__ == "__main__":
    write_csv(generate_reference(), os.path.join(HERE, "reference.csv"), COLUMNS)
    rng = np.random.default_rng(42)
    write_csv(generate_clean_batch(rng, 1000, "weekday"), os.path.join(HERE, "batch_clean.csv"), COLUMNS)
    b = generate_clean_batch(rng, 1000, "weekday")
    b = apply_drift(b, "unit_error", "delivery_km", 0.03, rng)
    b = apply_drift(b, "new_category", "payment_method", 0.04, rng)
    write_csv(b, os.path.join(HERE, "batch_drifted.csv"), COLUMNS)
    print("wrote reference.csv, batch_clean.csv, batch_drifted.csv in", HERE)
