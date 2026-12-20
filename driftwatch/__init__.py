"""Drift Watch: data-drift and data-quality monitor for tabular batches."""
from .config import THRESHOLDS
from .monitor import check_batch, decide, fit_reference, monitor, read_csv, write_csv
from .report import render_html

__all__ = ["THRESHOLDS", "check_batch", "decide", "fit_reference", "monitor", "read_csv", "write_csv", "render_html"]
__version__ = "1.0.0"
