import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

import pytest  # noqa: E402

from driftwatch.data import generate_reference  # noqa: E402
from driftwatch.profile import build_profile  # noqa: E402


@pytest.fixture(scope="session")
def reference():
    return generate_reference()


@pytest.fixture(scope="session")
def profile(reference):
    return build_profile(reference)
