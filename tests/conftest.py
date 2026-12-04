import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # make tests/graphs.py importable

import graphs  # noqa: E402


@pytest.fixture(params=sorted(graphs.SMALL))
def small_graph(request):
    """Each small hand-made / synthetic graph (empty rows, degree 1, star, path, power-law)."""
    return graphs.SMALL[request.param]()


@pytest.fixture(scope="session")
def hub_graph():
    """Graph with one row of 10⁵ neighbors (built once per session)."""
    return graphs.hub()
