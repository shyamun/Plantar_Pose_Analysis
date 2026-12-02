"""core/parallel.py: same results, same order, as a plain loop."""
import numpy as np

import dynamic_demo as D
import dynamic_gait as G
from core import parallel


def _square(x):
    return x * x


def test_map_ordered_matches_serial_and_keeps_order():
    items = list(range(60))
    ref = [_square(i) for i in items]
    assert parallel.map_ordered(_square, items, min_parallel=2, mode="serial") == ref
    assert parallel.map_ordered(_square, items, min_parallel=2) == ref          # process pool (or its fallback)
    assert parallel.map_ordered(_square, items, min_parallel=2, mode="threads") == ref
    assert list(parallel.imap_ordered(_square, items, min_parallel=2)) == ref
    assert parallel.map_ordered(_square, [], min_parallel=2) == []


def test_heatmap_rendering_is_identical_in_the_pool():
    mat = D.VirtualWalkMat(seed=2)
    jobs = [(mat.frame(k), 600.0, 4, 45.0, 135.0) for k in range(40)]
    serial = [G._render_job(j) for j in jobs]
    pooled = parallel.map_ordered(G._render_job, jobs, min_parallel=2)
    assert all(np.array_equal(a, b) for a, b in zip(serial, pooled))


def test_progress_callback():
    seen = []
    parallel.map_ordered(_square, list(range(30)), min_parallel=2, progress=lambda d, t: seen.append((d, t)))
    assert seen[-1] == (30, 30)


def teardown_module(_m):
    parallel.shutdown()
