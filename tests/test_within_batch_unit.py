"""Static sums within a cost searched for several neighbouring sources at once."""

import numpy as np
import pandas as pd
import pytest

from iduedu import aggregate_objects, centrality
from iduedu.graph import within
from tests.test_timetable_window_reuse_unit import grid_timetable_graph

pytestmark = pytest.mark.unit


@pytest.fixture
def force_lanes(monkeypatch):
    """Run ``sum_within`` with a fixed batch width (1: one search per source)."""

    def force(lanes):
        monkeypatch.setattr(within, "_batch_lanes", lambda *args: lanes)

    return force


@pytest.mark.parametrize("lanes", [4, 8])
@pytest.mark.parametrize("cutoffs", [[5.0, 12.0], None])
def test_batched_centrality_matches_one_search_per_source(force_lanes, lanes, cutoffs):
    graph = grid_timetable_graph()
    opts = {"measures": ["reach", "harmonic", "gravity"], "cutoffs": cutoffs, "weight": "time_min", "beta": 0.2}
    force_lanes(1)
    expected = centrality(graph, **opts)
    force_lanes(lanes)
    actual = centrality(graph, **opts)
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-12, atol=0)


def test_batched_sums_keep_the_input_order_and_duplicates(force_lanes):
    graph = grid_timetable_graph()
    objects = pd.DataFrame({"graph_node_id": [3, 9, 30, 45], "value": [2.0, 3.0, 7.0, 1.5]})
    origins = [48, 0, 24, 0, 17, 5, 48, 33, 11]
    opts = {"origins_nodes": origins, "gdf_objects": objects, "columns": ["value"], "weight": "time_min"}
    force_lanes(1)
    expected = aggregate_objects(graph, 10, **opts)
    force_lanes(4)
    actual = aggregate_objects(graph, 10, **opts)
    pd.testing.assert_frame_equal(actual, expected, rtol=1e-12)


def test_batch_width_follows_the_overlap_of_the_searches(monkeypatch):
    graph = grid_timetable_graph()
    csr = within._search_graph(graph, weight="time_min", cutoff=None, reverse=False)
    every = np.arange(csr.n_nodes, dtype=np.int32)
    unlimited, none = np.array([np.inf], np.float32), np.array([0.0], np.float32)
    monkeypatch.setattr(within, "BATCH_MIN_SOURCES", 20)
    monkeypatch.setattr(within, "BATCH_OVERLAP", {8: 100.0, 4: 10.0})
    # Few sources never batch; every node as a source with an unlimited cutoff overlaps fully.
    assert within._batch_lanes(csr, every[:10], unlimited, None) == 1
    assert within._batch_lanes(csr, every, unlimited, None) == 8
    # Every fourth node: about a quarter of the reached nodes are other sources.
    assert within._batch_lanes(csr, every[::4], unlimited, None) == 4
    assert within._batch_lanes(csr, every, none, None) == 1
    monkeypatch.setattr(within, "BATCH_MEMORY_BYTES", 1)
    assert within._batch_lanes(csr, every, unlimited, None) == 1


def test_spatial_order_groups_close_nodes():
    graph = grid_timetable_graph()
    sources = np.arange(49, dtype=np.int32)
    within._search_graph(graph, weight="time_min", cutoff=None, reverse=False)
    order = within._spatial_order(graph, sources)
    assert sorted(order.tolist()) == list(range(49))
    xs, ys = within._node_coordinates(graph)
    steps = np.hypot(np.diff(xs[sources[order]]), np.diff(ys[sources[order]]))
    # Along a Hilbert curve on a grid, consecutive points are neighbours.
    assert np.median(steps) == pytest.approx(100.0)
