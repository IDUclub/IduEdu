"""All-to-all OD tables from a contraction hierarchy (``od_matrix(method="ch")``)."""

import numpy as np
import pytest
from scipy import sparse

from iduedu import iter_od_matrix, od_matrix
from iduedu.graph import routing
from tests.factories import disconnected_graph, undirected_line_graph
from tests.test_point_to_point_unit import _grid_graph

pytestmark = [pytest.mark.unit, pytest.mark.rust]


def _close(a, b):
    finite = np.isfinite(b)
    assert np.array_equal(np.isfinite(a), finite)
    np.testing.assert_allclose(a[finite], b[finite], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("cutoff", [None, 6.5])
@pytest.mark.parametrize("zero_every", [None, 4])
def test_hierarchy_matches_dijkstra(directed, cutoff, zero_every):
    graph = _grid_graph(11, directed=directed, seed=3, zero_every=zero_every)
    rng = np.random.default_rng(0)
    nodes = graph.nodes_gdf.index.to_numpy()
    origins = rng.choice(nodes, 40)  # repeated origins
    destinations = rng.choice(nodes, 55)
    params = {"origins_nodes": origins, "destination_nodes": destinations, "weight": "time_min", "cutoff": cutoff}
    want = od_matrix(graph, **params, method="dijkstra", distance_format="dense")
    got = od_matrix(graph, **params, method="ch", distance_format="dense")
    assert got.shape == (len(origins), len(destinations))
    _close(got, want)


@pytest.mark.parametrize("distance_format", ["frame", "sparse"])
def test_hierarchy_formats(distance_format):
    graph = disconnected_graph()
    nodes = graph.nodes_gdf.index.to_numpy()
    params = {"origins_nodes": nodes, "destination_nodes": nodes[::-1], "distance_format": distance_format}
    want = od_matrix(graph, **params, method="dijkstra")
    got = od_matrix(graph, **params, method="ch")
    if distance_format == "sparse":
        assert isinstance(got, sparse.csr_array)
        # Zero costs (a node to itself) are kept as explicit entries, as in the Dijkstra table.
        assert got.nnz == want.nnz
        _close(got.toarray(), want.toarray())
    else:
        assert got.index.equals(want.index) and got.columns.equals(want.columns)
        assert got.attrs.keys() == want.attrs.keys()
        _close(got.sparse.to_dense().to_numpy(), want.sparse.to_dense().to_numpy())


def test_hierarchy_is_cached_with_the_matrix_and_used_by_auto(monkeypatch):
    graph = _grid_graph(7, seed=1)
    nodes = graph.nodes_gdf.index.to_numpy()
    params = {"origins_nodes": nodes, "destination_nodes": nodes, "weight": "time_min", "distance_format": "dense"}
    od_matrix(graph, **params, method="ch")
    hierarchy = graph._csr_cache[routing._HIERARCHY]  # pylint: disable=protected-access
    assert hierarchy is not None and hierarchy.n_nodes == len(nodes)

    calls = []
    monkeypatch.setattr(routing, "_kernel_search_many", lambda *args: calls.append(args))
    auto = od_matrix(graph, **params)  # served by the cached hierarchy, no Dijkstra search
    assert not calls
    monkeypatch.undo()
    _close(auto, od_matrix(graph, **params, method="dijkstra"))

    # An edit of the weights rebuilds the matrix and drops the hierarchy with it.
    graph.edges_gdf.loc[graph.edges_gdf.index[:5], "time_min"] = 50.0
    edited = od_matrix(graph, **params)
    assert graph._csr_cache[routing._HIERARCHY] is None  # pylint: disable=protected-access
    _close(od_matrix(graph, **params, method="ch"), edited)
    # Another weight has its own matrix and hierarchy.
    meters = {**params, "weight": "length_meter"}
    _close(od_matrix(graph, **meters, method="ch"), od_matrix(graph, **meters, method="dijkstra"))


def test_iter_od_matrix_blocks():
    graph = _grid_graph(8, seed=2)
    nodes = graph.nodes_gdf.index.to_numpy()
    params = {"origins_nodes": nodes, "destination_nodes": nodes[:20], "distance_format": "dense"}
    blocks = list(iter_od_matrix(graph, **params, method="ch", batch_size=25))
    _close(np.vstack(blocks), od_matrix(graph, **params, method="dijkstra"))


@pytest.mark.parametrize(
    "options",
    [
        {"output": "paths"},
        {"output": "both"},
        {"mode": "pairwise"},
    ],
)
def test_hierarchy_rejects_what_it_cannot_answer(options):
    graph = undirected_line_graph()
    nodes = graph.nodes_gdf.index.to_numpy()
    with pytest.raises(ValueError, match="method='ch'"):
        od_matrix(graph, origins_nodes=nodes, destination_nodes=nodes, method="ch", **options)


def test_rust_hierarchy_counts():
    graph = undirected_line_graph()
    matrix = routing._prepare_graph(graph, weight="time_min", cutoff=None, reverse=False)
    hierarchy = matrix.contract()
    assert hierarchy.n_nodes == 4
    assert sorted(hierarchy.ranks.tolist()) == [0, 1, 2, 3]
    assert hierarchy.nbytes > 0 and hierarchy.n_arcs >= matrix.n_arcs
    space = hierarchy.search_space(np.arange(4, dtype=np.int32), False, np.inf)
    assert (space >= 1).all()
    with pytest.raises(ValueError):
        hierarchy.distance_matrix(np.array([7], dtype=np.int32), np.array([0], dtype=np.int32), np.inf)
