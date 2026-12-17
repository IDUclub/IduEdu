from itertools import combinations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from iduedu import _rust, group_distances_csr, od_matrix, steiner_tree, steiner_tree_csr
from tests.factories import directed_oneway_graph, multigraph_with_parallel_edges, tiny_walk_graph

pytestmark = pytest.mark.unit


def _matrix(n, arcs):
    if not arcs:
        return sparse.csr_matrix((n, n))
    rows, cols, weights = zip(*arcs)
    return sparse.coo_matrix((weights, (rows, cols)), shape=(n, n))


def _mst(vertices, arcs):
    component = {u: u for u in vertices}
    selected = []
    for u, v, w in sorted(arcs, key=lambda arc: arc[2]):
        left, right = component[u], component[v]
        if left != right:
            selected.append((u, v, w))
            component = {node: left if label == right else label for node, label in component.items()}
    return selected


def _exact(terminals, vertices, arcs):
    candidates = vertices - terminals
    optimum = np.inf
    for n in range(len(candidates) + 1):
        for extra in combinations(candidates, n):
            subset = terminals.union(extra)
            tree = _mst(subset, [arc for arc in arcs if arc[0] in subset and arc[1] in subset])
            if len(tree) == len(subset) - 1:
                optimum = min(optimum, sum(w for _, _, w in tree))
    return optimum


def _kmb(terminals, n, weights):
    sources = sorted(terminals)
    arcs = [(u, v, w) for (u, v), w in weights.items()]
    distances, parents = dijkstra(
        _matrix(n, arcs + [(v, u, w) for u, v, w in arcs]).tocsr(), indices=sources, return_predecessors=True
    )
    closure = [(i, j, distances[i, sources[j]]) for i, j in combinations(range(len(sources)), 2)]
    union = set()
    for i, j, _ in _mst(range(len(sources)), closure):
        node = sources[j]
        while node != sources[i]:
            parent = parents[i, node]
            union.add(tuple(sorted((node, parent))))
            node = parent
    tree = _mst({v for arc in union for v in arc}, [(u, v, weights[u, v]) for u, v in union])
    while True:
        degree = np.bincount([v for u, v, _ in tree for v in (u, v)], minlength=n)
        pruned = [(u, v, w) for u, v, w in tree if all(v in terminals or degree[v] > 1 for v in (u, v))]
        if len(pruned) == len(tree):
            return sum(w for _, _, w in tree)
        tree = pruned


@pytest.mark.parametrize("directed", [False, True])
def test_random_csr_exact_bound_and_kmb(directed):
    rng = np.random.default_rng(918)
    for n in range(6, 11):
        for _ in range(12):
            arcs = []
            for u, v in combinations(range(n), 2):
                if v == u + 1 or rng.random() < 0.35:
                    w = int(rng.integers(0, 10))
                    if directed:
                        arcs.append((u, v, w) if rng.random() < 0.5 else (v, u, w))
                    else:
                        arcs.extend([(u, v, w), (v, u, w)])
            groups = [[0, 1], [2], [3], [n - 1]]
            # Contract group [0, 1] and keep the cheapest representative per undirected pair.
            weights = {}
            for u, v, w in arcs:
                a, b = sorted((0 if u == 1 else u, 0 if v == 1 else v))
                if a != b:
                    weights[a, b] = min(weights.get((a, b), np.inf), w)
            terminals = {0, 2, 3, n - 1}
            optimum = _exact(terminals, set(range(n)) - {1}, [(u, v, w) for (u, v), w in weights.items()])
            kmb = _kmb(terminals, n, weights)
            result = steiner_tree_csr(_matrix(n, arcs).tocsr(), groups, max_workers=4)
            assert optimum <= result.cost <= 2 * optimum
            assert kmb / 2 <= result.cost <= 2 * kmb


@pytest.mark.parametrize(
    "factory, groups, cost",
    [
        (directed_oneway_graph, {"end": [3], "start": [0]}, 7.0),
        (multigraph_with_parallel_edges, {"start": [0], "end": [2]}, 3.0),
        (tiny_walk_graph, {"start": [100], "end": [101]}, 4.0),
    ],
)
def test_urban_rows_and_paths(factory, groups, cost):
    graph = factory()
    graph.edges_gdf.index = pd.Index(np.arange(10, 10 + len(graph.edges_gdf)), name="edge")
    result = graph.steiner_tree(groups)
    assert isinstance(result.edges, gpd.GeoDataFrame)
    pd.testing.assert_frame_equal(result.edges, graph.edges_gdf.loc[result.edges.index])
    assert result.cost == result.edges.time_min.sum() == cost
    row = result.links.iloc[0]
    assert row.path[0] in groups[row.group_a]
    assert row.path[-1] in groups[row.group_b]
    pairs = {frozenset((u, v)) for u, v in zip(result.edges.u, result.edges.v)}
    assert {frozenset(step) for step in zip(row.path, row.path[1:])} == pairs


def test_urban_defaults_weight_and_series():
    graph = directed_oneway_graph()
    labels = pd.Series(["north", "south", "north"], index=[0, 3, 1])
    result = steiner_tree(graph, labels, weight="length_meter")
    assert result.links.iloc[0].path == [1, 2, 3]
    assert result.cost == 20


def test_urban_uses_routing_adjacency():
    graph = multigraph_with_parallel_edges()
    graph.update_adjacency_matrix(multigraph_rule="max")
    result = steiner_tree(graph, [[0], [2]])
    assert result.links.cost.iloc[0] == od_matrix(graph, origins_nodes=[0], destination_nodes=[2]).iloc[0, 0] == 7
    assert result.cost == result.edges.time_min.sum() == 3


def test_urban_keeps_first_equal_weight_row_and_tree_order():
    graph = multigraph_with_parallel_edges()
    graph.edges_gdf.index = pd.Index([30, 20, 10])
    graph.edges_gdf.loc[30, "time_min"] = 1.0
    result = steiner_tree(graph, [[0], [1], [2]])
    assert result.edges.index.tolist() == [30, 10]


@pytest.mark.parametrize("cutoff", [None, 0, 5])
def test_group_distances_match_scipy(cutoff):
    rng = np.random.default_rng(360)
    for _ in range(8):
        n = 14
        arcs = [(u, v, int(rng.integers(0, 9))) for u in range(n) for v in range(n) if u != v and rng.random() < 0.18]
        weights = {(u, v): w for u, v, w in arcs}
        matrix = _matrix(n, arcs).tocsr()
        groups = {f"core-{i}": rng.choice(n, size=3, replace=False).tolist() for i in range(5)}
        dist = dijkstra(matrix, directed=True)
        expected = []
        for a, sources in groups.items():
            for b, targets in groups.items():
                cost, target = min((dist[sources, v].min(), v) for v in targets)
                if a != b and np.isfinite(cost) and (cutoff is None or cost <= cutoff):
                    expected.append((a, b, cost, target))
        result = group_distances_csr(matrix, groups, cutoff=cutoff, paths=True, max_workers=1)
        parallel = group_distances_csr(matrix, groups, cutoff=cutoff, paths=True, max_workers=4)
        costs = group_distances_csr(matrix, groups, cutoff=cutoff, max_workers=4)
        pd.testing.assert_frame_equal(result, parallel)
        pd.testing.assert_frame_equal(result.drop(columns="path"), costs)
        assert list(costs.itertuples(index=False, name=None)) == [row[:3] for row in expected]
        for (a, b, cost, target), path in zip(expected, result.path):
            shared = set(groups[a]).intersection(groups[b])
            if shared:
                assert path == [min(shared)]
            else:
                assert path[0] in groups[a] and path[-1] == target
            assert sum(weights[u, v] for u, v in zip(path, path[1:])) == cost


@pytest.mark.parametrize("paths", [True, False])
@pytest.mark.parametrize("groups", [[], [[0]]])
def test_group_distances_empty(groups, paths):
    result = group_distances_csr(sparse.csr_array((2, 2)), groups, paths=paths)
    assert result.empty
    assert result.columns.tolist() == ["group_a", "group_b", "cost"] + (["path"] if paths else [])


def test_group_distances_one_way_and_ties():
    matrix = _matrix(6, [(0, 2, 1), (1, 2, 1), (0, 3, 1), (4, 3, 0)])
    groups = [[1, 0], [3, 2], [3, 4], [5]]
    result = group_distances_csr(matrix, groups, cutoff=1, paths=True)
    assert list(result.itertuples(index=False, name=None)) == [
        (0, 1, 1, [0, 2]),
        (0, 2, 1, [0, 3]),
        (1, 2, 0, [3]),
        (2, 1, 0, [3]),
    ]
    with pytest.raises(ValueError, match="cutoff"):
        group_distances_csr(matrix, groups, cutoff=-1)


@pytest.mark.parametrize("groups", [[], [[0, 0, 2]]])
def test_empty_or_one_group(groups):
    for result in [steiner_tree_csr(sparse.csr_array((3, 3)), groups), steiner_tree(directed_oneway_graph(), groups)]:
        assert result.links.empty and result.edges.empty and result.cost == 0
        assert result.components.tolist() == [0] * len(groups)


def test_disconnected_and_overlapping_groups():
    matrix = _matrix(7, [(1, 2, 5), (2, 1, 2), (3, 4, 3), (2, 3, np.inf), (0, 6, np.nan)]).tocsr()
    groups = {"a": [0, 0, 1], "b": [0], "c": [2], "d": [3], "e": [4], "f": [6]}
    result = steiner_tree_csr(matrix, groups)
    assert result.components.to_dict() == {"a": 0, "b": 0, "c": 0, "d": 1, "e": 1, "f": 2}
    assert result.links.to_dict("records") == [
        {"group_a": "a", "group_b": "b", "cost": 0.0, "path": [0]},
        {"group_a": "a", "group_b": "c", "cost": 2.0, "path": [1, 2]},
        {"group_a": "d", "group_b": "e", "cost": 3.0, "path": [3, 4]},
    ]
    assert result.cost == 5


def test_zero_weight_and_reversed_arcs():
    matrix = _matrix(3, [(0, 1, 0), (1, 0, 8), (1, 2, 2), (0, 0, -8)])
    for mat in [matrix, matrix.tocsr()]:
        result = steiner_tree_csr(mat, [[2], [1], [0]])
        assert result.links.path.tolist() == [[1, 0], [2, 1]]
        assert result.links.cost.tolist() == [0, 2]
        assert result.cost == 2


def test_overlap_preserves_actual_path_endpoints():
    result = steiner_tree_csr(_matrix(5, [(3, 4, 1)]), [[0], [0, 1], [1, 3], [4]])
    assert result.links.path.tolist() == [[0], [1], [3, 4]]
    assert result.links.group_a.tolist() == [0, 1, 2]
    assert result.components.tolist() == [0, 0, 0, 0]


def test_invalid_groups_and_sparse_input():
    with pytest.raises(ValueError, match="unknown node ids.*999"):
        steiner_tree(tiny_walk_graph(), [[999]])
    with pytest.raises(ValueError, match="unknown node position"):
        steiner_tree_csr(sparse.csr_matrix((2, 2)), [[0.5]])
    with pytest.raises(ValueError, match="group 'park' is empty"):
        steiner_tree_csr(sparse.csr_matrix((2, 2)), {"park": []})
    with pytest.raises(ValueError, match="square"):
        steiner_tree_csr(sparse.csr_matrix((2, 3)), [])
    with pytest.raises(ValueError, match="non-negative"):
        steiner_tree_csr(_matrix(2, [(0, 1, -1.0)]), [[0], [1]])


@pytest.mark.parametrize("offsets", [[], [1, 2], [0, 1], [0, 1, 1, 2], [0, -1, 2]])
def test_rust_group_offsets_are_validated(offsets):
    graph = _rust.CsrGraph(np.array([0, 0, 0], np.int32), np.empty(0, np.int32), np.empty(0, np.float32))
    with pytest.raises(ValueError, match="group_offsets"):
        graph.steiner_tree(np.array([0, 1], np.int32), np.array(offsets, np.int64))
    with pytest.raises(ValueError, match="group nodes out of range"):
        graph.steiner_tree(np.array([0, 2], np.int32), np.array([0, 1, 2], np.int64))
