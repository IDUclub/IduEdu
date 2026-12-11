"""Window searches that reuse the arrivals of later departures give the floats of separate searches."""

import numpy as np
import pandas as pd
import pytest

from iduedu import centrality, dijkstra_parallel, od_matrix, single_source_dijkstra
from iduedu.graph import routing
from iduedu.graph.timetable_routing import ClockSearch, WindowClockSearch, clock_window
from iduedu.graph.urban_graph import UrbanGraph
from tests.factories import CRS, _edges, _nodes
from tests.test_timetable_routing_unit import _line_edges, _trips

pytestmark = pytest.mark.unit
SIDE = 7


def grid_timetable_graph(seed: int = 3) -> UrbanGraph:
    """A walking grid with bus lines along every other row and column, fractional times and some overtaking."""
    rng = np.random.default_rng(seed)
    coords = {r * SIDE + c: (100.0 * c, 100.0 * r) for r in range(SIDE) for c in range(SIDE)}
    rows = []
    for r in range(SIDE):
        for c in range(SIDE):
            u = r * SIDE + c
            for v in ([u + 1] if c + 1 < SIDE else []) + ([u + SIDE] if r + 1 < SIDE else []):
                minutes = float(rng.uniform(1.0, 4.0))
                rows.append({"u": u, "v": v, "type": "walk", "time_min": minutes})
                rows.append({"u": v, "v": u, "type": "walk", "time_min": minutes * float(rng.uniform(0.9, 1.1))})
    trips, pattern, next_node = [], 0, 1000
    lines = [[r * SIDE + c for c in range(SIDE)] for r in range(0, SIDE, 2)]
    lines += [[r * SIDE + c for r in range(SIDE)] for c in range(1, SIDE, 2)]
    for platforms in lines + [list(reversed(line)) for line in lines]:
        pattern += 1
        route_nodes = list(range(next_node, next_node + len(platforms)))
        next_node += len(platforms)
        for platform, node in zip(platforms, route_nodes):
            coords[node] = (coords[platform][0] + 3.0, coords[platform][1] + 3.0)
        runs = [float(x) for x in rng.uniform(0.7, 2.5, len(platforms) - 1).round(3)]
        rows += _line_edges(platforms, route_nodes, pattern, runs, 4.0)
        starts = list(np.cumsum(rng.uniform(2.0, 9.0, 30)) + 470.0)
        trips += _trips(pattern, starts, runs, f"p{pattern}-")
        # A faster trip that overtakes the previous one: the segment keeps the earliest arrival.
        trips += _trips(pattern, [starts[5] + 0.5], [run * 0.5 for run in runs], f"x{pattern}-")
    edges = _edges(coords, rows)
    nodes = _nodes(coords)
    return UrbanGraph(
        nodes,
        edges,
        is_multigraph=False,
        is_directed=True,
        crs=CRS,
        graph_type="intermodal",
        timetable=pd.DataFrame(trips),
    )


def _compiled(graph, backward=False):
    matrix = routing._prepare_graph(graph, weight="time_min", cutoff=None, reverse=backward)
    options = {"arrival_time": 600.0, "departure_time": None} if backward else {"departure_time": 480.0}
    search = routing._clock(
        graph,
        matrix,
        weight="time_min",
        reverse=backward,
        max_transfers=None,
        min_transfer_min=None,
        **options,
    )
    return search.graph


def _bits(array):
    return np.asarray(array, dtype=np.float32).view(np.uint32)


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("cutoff", [np.inf, 25.0])
@pytest.mark.parametrize("explicit", [False, True])
def test_window_kernels_match_separate_searches(backward, cutoff, explicit):
    graph = grid_timetable_graph()
    compiled = _compiled(graph, backward)
    n = len(graph.nodes_gdf)
    rng = np.random.default_rng(1)
    sources = rng.choice(SIDE * SIDE, 8, replace=False).astype(np.int32)
    targets = rng.choice(n, 30, replace=False).astype(np.int32) if explicit else np.empty(0, np.int32)
    starts = np.zeros(len(sources), dtype=np.int64)
    ends = np.full(len(sources), len(targets), dtype=np.int64)
    # Unsorted, with a repeated time: results stay aligned with the input.
    times = np.array([500.0, 480.0, 481.5, 490.25, 480.0, 512.0, 495.0], dtype=np.float32)
    many = compiled.window_search_many(sources, targets, starts, ends, cutoff, times)
    joint = compiled.window_search(sources, targets, cutoff, times)
    assert len(many) == len(joint) == len(times)
    for k, clock in enumerate(times):
        expected = compiled.search_many(sources, targets, starts, ends, cutoff, False, float(clock))
        for got, want in zip(many[k], expected):
            np.testing.assert_array_equal(got[0], want[0])
            np.testing.assert_array_equal(_bits(got[1]), _bits(want[1]))
            np.testing.assert_array_equal(got[3], want[3])
        want = compiled.search(sources, targets, cutoff, False, float(clock))
        np.testing.assert_array_equal(joint[k][0], want[0])
        np.testing.assert_array_equal(_bits(joint[k][1]), _bits(want[1]))


@pytest.mark.parametrize("cutoffs", [[10.0, 25.0], [np.inf]])
def test_window_aggregate_matches_separate_searches(cutoffs):
    graph = grid_timetable_graph()
    compiled = _compiled(graph)
    n = len(graph.nodes_gdf)
    rng = np.random.default_rng(2)
    sources = rng.choice(n, 12, replace=False).astype(np.int32)
    indptr = np.arange(n + 1, dtype=np.int64)
    cols = np.zeros(n, dtype=np.int32)
    data = rng.uniform(0.5, 2.0, n).astype(np.float32)
    cutoffs = np.array(cutoffs, dtype=np.float32)
    betas = np.full(len(cutoffs), 0.1, dtype=np.float32)
    times = np.arange(478.0, 520.0, 1.0, dtype=np.float32)
    for decay in ("flat", "linear", "exp", "inverse"):
        window = compiled.window_aggregate(sources, indptr, cols, data, 1, cutoffs, [decay], betas, True, times)
        for k, clock in enumerate(times):
            expected = compiled.aggregate(sources, indptr, cols, data, 1, cutoffs, [decay], betas, True, float(clock))
            np.testing.assert_array_equal(window[k], expected)


def test_window_options_share_one_kernel_run_for_plain_clocks():
    graph = grid_timetable_graph()
    matrix = routing._prepare_graph(graph, weight="time_min", cutoff=None, reverse=False)
    window = clock_window((480, 485), None, "mean")
    kinds = []
    for times in window.options():
        for transfers in (None, 1):
            search = routing._clock(
                graph,
                matrix,
                weight="time_min",
                reverse=False,
                max_transfers=transfers,
                min_transfer_min=None,
                **times,
            )
            kinds.append(type(search))
    assert kinds == [WindowClockSearch, ClockSearch] * 5
    # Outside the iteration every search stands alone.
    search = routing._clock(
        graph, matrix, weight="time_min", reverse=False, max_transfers=None, min_transfer_min=None, departure_time=480
    )
    assert type(search) is ClockSearch


@pytest.mark.parametrize("stat", ["mean", "min", 37])
@pytest.mark.parametrize("cutoff", [None, 20.0])
def test_public_windows_equal_reduced_separate_searches(stat, cutoff):
    graph = grid_timetable_graph()
    sources = [0, 10, 24, 48]
    targets = [3, 17, 30, 45, 1003]
    window = clock_window((480, 500), None, stat)
    search_cutoff = cutoff if stat == "min" else None

    def reduced(samples):
        values = window.reduce(samples)
        if cutoff is not None:
            values = np.where(values > cutoff, np.inf, values)
        return values.astype(np.float32)

    opts = {"cutoff": cutoff, "stat": stat, "departure_time": (480, 500)}
    actual = od_matrix(graph, origins_nodes=sources, destination_nodes=targets, distance_format="dense", **opts)
    samples = [
        od_matrix(
            graph,
            origins_nodes=sources,
            destination_nodes=targets,
            distance_format="dense",
            cutoff=search_cutoff,
            departure_time=float(clock),
        )
        for clock in window.times
    ]
    np.testing.assert_array_equal(_bits(actual), _bits(reduced(samples)))

    actual = dijkstra_parallel(graph, source_nodes=sources, output="distances", distance_format="dense", **opts)
    samples = [
        dijkstra_parallel(
            graph,
            source_nodes=sources,
            output="distances",
            distance_format="dense",
            cutoff=search_cutoff,
            departure_time=float(clock),
        )
        for clock in window.times
    ]
    np.testing.assert_array_equal(_bits(actual), _bits(reduced(samples)))

    actual = single_source_dijkstra(graph, 24, output="distances", distance_format="dense", **opts)
    samples = [
        single_source_dijkstra(
            graph, 24, output="distances", distance_format="dense", cutoff=search_cutoff, departure_time=float(clock)
        )
        for clock in window.times
    ]
    np.testing.assert_array_equal(_bits(actual), _bits(reduced(samples)))


@pytest.mark.parametrize("stat", ["mean", "max"])
def test_public_window_centrality_equals_reduced_separate_runs(stat):
    graph = grid_timetable_graph()
    window = clock_window((480, 490), None, stat)
    opts = {"measures": ["reach", "harmonic", "gravity"], "cutoffs": [10.0, 15.0], "weight": "time_min"}
    actual = centrality(graph, departure_time=(480, 490), stat=stat, **opts)
    samples = [centrality(graph, departure_time=float(clock), **opts).to_numpy() for clock in window.times]
    np.testing.assert_array_equal(actual.to_numpy(), window.reduce(samples).astype(actual.to_numpy().dtype))
