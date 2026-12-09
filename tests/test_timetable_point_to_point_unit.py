"""Point-to-point searches on a timetable, including independent simple-path enumeration."""

from collections import defaultdict
from math import inf
from random import Random

import pandas as pd
import pytest

from iduedu import UrbanGraph, alternative_paths, k_shortest_paths, shortest_path, single_source_dijkstra
from tests.factories import CRS, _edges, _nodes
from tests.test_timetable_routing_unit import COORDS, _line_edges, _trips, timetable_graph

pytestmark = pytest.mark.unit
METHODS = ("auto", "dijkstra", "astar", "alt")


def _make_graph(coords, rows, trips):
    return UrbanGraph(
        _nodes(coords),
        _edges(coords, rows),
        is_multigraph=False,
        is_directed=True,
        crs=CRS,
        graph_type="public_transport",
        timetable=pd.DataFrame(trips),
    )


@pytest.fixture
def parallel_lines():
    coords = {0: (-30, 0), 1: (0, 0), 2: (40, 0), 10: (0, 5), 11: (40, 5), 20: (0, -5), 21: (40, -5)}
    rows = [{"u": 0, "v": 1, "type": "walk", "time_min": 3.0}]
    rows += _line_edges([1, 2], [10, 11], 1, [4], 80)
    rows += _line_edges([1, 2], [20, 21], 2, [2], 60)
    trips = _trips(1, [9, 24], [4], "a") + _trips(2, [15, 25], [2], "b")
    return _make_graph(coords, rows, trips)


def _expected_pair(result, target):
    cost = result.distances.loc[target]
    return (cost, result.get_path(target)) if cost < inf else (inf, [])


@pytest.mark.parametrize(("source", "target", "limit", "buffer"), [(0, 4, None, None), (0, 5, 1, 3), (3, 5, 0, 2)])
def test_timed_shortest_path_matches_single_source(source, target, limit, buffer):
    graph = timetable_graph()
    for departure in range(476, 515):
        clock = {"departure_time": departure, "max_transfers": limit, "min_transfer_min": buffer}
        tree = single_source_dijkstra(graph, source, target_nodes=[target], output="both", **clock)
        for method in METHODS:
            assert shortest_path(graph, source, target, method=method, **clock) == _expected_pair(tree, target)


def test_arrive_by_matches_reverse_tree_and_latest_departure():
    graph = timetable_graph()
    transfer = {"max_transfers": 1, "min_transfer_min": 3}
    for deadline in range(497, 517):
        tree = single_source_dijkstra(
            graph, 5, target_nodes=[0], output="both", reverse=True, arrival_time=deadline, **transfer
        )
        for method in METHODS:
            cost, path = graph.shortest_path(0, 5, method=method, arrival_time=deadline, **transfer)
            assert (cost, path) == _expected_pair(tree, 0)
            if path:
                latest = deadline - cost
                assert graph.shortest_path(0, 5, departure_time=latest, **transfer)[0] <= cost
                assert graph.shortest_path(0, 5, departure_time=latest + 0.5, **transfer)[0] > cost - 0.5


@pytest.mark.parametrize("option", [{"departure_time": 480}, {"arrival_time": 490}])
def test_bidirectional_time_is_rejected(option):
    with pytest.raises(ValueError, match="bidirectional.*dijkstra"):
        shortest_path(timetable_graph(), 0, 4, method="bidirectional", **option)


def test_static_default_matches_bidirectional_even_on_a_tie(parallel_lines):
    parallel_lines.timetable = None
    graph = parallel_lines
    # Make the two static routes equal, then compare their exact node paths.
    graph.edges_gdf.loc[graph.edges_gdf["type"] == "boarding", "time_min"] = 1
    graph.edges_gdf.loc[graph.edges_gdf["type"] == "bus", "time_min"] = 5
    expected = shortest_path(graph, 0, 2, method="bidirectional")
    assert expected[0] == 9
    assert shortest_path(graph, 0, 2, method="auto") == expected
    assert graph.shortest_path(0, 2) == expected


@pytest.mark.parametrize("route_method", ["shortest_path", "k_shortest_paths", "alternative_paths"])
def test_window_and_stat_are_rejected(route_method):
    graph = timetable_graph()
    route = getattr(graph, route_method)
    args = (0, 4, 2) if route_method == "k_shortest_paths" else (0, 4)
    for options in (
        {"departure_time": (480, 490)},
        {"arrival_time": (480, 490)},
        {"departure_time": 480, "stat": "min"},
    ):
        with pytest.raises(ValueError, match="time windows or stat"):
            route(*args, **options)


@pytest.mark.parametrize(
    ("clock", "expected"),
    [
        ({"departure_time": 2}, [(11, [0, 1, 10, 11, 2]), (15, [0, 1, 20, 21, 2])]),
        ({"arrival_time": 18}, [(6, [0, 1, 20, 21, 2]), (12, [0, 1, 10, 11, 2])]),
    ],
)
def test_parallel_lines_use_their_own_wait(parallel_lines, clock, expected):
    graph = parallel_lines
    assert [graph.shortest_path(0, 2, method=method, **clock) for method in METHODS] == [expected[0]] * len(METHODS)
    yen = graph.k_shortest_paths(0, 2, 5, max_workers=2, **clock)
    assert list(zip(yen["dist"], yen["path"])) == expected
    assert len(set(map(tuple, yen["path"]))) == len(yen)
    assert all(len(set(path)) == len(path) for path in yen["path"])
    assert yen["dist"].is_monotonic_increasing
    assert list(k_shortest_paths(graph, 0, 2, 2, cutoff=expected[0][0], **clock)["path"]) == [expected[0][1]]
    penalty = graph.alternative_paths(0, 2, 4, penalty=4, max_cost_ratio=3, **clock)
    assert list(zip(penalty["dist"], penalty["path"])) == expected


def test_spurs_keep_transfer_count_and_buffer():
    graph = timetable_graph(line20_departures=(500, 504, 510))
    walk = _edges(COORDS, [{"u": 0, "v": 3, "type": "walk", "time_min": 21.0}])
    graph.edges_gdf = pd.concat([graph.edges_gdf, walk], ignore_index=True)
    walk_then_bus = [0, 3, 20, 21, 5]
    two_buses = [0, 1, 10, 11, 12, 3, 20, 21, 5]
    for clock, expected in (
        ({"departure_time": 482}, [(20, two_buses), (24, walk_then_bus)]),
        ({"departure_time": 482, "min_transfer_min": 6}, [(24, walk_then_bus), (30, two_buses)]),
        ({"arrival_time": 506, "min_transfer_min": 6}, [(23, walk_then_bus), (27, two_buses)]),
    ):
        found = graph.k_shortest_paths(0, 5, 5, **clock)
        assert list(zip(found["dist"], found["path"])) == expected
        assert graph.shortest_path(0, 5, **clock) == expected[0]
        limited = graph.k_shortest_paths(0, 5, 5, max_transfers=0, **clock)
        assert limited["path"].tolist() == [walk_then_bus]
        alternatives = alternative_paths(graph, 0, 5, max_transfers=0, **clock)
        assert alternatives["path"].tolist() == [walk_then_bus]


def _random_graph(seed):
    random = Random(seed)
    coords = {
        node: (random.randint(0, 100), random.randint(0, 100)) for node in (0, 1, 2, 3, 4, 10, 11, 12, 20, 21, 22)
    }
    rows = [{"u": 0, "v": 1, "type": "walk", "time_min": random.randint(1, 4)}]
    trips = []
    for pattern, platforms, nodes in [(1, [1, 2, 3], [10, 11, 12]), (2, [2, 3, 4], [20, 21, 22])]:
        runs = [random.randint(1, 5), random.randint(1, 5)]
        rows += _line_edges(platforms, nodes, pattern, runs, random.randint(8, 30))
        for trip, start in enumerate((3, 9, 16, 23)):
            durations = [random.randint(1, 7), random.randint(1, 7)]
            trips += _trips(pattern, [start + random.randint(0, 2)], durations, f"{pattern}-{trip}-")
    for u in range(1, 5):
        for v in range(1, 5):
            if u != v and random.random() < 0.5:
                rows.append({"u": u, "v": v, "type": "walk", "time_min": random.randint(2, 8)})
    return _make_graph(coords, rows, trips), rows, trips


def _simple_paths(neighbors, path, target):
    if path[-1] == target:
        yield path
    else:
        for node in neighbors[path[-1]]:
            if node not in path:
                yield from _simple_paths(neighbors, (*path, node), target)


def _clock_reference(rows, trips, target):
    neighbors = defaultdict(list)
    edges = {}
    events = defaultdict(dict)
    for edge in rows:
        u, v = edge["u"], edge["v"]
        neighbors[u].append(v)
        edges[u, v] = edge
    for row in trips:
        events[row["pattern_id"], row["stop_position"]][row["trip_id"]] = row

    def simulate(path, time, boardings_limit, transfer):
        boardings = 0
        for u, v in zip(path, path[1:]):
            edge = edges[u, v]
            kind = edge["type"]
            if kind in ("bus", "boarding"):
                pattern, stop = edge["pattern_id"], edge["stop_position"]
                at_stop = events[pattern, stop]
                downstream = events[pattern, stop + 1]
                if kind == "boarding":
                    if boardings == boardings_limit:
                        return inf
                    time += transfer if boardings else 0
                    boardings += 1
                    time = min(
                        (
                            row["departure_min"]
                            for trip, row in at_stop.items()
                            if trip in downstream and row["departure_min"] >= time
                        ),
                        default=inf,
                    )
                else:
                    time = min(
                        (
                            downstream[trip]["arrival_min"]
                            for trip, row in at_stop.items()
                            if row["departure_min"] >= time
                        ),
                        default=inf,
                    )
            else:
                time += edge["time_min"]
        return time

    return list(_simple_paths(neighbors, (0,), target)), simulate


@pytest.mark.parametrize("seed", range(12))
def test_seeded_graphs_against_brute_force(seed):
    graph, rows, trips = _random_graph(8031 + seed)
    paths, simulate = _clock_reference(rows, trips, 4)
    for transfers, buffer in [(None, None), (0, 0), (1, 3), (None, 2)]:
        settings = {"max_transfers": transfers, "min_transfer_min": buffer}
        limit = inf if transfers is None else transfers + 1
        for departure in (0, 5, 11, 20):
            reference = {path: simulate(path, departure, limit, buffer or 0) - departure for path in paths}
            reference = {path: cost for path, cost in reference.items() if cost < inf}
            best = min(reference.values(), default=inf)
            for method in METHODS:
                cost, path = shortest_path(graph, 0, 4, method=method, departure_time=departure, **settings)
                assert cost == best
                if path:
                    assert reference[tuple(path)] == cost
            found = k_shortest_paths(graph, 0, 4, len(paths) + 1, departure_time=departure, **settings)
            assert found["dist"].tolist() == sorted(reference.values())
            assert {tuple(path): cost for path, cost in zip(found["path"], found["dist"])} == reference
        deadline = 21
        reference = {}
        for path in paths:
            latest = next(
                (start for start in range(deadline, -50, -1) if simulate(path, start, limit, buffer or 0) <= deadline),
                None,
            )
            if latest is not None:
                reference[path] = deadline - latest
        for method in METHODS:
            cost, path = shortest_path(graph, 0, 4, method=method, arrival_time=deadline, **settings)
            assert cost == min(reference.values(), default=inf)
            if path:
                assert reference[tuple(path)] == cost
        found = k_shortest_paths(graph, 0, 4, len(paths) + 1, arrival_time=deadline, **settings)
        assert found["dist"].tolist() == sorted(reference.values())
        assert {tuple(path): cost for path, cost in zip(found["path"], found["dist"])} == reference
