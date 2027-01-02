"""Turn costs and trips spread over near-shortest routes."""

import heapq
import inspect
from functools import lru_cache
from math import atan2, degrees

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import LineString, Point

import iduedu
from iduedu import UrbanGraph


def make_graph(points, lines, directed=False):
    """Graph of ``lines``: (u, v) straight, or (u, v, inner points)."""
    nodes = gpd.GeoDataFrame(geometry=[Point(p) for p in points], crs=32636)
    shapes = [
        LineString([points[u], *inner, points[v]]) for u, v, *rest in lines for inner in [rest[0] if rest else []]
    ]
    length = np.array([s.length for s in shapes])
    edges = gpd.GeoDataFrame(
        {
            "u": [l[0] for l in lines],
            "v": [l[1] for l in lines],
            "k": 0,
            "length_meter": length,
            "time_min": length / 80,
        },
        geometry=shapes,
        crs=32636,
    )
    return UrbanGraph(nodes, edges, is_directed=directed, is_multigraph=True)


def grid(size=5, step=100.0, seed=None):
    """Street grid, optionally with shifted crossings and some streets missing."""
    random = np.random.default_rng(seed)
    points = [(x * step, y * step) for y in range(size) for x in range(size)]
    lines = [(i, i + 1) for i in range(size * size) if i % size < size - 1]
    lines += [(i, i + size) for i in range(size * (size - 1))]
    if seed is not None:
        points = [tuple(np.array(p) + random.uniform(-0.35, 0.35, 2) * step) for p in points]
        lines = [l for l in lines if random.random() < 0.85]
        lines += [(int(a), int(b)) for a, b in random.integers(0, size * size, (6, 2)) if a != b]
        lines = list(dict.fromkeys(tuple(sorted(l)) for l in lines))
    return make_graph(points, lines)


def reference_costs(graph, source, turn_cost, angle=45.0, manoeuvre=15.0):
    """Costs from ``source`` with turns, by a plain search over the arcs of straight edges.

    A state holds the last arc and the arc whose direction is kept; the metres since then are the fewest possible.
    """
    xy = {i: (p.x, p.y) for i, p in graph.nodes_gdf.geometry.items()}
    near = {}
    for u, v, w in zip(graph.edges_gdf.u, graph.edges_gdf.v, graph.edges_gdf.length_meter):
        near.setdefault(u, []).append((v, w))
        if not graph.is_directed:
            near.setdefault(v, []).append((u, w))

    def course(arc):
        a, b = arc
        return degrees(atan2(xy[b][1] - xy[a][1], xy[b][0] - xy[a][0]))

    def onward(arc):
        return [((arc[1], after), w) for after, w in near.get(arc[1], []) if after != arc[0]]

    @lru_cache(None)
    def manoeuvre_from(kept):
        """Metres from the end of ``kept`` to the end of every arc within a manoeuvre."""
        reach, queue = {}, [(w, arc) for arc, w in onward(kept) if w <= manoeuvre]
        heapq.heapify(queue)
        while queue:
            walked, arc = heapq.heappop(queue)
            if arc not in reach:
                reach[arc] = walked
                for after, w in onward(arc):
                    if walked + w <= manoeuvre:
                        heapq.heappush(queue, (walked + w, after))
        return reach

    best, done = {source: 0.0}, set()
    queue = [(w, (source, after), (source, after)) for after, w in near.get(source, [])]
    heapq.heapify(queue)
    while queue:
        cost, arc, kept = heapq.heappop(queue)
        if (arc, kept) in done:
            continue
        done.add((arc, kept))
        best[arc[1]] = min(cost, best.get(arc[1], np.inf))
        walked = 0.0 if arc == kept else manoeuvre_from(kept)[arc]
        for after, w in onward(arc):
            if walked + w <= manoeuvre:
                heapq.heappush(queue, (cost + w, after, kept))
            else:
                bend = abs((course(after) - course(kept) + 180) % 360 - 180)
                heapq.heappush(queue, (cost + w + turn_cost * (bend >= angle), after, after))
    return best


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("step", [100, 9])
def test_costs_match_a_plain_search(seed, directed, step):
    # With 9 m between crossings most streets are shorter than a manoeuvre.
    graph = grid(6, step=step, seed=seed)
    graph.is_directed = directed
    nodes = list(graph.nodes_gdf.index)
    table = iduedu.od_matrix(
        graph,
        origin_nodes=nodes,
        destination_nodes=nodes,
        weight="length_meter",
        turn_cost=60,
        distance_format="dense",
    )
    few = iduedu.od_matrix(
        graph,
        origin_nodes=nodes,
        destination_nodes=nodes[:4],
        weight="length_meter",
        turn_cost=60,
        distance_format="dense",
    )
    expected = np.full((len(nodes), len(nodes)), np.inf)
    for source in nodes:
        for node, cost in reference_costs(graph, source, 60).items():
            expected[source, node] = cost
    np.testing.assert_allclose(table, expected, rtol=1e-5)
    np.testing.assert_allclose(few, expected[:, :4], rtol=1e-5)
    for source, target in [(0, 35), (5, 30), (7, 7), (14, 3)]:
        cost, path = iduedu.shortest_path(graph, source, target, weight="length_meter", turn_cost=60)
        assert cost == pytest.approx(expected[source, target], rel=1e-5)
        assert (path[0], path[-1]) == (source, target) if np.isfinite(cost) else path == []
    pairs = iduedu.od_matrix(
        graph,
        origin_nodes=[0, 0, 7],
        destination_nodes=[35, 7, 7],
        weight="length_meter",
        turn_cost=60,
        mode="pairwise",
        distance_format="dense",
    )
    np.testing.assert_allclose(pairs, expected[[0, 0, 7], [35, 7, 7]], rtol=1e-5)


def test_a_longer_way_with_fewer_turns_wins_when_turns_cost_enough():
    # A staircase of six short steps, or one long corner of the same ends, 40 m longer.
    points = [(0, 0), (100, 0), (100, 100), (200, 100), (200, 200), (300, 200), (300, 300), (-20, 320)]
    graph = make_graph(points, [(i, i + 1) for i in range(6)] + [(0, 7), (7, 6)])
    free, stairs = iduedu.shortest_path(graph, 0, 6, weight="length_meter")
    paid, corner = iduedu.shortest_path(graph, 0, 6, weight="length_meter", turn_cost=30)
    assert (free, stairs) == (600, [0, 1, 2, 3, 4, 5, 6])
    assert corner == [0, 7, 6]
    assert paid == pytest.approx(graph.edges_gdf.length_meter.iloc[-2:].sum() + 30, rel=1e-5)
    routes = iduedu.alternative_paths(graph, 0, 6, k=2, weight="length_meter", turn_cost=30, max_cost_ratio=2)
    assert routes.path.tolist() == [corner, stairs]
    assert routes.dist.iloc[1] == pytest.approx(600 + 5 * 30)


def test_bends_inside_an_edge_cost_the_same_as_turns_at_nodes():
    corners = [(100, 0), (100, 100), (200, 100)]
    split = make_graph([(0, 0), *corners, (200, 200)], [(0, 1), (1, 2), (2, 3), (3, 4)])
    whole = make_graph([(0, 0), (200, 200)], [(0, 1, corners)])
    wavy = make_graph([(0, 0), (200, 0)], [(0, 1, [(50, 3), (100, 0), (150, 3)])])
    cost = [iduedu.shortest_path(g, 0, t, weight="length_meter", turn_cost=30)[0] for g, t in ((split, 4), (whole, 1))]
    assert cost == [490, 490]
    assert iduedu.shortest_path(whole, 1, 0, weight="length_meter", turn_cost=30)[0] == 490
    assert iduedu.shortest_path(wavy, 0, 1, weight="length_meter", turn_cost=30)[0] < 201


def test_crossing_a_street_is_not_two_turns():
    # Pavement, kerb, crossing, kerb, then on along the other pavement (4), back (5) or away from the street (6).
    points = [(0, 0), (100, 0), (100, 3), (100, 14), (200, 14), (0, 14), (100, 90)]
    graph = make_graph(points, [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (3, 6)])

    def turns(source, target):
        options = {"weight": "length_meter"}
        paid = iduedu.shortest_path(graph, source, target, **options, turn_cost=30)[0]
        return round((paid - iduedu.shortest_path(graph, source, target, **options)[0]) / 30)

    assert [turns(0, target) for target in (3, 4, 5, 6)] == [0, 0, 1, 1]
    assert [turns(source, 0) for source in (3, 4, 5, 6)] == [1, 0, 1, 1]
    # A crossing longer than a manoeuvre is a street of its own.
    wide = make_graph([(0, 0), (100, 0), (100, 40), (200, 40)], [(0, 1), (1, 2), (2, 3)])
    assert iduedu.shortest_path(wide, 0, 3, weight="length_meter", turn_cost=30)[0] == 300


def test_changed_streets_and_turn_costs_are_noticed():
    graph = make_graph([(0, 0), (200, 200)], [(0, 1, [(200, 0)])])
    assert iduedu.shortest_path(graph, 0, 1, weight="length_meter", turn_cost=30)[0] == 430
    assert iduedu.shortest_path(graph, 0, 1, weight="length_meter", turn_cost=50)[0] == 450
    assert iduedu.shortest_path(graph, 0, 1, weight="length_meter", turn_cost=50, turn_angle=100)[0] == 400
    graph.edges_gdf = graph.edges_gdf.set_geometry([LineString([(0, 0), (200, 200)])], crs=32636)
    assert iduedu.shortest_path(graph, 0, 1, weight="length_meter", turn_cost=50)[0] == 400


@pytest.mark.parametrize("directed", [False, True])
def test_almost_free_turns_reproduce_the_ordinary_results(directed):
    graph = grid(6, seed=4)
    graph.is_directed = directed
    weights = pd.Series(np.arange(36.0), index=graph.nodes_gdf.index)
    plain = iduedu.edge_betweenness(graph, cutoffs=[250, 700], node_weights=weights)
    turned = iduedu.edge_betweenness(graph, cutoffs=[250, 700], node_weights=weights, turn_cost=1e-3)
    np.testing.assert_allclose(turned, plain, rtol=1e-4)
    trips = {"source_nodes": [0, 7, 20], "source_flows": [10, 5, 1], "node_weights": weights, "decay": "exp"}
    trips |= {"beta": 0.004, "weight": "length_meter"}
    for clusters in (None, [0, 2, 3]):
        plain = iduedu.assign_flows(graph, **trips, cluster_offsets=clusters)
        turned = iduedu.assign_flows(graph, **trips, cluster_offsets=clusters, turn_cost=1e-3)
        np.testing.assert_allclose(turned, plain, rtol=1e-4, atol=1e-6)


def test_betweenness_and_flows_leave_the_staircase():
    points = [(0, 0), (100, 0), (100, 100), (200, 100), (200, 200), (300, 200), (300, 300), (-20, 320)]
    graph = make_graph(points, [(i, i + 1) for i in range(6)] + [(0, 7), (7, 6)])
    ends = pd.Series([1.0, 1.0], index=[0, 6])
    assert iduedu.edge_betweenness(graph, node_weights=ends).iloc[:, 0].tolist() == [1] * 6 + [0, 0]
    turned = iduedu.edge_betweenness(graph, node_weights=ends, turn_cost=30)
    assert turned.iloc[:, 0].tolist() == [0] * 6 + [1, 1]
    flows = iduedu.assign_flows(
        graph, source_nodes=[0], source_flows=[8], node_weights=ends, decay="flat", weight="length_meter", turn_cost=30
    )
    assert flows.flow.tolist() == [0] * 6 + [8, 8]
    assert flows.flow_uv.tolist() == [0] * 6 + [8, 8]


def test_trips_spread_over_equal_streets_and_leave_long_detours_alone():
    # Three ways from 0 to 1: 200 m, 210 m and 400 m.
    points = [(0, 0), (200, 0), (100, 32), (100, -173.2)]
    graph = make_graph(points, [(0, 1), (0, 2), (2, 1), (0, 3), (3, 1)])
    ends = pd.Series([1.0, 1.0], index=[0, 1])
    trips = {"source_nodes": [0], "source_flows": [1], "node_weights": ends, "decay": "flat", "weight": "length_meter"}
    flows = iduedu.assign_flows(graph, **trips, route_spread=5, route_samples=400).flow.to_numpy()
    assert flows[0] + flows[1] + flows[3] == pytest.approx(1)
    assert 0.3 < flows[1] < flows[0]
    assert flows[3] < 0.01
    again = iduedu.assign_flows(graph, **trips, route_spread=5, route_samples=400, max_workers=1).flow.to_numpy()
    np.testing.assert_allclose(again, flows)
    load = iduedu.edge_betweenness(graph, node_weights=ends, route_spread=5, route_samples=400, turn_cost=20)
    assert load.iloc[[0, 1, 3], 0].sum() == pytest.approx(1)
    assert 0.02 < load.iloc[1, 0] < load.iloc[0, 0]


def test_wrong_options_are_refused():
    graph = grid(3)
    for options, text in [
        ({"turn_cost": -1}, "turn_cost"),
        ({"turn_cost": 5, "turn_angle": 0}, "turn_angle"),
        ({"turn_cost": 5, "method": "alt"}, "turn_cost needs"),
        ({"turn_cost": 5, "departure_time": "08:00", "weight": "time_min"}, "turn_cost|timetable"),
    ]:
        with pytest.raises(ValueError, match=text):
            iduedu.shortest_path(graph, 0, 8, **options)
    with pytest.raises(ValueError, match="distances only"):
        iduedu.od_matrix(graph, origin_nodes=[0], destination_nodes=[8], turn_cost=5, output="paths")
    with pytest.raises(ValueError, match="needs method"):
        iduedu.od_matrix(graph, origin_nodes=[0], destination_nodes=[8], turn_cost=5, method="ch")
    with pytest.raises(ValueError, match="route_spread"):
        iduedu.edge_betweenness(graph, route_spread=-1)
    with pytest.raises(ValueError, match="route_samples"):
        iduedu.edge_betweenness(graph, route_spread=1, route_samples=0)


def test_graph_methods_take_the_options_of_the_functions():
    graph = grid(5, seed=3)
    turns = {"weight": "length_meter", "turn_cost": 200.0, "turn_angle": 30.0}
    nodes = {"origin_nodes": [0, 7], "destination_nodes": [18, 24]}
    spread = {"route_spread": 10.0, "route_samples": 3}

    cost, path = graph.shortest_path(0, 24, **turns)
    assert (cost, path) == iduedu.shortest_path(graph, 0, 24, **turns)
    assert cost > graph.shortest_path(0, 24, weight="length_meter")[0]
    pd.testing.assert_frame_equal(
        graph.alternative_paths(0, 24, **turns), iduedu.alternative_paths(graph, 0, 24, **turns)
    )
    pd.testing.assert_frame_equal(graph.od_matrix(**nodes, **turns), iduedu.od_matrix(graph, **nodes, **turns))
    pd.testing.assert_frame_equal(
        graph.edge_betweenness(**turns, **spread), iduedu.edge_betweenness(graph, **turns, **spread)
    )


def test_no_graph_method_lacks_an_option_of_its_function():
    missing = {}
    for name, method in inspect.getmembers(UrbanGraph, callable):
        function = getattr(iduedu, name, None)
        if name.startswith("_") or not inspect.isfunction(function):
            continue
        options = list(inspect.signature(function).parameters.values())[1:]  # the first one is the graph
        own = inspect.signature(method).parameters
        lacking = [o.name for o in options if o.name not in own or own[o.name].default != o.default]
        if lacking:
            missing[name] = lacking
    assert not missing
