"""Betweenness and flow assignment along timetable searches (no network)."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from iduedu.graph.centrality import centrality, edge_betweenness
from iduedu.graph.flows import assign_flows
from iduedu.graph.routing import single_source_dijkstra
from iduedu.graph.urban_graph import UrbanGraph
from tests.factories import CRS, _edges, _nodes
from tests.test_timetable_routing_unit import COORDS, timetable_graph

pytestmark = pytest.mark.unit

CLOCKS = [480, 482, 485, 490, 500, 503]


def _transfer_graph() -> UrbanGraph:
    """The fixture plus a slow walk to platform C: with max_transfers=0, E is reached by a later label at C."""
    graph = timetable_graph()
    walk = _edges(COORDS, [{"u": 0, "v": 3, "type": "walk", "time_min": 19.0}])
    graph.edges_gdf = pd.concat([graph.edges_gdf, walk], ignore_index=True)
    return graph


def _clock_paths(graph, clock, options):
    """``{source: {target: (cost, path)}}`` of every reached pair, from the routing functions."""
    found = {}
    for source in graph.nodes_gdf.index:
        result = single_source_dijkstra(graph, source, departure_time=clock, output="both", **options)
        dist = result.distances
        found[source] = {
            target: (float(dist.loc[target]), result.get_path(target))
            for target in dist.index
            if target != source and np.isfinite(dist.loc[target])
        }
    return found


def _arc_arrival(graph, edge, t):
    """Clock arrival along one edge of the fixture, simulated from the timetable."""
    trips = graph.timetable
    if edge["type"] == "boarding":
        here = trips[(trips["pattern_id"] == edge["pattern_id"]) & (trips["stop_position"] == edge["stop_position"])]
        last = trips.loc[trips["pattern_id"] == edge["pattern_id"], "stop_position"].max()
        leaving = here.loc[(here["departure_min"] >= t) & (here["stop_position"] < last), "departure_min"]
        return leaving.min() if len(leaving) else np.inf
    if pd.notna(edge.get("timetable_base_min")):
        pattern = trips[trips["pattern_id"] == edge["pattern_id"]].set_index(["trip_id", "stop_position"])
        best = np.inf
        for trip in pattern.index.get_level_values(0).unique():
            if pattern.loc[(trip, edge["stop_position"]), "departure_min"] >= t:
                best = min(best, pattern.loc[(trip, edge["stop_position"] + 1), "arrival_min"])
        return best
    return t + edge["time_min"]


def _all_earliest_paths(graph, clock):
    """``{source: {target: (cost, [paths])}}``: every simple path that arrives as early as the clock search."""
    edges = graph.edges_gdf
    found = {}
    for source in graph.nodes_gdf.index:
        search = single_source_dijkstra(graph, source, departure_time=clock, output="both")
        reached = {node: clock + d for node, d in search.distances.items() if np.isfinite(d)}
        parent = {node: search.get_path(node)[-2] for node in reached if node != source}
        tight = {node: [] for node in reached}
        arcs = {}
        for _, edge in edges.iterrows():
            u, v = edge["u"], edge["v"]
            if u in reached and v in reached and _arc_arrival(graph, edge, reached[u]) == reached[v]:
                arcs[(u, v)] = edge["type"]
        for (u, v), kind in arcs.items():
            # At the same minute, boarding a trip and alighting from it close a loop: only one of the two arcs
            # counts, the boarding when the search reached the trip through it (or from the source).
            if reached[u] == reached[v] and (v, u) in arcs:
                platform, trip = (u, v) if kind == "boarding" else (v, u)
                boards = platform == source or parent.get(trip) == platform
                if boards != (kind == "boarding"):
                    continue
            tight[u].append(v)
        paths = {}
        stack = [[source]]
        while stack:
            path = stack.pop()
            if len(path) > 1:
                paths.setdefault(path[-1], []).append(path)
            stack.extend(path + [v] for v in tight[path[-1]] if v not in path)
        found[source] = {t: (reached[t] - clock, ps) for t, ps in paths.items() if t != source}
    return found


def _brute_betweenness(graph, clock, cutoff, options):
    """Node and arc betweenness: shares of every earliest path, or the one label path with options."""
    nodes, arcs = Counter(), Counter()
    if options:
        every = {
            s: {t: (cost, [path]) for t, (cost, path) in paths.items()}
            for s, paths in _clock_paths(graph, clock, options).items()
        }
    else:
        every = _all_earliest_paths(graph, clock)
    for paths in every.values():
        for cost, alternatives in paths.values():
            if cost > cutoff:
                continue
            share = 1.0 / len(alternatives)
            for path in alternatives:
                for node in path[1:-1]:
                    nodes[node] += share
                for arc in zip(path[:-1], path[1:]):
                    arcs[arc] += share
    return nodes, arcs


@pytest.mark.parametrize("options", [{}, {"max_transfers": 0}, {"max_transfers": 1, "min_transfer_min": 3.0}])
@pytest.mark.parametrize("cutoff", [15.0, None])
def test_betweenness_counts_the_clock_paths_of_all_pairs(options, cutoff):
    graph = _transfer_graph()
    label = "inf" if cutoff is None else "15"
    for clock in CLOCKS:
        nodes, arcs = _brute_betweenness(graph, clock, np.inf if cutoff is None else cutoff, options)
        got = centrality(graph, ["betweenness"], cutoffs=cutoff, weight="time_min", departure_time=clock, **options)[
            f"betweenness_{label}"
        ]
        assert got.to_dict() == pytest.approx({node: float(nodes[node]) for node in graph.nodes_gdf.index})

        edges = edge_betweenness(graph, cutoffs=cutoff, weight="time_min", departure_time=clock, **options)
        expected = [float(arcs[(u, v)]) for u, v in graph.edges_gdf[["u", "v"]].itertuples(index=False)]
        assert edges[f"betweenness_{label}"].tolist() == pytest.approx(expected)


def test_betweenness_by_timetable_equals_static_where_no_trip_is_used():
    # A walking square beside the lines: two equally short routes share their paths, as in the static count.
    square = {30: (0.0, 100.0), 31: (10.0, 100.0), 32: (0.0, 110.0), 33: (10.0, 110.0), 34: (20.0, 110.0)}
    rows = [
        {"u": u, "v": v, "type": "walk", "time_min": t}
        for u, v, t in [(30, 31, 1.0), (30, 32, 1.0), (31, 33, 1.0), (32, 33, 1.0), (33, 34, 2.0), (31, 34, 4.0)]
    ]
    graph = timetable_graph()
    graph.nodes_gdf = pd.concat([graph.nodes_gdf, _nodes(square)])
    graph.edges_gdf = pd.concat([graph.edges_gdf, _edges(square, rows)], ignore_index=True)
    walk = list(square)
    static = centrality(graph, ["betweenness"], cutoffs=[2, 10], weight="time_min").loc[walk]
    clock = centrality(graph, ["betweenness"], cutoffs=[2, 10], weight="time_min", departure_time=480).loc[walk]
    pd.testing.assert_frame_equal(clock, static)
    assert static.loc[31, "betweenness_10"] == pytest.approx(1.0)  # half of 30 -> 33 and half of 30 -> 34
    on_square = graph.edges_gdf["u"].isin(walk)
    static_edges = edge_betweenness(graph, cutoffs=10, weight="time_min")[on_square]
    clock_edges = edge_betweenness(graph, cutoffs=10, weight="time_min", departure_time="08:00")[on_square]
    pd.testing.assert_frame_equal(clock_edges, static_edges)


def test_betweenness_window_is_the_mean_of_its_departures():
    graph = _transfer_graph()
    times = [480, 485, 490, 495]
    single = [
        centrality(graph, ["betweenness"], cutoffs=20, weight="time_min", departure_time=t)["betweenness_20"]
        for t in times
    ]
    window = centrality(graph, ["betweenness"], cutoffs=20, weight="time_min", departure_time=(480, 500, 5))
    assert window["betweenness_20"].tolist() == pytest.approx(np.mean(single, axis=0).tolist())
    top = edge_betweenness(graph, cutoffs=20, weight="time_min", departure_time=(480, 500, 5), stat="max")
    per_time = [edge_betweenness(graph, cutoffs=20, weight="time_min", departure_time=t) for t in times]
    assert top["betweenness_20"].tolist() == pytest.approx(np.max([p["betweenness_20"] for p in per_time], axis=0))


def test_sampled_betweenness_by_timetable_scales_up():
    graph = _transfer_graph()
    n = len(graph.nodes_gdf)
    full = centrality(graph, ["betweenness"], weight="time_min", departure_time=482)
    sampled = centrality(graph, ["betweenness"], weight="time_min", departure_time=482, sample=n, seed=3)
    pd.testing.assert_frame_equal(sampled, full)
    part = centrality(graph, ["betweenness"], weight="time_min", departure_time=482, sample=4, seed=3)
    assert (part["betweenness_inf"] >= 0).all()


def _brute_flows(graph, clock, sources, flows, weights, mean, std, cutoff, options):
    weights = pd.Series(weights, index=graph.nodes_gdf.index)
    arcs = Counter()
    every = _clock_paths(graph, clock, options)
    for source, flow in zip(sources, flows):
        paths = every[source]
        reached = {t: (c, p) for t, (c, p) in paths.items() if c <= cutoff}
        scores = {t: weights[t] * np.exp(-0.5 * ((c - mean) / std) ** 2) for t, (c, _) in reached.items()}
        total = sum(scores.values())
        for target, (_, path) in reached.items():
            for arc in zip(path[:-1], path[1:]):
                arcs[arc] += flow * scores[target] / total
    return arcs


@pytest.mark.parametrize("options", [{}, {"max_transfers": 0}, {"min_transfer_min": 4.0}])
def test_flows_follow_the_clock_paths(options):
    graph = _transfer_graph()
    weights = np.linspace(0.5, 2.0, len(graph.nodes_gdf))
    sources, flows = [0, 1, 3], [10.0, 4.0, 2.5]
    for clock in CLOCKS:
        got = assign_flows(
            graph,
            source_nodes=sources,
            source_flows=flows,
            node_weights=weights,
            mean=10.0,
            std=5.0,
            cutoff=25.0,
            departure_time=clock,
            **options,
        )
        expected = _brute_flows(graph, clock, sources, flows, weights, 10.0, 5.0, 25.0, options)
        uv = graph.edges_gdf[["u", "v"]].itertuples(index=False)
        assert got["flow_uv"].tolist() == pytest.approx([expected[(u, v)] for u, v in uv])


def test_flow_window_reduces_the_per_time_flows():
    graph = _transfer_graph()
    options = {"source_nodes": [0], "source_flows": [6.0], "node_weights": np.ones(len(graph.nodes_gdf))}
    options |= {"decay": "flat", "cutoff": 30.0, "per": "arcs"}
    per_time = [assign_flows(graph, departure_time=t, **options) for t in (480, 490, 500)]
    mean = assign_flows(graph, departure_time=(480, 510, 10), **options)
    assert mean == pytest.approx(np.mean(per_time, axis=0))
    median = assign_flows(graph, departure_time=(480, 510, 10), stat="median", **options)
    assert median == pytest.approx(np.median(per_time, axis=0))


def test_timetable_options_errors():
    graph = _transfer_graph()
    with pytest.raises(ValueError, match="arrival_time"):
        centrality(graph, ["betweenness"], weight="time_min", direction="to", arrival_time=500)
    with pytest.raises(ValueError, match="max_transfers needs"):
        edge_betweenness(graph, weight="time_min", max_transfers=1)
    with pytest.raises(ValueError, match="time_min"):
        edge_betweenness(graph, departure_time=480)
    with pytest.raises(ValueError, match="stat"):
        assign_flows(graph, source_nodes=[0], source_flows=[1.0], node_weights=np.ones(12), stat="mean")


def test_urban_graph_edge_betweenness_forwards_the_clock():
    graph = _transfer_graph()
    options = {"cutoffs": 20, "weight": "time_min", "departure_time": 485, "max_transfers": 1}
    pd.testing.assert_frame_equal(graph.edge_betweenness(**options), edge_betweenness(graph, **options))
