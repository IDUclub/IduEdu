"""Searches with a departure time on a graph with a timetable (no network)."""

from datetime import time

import numpy as np
import pandas as pd
import pytest

from iduedu.graph.routing import dijkstra_parallel, multi_source_dijkstra, od_matrix, single_source_dijkstra
from iduedu.graph.timetable_routing import max_boardings, parse_clock
from iduedu.graph.urban_graph import UrbanGraph
from tests.factories import CRS, _edges, _nodes

pytestmark = pytest.mark.unit

# Line 10: platforms A(1) B(2) C(3) D(4), route-stop nodes 10..13 (pattern 1, positions 0..3), run times 4, 3, 5.
# Line 20: platform C(3) -> platform E(5) through route-stop nodes 20, 21 (pattern 2), run time 2.
# Home 0 walks 3 minutes to platform A.
COORDS = {
    0: (-30.0, 0.0),
    1: (0.0, 0.0),
    2: (40.0, 0.0),
    3: (70.0, 0.0),
    4: (120.0, 0.0),
    5: (70.0, 50.0),
    10: (0.0, 5.0),
    11: (40.0, 5.0),
    12: (70.0, 5.0),
    13: (120.0, 5.0),
    20: (75.0, 0.0),
    21: (75.0, 50.0),
}


def _line_edges(platforms, route_nodes, pattern, runs, waits):
    rows = []
    for position, (platform, node) in enumerate(zip(platforms, route_nodes)):
        rows.append(
            {
                "u": platform,
                "v": node,
                "type": "boarding",
                "time_min": waits,
                "pattern_id": pattern,
                "stop_position": position,
            }
        )
        rows.append(
            {
                "u": node,
                "v": platform,
                "type": "alighting",
                "time_min": 0.0,
                "pattern_id": pattern,
                "stop_position": position,
            }
        )
    for position, run in enumerate(runs):
        rows.append(
            {
                "u": route_nodes[position],
                "v": route_nodes[position + 1],
                "type": "bus",
                "time_min": float(run),
                "timetable_base_min": float(run),
                "pattern_id": pattern,
                "stop_position": position,
            }
        )
    return rows


def _trips(pattern, first_departures, runs, prefix):
    rows = []
    for number, start in enumerate(first_departures):
        clock = float(start)
        for position in range(len(runs) + 1):
            rows.append(
                {
                    "pattern_id": pattern,
                    "trip_id": f"{prefix}{number}",
                    "stop_position": position,
                    "arrival_min": clock,
                    "departure_min": clock,
                }
            )
            if position < len(runs):
                clock += runs[position]
    return rows


def timetable_graph(*, line20_departures=(8 * 60 + 20, 8 * 60 + 30)) -> UrbanGraph:
    rows = [{"u": 0, "v": 1, "type": "walk", "time_min": 3.0}]
    rows += _line_edges([1, 2, 3, 4], [10, 11, 12, 13], 1, [4, 3, 5], 5.0)
    rows += _line_edges([3, 5], [20, 21], 2, [2], 5.0)
    edges = _edges(COORDS, rows)
    nodes = _nodes(COORDS)
    nodes["stop_position"] = pd.Series({10: 0, 11: 1, 12: 2, 13: 3, 20: 0, 21: 1}).reindex(nodes.index)
    trips = _trips(1, [8 * 60 + 2, 8 * 60 + 12, 8 * 60 + 22], [4, 3, 5], "t")
    trips += _trips(2, list(line20_departures), [2], "s")
    return UrbanGraph(
        nodes,
        edges,
        is_multigraph=False,
        is_directed=True,
        crs=CRS,
        graph_type="public_transport",
        timetable=pd.DataFrame(trips),
    )


def test_parse_clock_and_boardings():
    assert parse_clock("08:05") == 485.0
    assert parse_clock("25:10:30") == pytest.approx(1510.5)
    assert parse_clock(time(8, 5)) == 485.0
    assert parse_clock(12) == 12.0
    for bad in ("8h", "08:61", -1, float("nan")):
        with pytest.raises(ValueError):
            parse_clock(bad)
    with pytest.raises(TypeError):
        parse_clock(None)
    assert max_boardings(None) is None
    assert max_boardings(0) == 1
    with pytest.raises(ValueError):
        max_boardings(-1)


def test_waits_for_the_next_trip_and_stays_on_board():
    graph = timetable_graph()
    # Leave home 08:02, at A 08:05, trip of 08:12, at D 08:24.
    result = single_source_dijkstra(graph, 0, target_nodes=[4], departure_time="08:02", output="distances")
    assert result.loc[4] == pytest.approx(22.0)
    # Leave home 08:09: the trip of 08:12 is caught without waiting longer.
    result = single_source_dijkstra(graph, 0, target_nodes=[4], departure_time="08:09", output="distances")
    assert result.loc[4] == pytest.approx(15.0)
    # Static graph: 3 + 5 (half the interval) + 12.
    static = single_source_dijkstra(graph, 0, target_nodes=[4], output="distances")
    assert static.loc[4] == pytest.approx(20.0)


def test_boarding_in_the_middle_of_the_line_uses_shifted_departures():
    graph = timetable_graph()
    # Platform C at 08:20: the trip of 08:12 passed C at 08:19, the next one passes at 08:29, at D 08:34.
    result = single_source_dijkstra(graph, 3, target_nodes=[4], departure_time="08:20", output="distances")
    assert result.loc[4] == pytest.approx(14.0)


def test_no_trip_left_means_unreachable():
    graph = timetable_graph()
    result = single_source_dijkstra(graph, 0, target_nodes=[4], departure_time="09:00", output="distances")
    assert np.isinf(result.loc[4])


def test_transfer_follows_both_timetables_and_transfer_limit():
    graph = timetable_graph()
    # 08:02 from home: at C 08:19 on the trip of 08:12, line 20 leaves C at 08:20, at E 08:22.
    result = single_source_dijkstra(graph, 0, target_nodes=[5], departure_time="08:02", output="distances")
    assert result.loc[5] == pytest.approx(20.0)
    limited = single_source_dijkstra(
        graph, 0, target_nodes=[5], departure_time="08:02", output="distances", max_transfers=0
    )
    assert np.isinf(limited.loc[5])
    one = single_source_dijkstra(
        graph, 0, target_nodes=[5], departure_time="08:02", output="distances", max_transfers=1
    )
    assert one.loc[5] == pytest.approx(20.0)


def test_missed_connection_waits_for_the_next_departure():
    graph = timetable_graph(line20_departures=(8 * 60 + 18, 8 * 60 + 30))
    result = single_source_dijkstra(graph, 0, target_nodes=[5], departure_time="08:02", output="distances")
    assert result.loc[5] == pytest.approx(8 * 60 + 32 - (8 * 60 + 2))


def test_paths_follow_the_trip():
    graph = timetable_graph()
    result = single_source_dijkstra(graph, 0, target_nodes=[4], departure_time="08:02", output="both")
    assert result.paths.loc[4] == [0, 1, 10, 11, 12, 13, 4]


@pytest.mark.parametrize("storage", ["eager", "lazy"])
def test_limited_paths_follow_the_label_used_for_each_target(storage):
    graph = timetable_graph()
    walk = _edges(COORDS, [{"u": 0, "v": 3, "type": "walk", "time_min": 19.0}])
    graph.edges_gdf = pd.concat([graph.edges_gdf, walk], ignore_index=True)
    expected = [0, 3, 20, 21, 5]
    cost = 19 + 9 + 2  # walk to C at 08:21, wait until 08:30, ride to E
    options = {"departure_time": 482, "output": "both", "path_storage": storage}

    fastest = graph.single_source_dijkstra(0, target_nodes=[5], **options)
    assert fastest.distances.loc[5] == 20
    assert fastest.get_path(5) == [0, 1, 10, 11, 12, 3, 20, 21, 5]

    options["max_transfers"] = 0
    single = graph.single_source_dijkstra(0, target_nodes=[3, 5], **options)
    assert single.paths_materialized is (storage == "eager")
    assert single.distances.loc[3] == 17  # The earliest label at C has already boarded line 10.
    assert single.get_path(3) == [0, 1, 10, 11, 12, 3]
    assert single.distances.loc[5] == cost
    assert single.get_path(5) == expected
    assert single.paths.loc[5] == expected

    multi = graph.multi_source_dijkstra(source_nodes=[0, 4], target_nodes=[5], **options)
    assert multi.get_path(5) == expected
    assert multi.distances.loc[5] == cost
    assert multi.nearest_sources.loc[5] == 0

    parallel = graph.dijkstra_parallel(source_nodes=[0, 4], target_nodes=[5], **options)
    assert parallel.get_path(0, 5) == expected
    assert parallel.paths.loc[0, 5] == expected
    assert parallel.get_path(4, 5) is None
    assert parallel.distances.loc[0, 5] == cost

    for mode, destinations in [("all_to_all", [5]), ("pairwise", [5, 5])]:
        od = graph.od_matrix(origins_nodes=[0, 4], destination_nodes=destinations, mode=mode, **options)
        assert od.get_path(0, 5) == expected
        assert od.get_path(4, 5) is None
        assert od.distances.iloc[0, 0] == cost
        assert od.paths.iloc[0, 0] == expected

    paths_only = graph.single_source_dijkstra(0, target_nodes=[5], departure_time=482, max_transfers=0, output="paths")
    assert paths_only.loc[5] == expected


@pytest.mark.parametrize("max_transfers", [None, 1])
def test_minimum_transfer_time_and_arrive_by_consistency(max_transfers):
    graph = timetable_graph()
    transfer = {"min_transfer_min": 3, "max_transfers": max_transfers}
    without_buffer = graph.single_source_dijkstra(0, target_nodes=[5], departure_time=482, min_transfer_min=0)
    assert without_buffer.distances.loc[5] == 20
    buffered = graph.single_source_dijkstra(0, target_nodes=[5], departure_time=482, **transfer)
    assert buffered.distances.loc[5] == 30
    assert buffered.get_path(5) == without_buffer.get_path(5)

    # A route starting at C catches the trip leaving in two minutes: there has been no earlier boarding.
    first = graph.single_source_dijkstra(3, target_nodes=[5], departure_time=498, **transfer)
    assert first.distances.loc[5] == 4

    deadline = 502
    backward = graph.single_source_dijkstra(5, target_nodes=[0, 3, 10], reverse=True, arrival_time=deadline, **transfer)
    assert backward.distances.loc[3] == 2  # Starting at C at 08:20 needs no buffer in the forward journey.
    # Starting aboard line 10 at A also leaves the boarding at C exempt.
    onboard = graph.single_source_dijkstra(10, target_nodes=[5], departure_time=492, **transfer)
    assert onboard.distances.loc[5] == backward.distances.loc[10] == 10
    latest = deadline - backward.distances.loc[0]
    assert latest == 479  # Only the 08:02 departure from A leaves enough time for the transfer at C.
    forward = graph.single_source_dijkstra(0, target_nodes=[5], departure_time=latest, **transfer)
    assert latest + forward.distances.loc[5] == deadline
    assert forward.get_path(5) == backward.get_path(0)
    late = graph.single_source_dijkstra(0, target_nodes=[5], departure_time=latest + 1, **transfer)
    assert latest + 1 + late.distances.loc[5] > deadline

    od = graph.od_matrix(origins_nodes=[0, 3], destination_nodes=[5], output="both", arrival_time=deadline, **transfer)
    assert od.get_path(0, 5) == backward.get_path(0)
    assert od.distances.loc[0, 5] == backward.distances.loc[0]


def test_transfer_buffer_reaches_analysis_kernels_and_windows():
    graph = timetable_graph()
    start = {"departure_time": 482}
    buffer = {"min_transfer_min": 3}
    objects = {"origins_nodes": [0], "object_nodes": [5]}
    assert graph.nearest_objects(**objects, **start, **buffer)["dist"].tolist() == [30]
    for direction in ("from", "to"):
        endpoints = objects if direction == "from" else {"origins_nodes": [5], "object_nodes": [0]}
        assert graph.aggregate_objects(21, direction=direction, **endpoints, **start)["count_21"].tolist() == [1]
        assert graph.aggregate_objects(21, direction=direction, **endpoints, **start, **buffer)[
            "count_21"
        ].tolist() == [0]

    reach_opts = {"cutoffs": 21, "weight": "time_min", "node_weights": pd.Series({5: 1.0})}
    assert graph.centrality(["reach"], **reach_opts, **start).loc[0, "reach_21"] == 1
    assert graph.centrality(["reach"], **reach_opts, **start, **buffer).loc[0, "reach_21"] == 0

    window = graph.od_matrix(origins_nodes=[0], destination_nodes=[5], departure_time=(482, 484), **buffer)
    assert window.loc[0, 5] == 29.5


def test_transfer_buffer_keeps_a_later_label_that_has_not_boarded():
    graph = timetable_graph()
    walk = _edges(COORDS, [{"u": 0, "v": 3, "type": "walk", "time_min": 18.0}])
    graph.edges_gdf = pd.concat([graph.edges_gdf, walk], ignore_index=True)
    # At C at 08:19 by bus or at 08:20 on foot. Only the latter can board at 08:20 with the buffer.
    result = graph.single_source_dijkstra(0, target_nodes=[3, 5], departure_time=482, min_transfer_min=3)
    assert result.distances.loc[3] == 17
    assert result.distances.loc[5] == 20
    assert result.get_path(5) == [0, 3, 20, 21, 5]


def test_od_matrix_and_parallel_search_never_search_backwards():
    graph = timetable_graph()
    matrix = od_matrix(graph, origins_nodes=[0, 1, 3], destination_nodes=[4], departure_time="08:02")
    assert matrix.loc[0, 4] == pytest.approx(22.0)
    assert matrix.loc[1, 4] == pytest.approx(12.0)  # the trip of 08:02 leaves A at once
    assert matrix.loc[3, 4] == pytest.approx(7 + 5)  # at C at 08:02: trip of 08:12 passes C at 08:09
    parallel = dijkstra_parallel(
        graph, source_nodes=[0, 3], target_nodes=[4], departure_time="08:02", output="distances"
    )
    np.testing.assert_allclose(parallel.loc[:, 4].to_numpy(), [22.0, 12.0])
    pairwise = od_matrix(graph, origins_nodes=[0, 3], destination_nodes=[4, 4], mode="pairwise", departure_time="08:02")
    np.testing.assert_allclose(pairwise["dist"].to_numpy(), [22.0, 12.0])


def test_multi_source_leaves_together():
    graph = timetable_graph()
    result = multi_source_dijkstra(graph, source_nodes=[0, 3], departure_time="08:02", output="distances")
    assert result.loc[4] == pytest.approx(12.0)


def test_scenario_edit_shifts_later_stops():
    graph = timetable_graph()
    edges = graph.edges_gdf.copy()
    faster = (edges["u"] == 11) & (edges["v"] == 12)
    edges.loc[faster, "time_min"] = 1.0  # B -> C two minutes faster
    edited = UrbanGraph(
        graph.nodes_gdf,
        edges,
        is_multigraph=False,
        is_directed=True,
        crs=CRS,
        graph_type="public_transport",
        timetable=graph.timetable,
    )
    result = single_source_dijkstra(edited, 0, target_nodes=[4], departure_time="08:02", output="distances")
    assert result.loc[4] == pytest.approx(20.0)
    # At C at 08:18 the edited trip of 08:12 passes C at 08:17: missed, the next one passes at 08:27.
    result = single_source_dijkstra(edited, 3, target_nodes=[4], departure_time="08:18", output="distances")
    assert result.loc[4] == pytest.approx(9 + 5)


def test_option_errors():
    graph = timetable_graph()
    with pytest.raises(ValueError, match="time_min"):
        single_source_dijkstra(graph, 0, departure_time="08:00", weight="length_meter")
    with pytest.raises(ValueError, match="reverse"):
        single_source_dijkstra(graph, 0, departure_time="08:00", reverse=True)
    with pytest.raises(ValueError, match="max_transfers needs"):
        single_source_dijkstra(graph, 0, max_transfers=1)
    with pytest.raises(ValueError, match="min_transfer_min needs"):
        single_source_dijkstra(graph, 0, min_transfer_min=3)
    with pytest.raises(ValueError, match="min_transfer_min needs"):
        od_matrix(graph, origins_nodes=[0], destination_nodes=[4], mode="pairwise", min_transfer_min=3)
    for invalid in (-1, float("nan")):
        with pytest.raises(ValueError, match="min_transfer_min"):
            single_source_dijkstra(graph, 0, departure_time="08:00", min_transfer_min=invalid)
    with pytest.raises(ValueError, match="method='dijkstra'"):
        od_matrix(
            graph,
            origins_nodes=[0],
            destination_nodes=[4],
            mode="pairwise",
            method="bidirectional",
            departure_time="08:00",
        )
    static = UrbanGraph(graph.nodes_gdf, graph.edges_gdf, is_multigraph=False, is_directed=True, crs=CRS)
    with pytest.raises(ValueError, match="no timetable"):
        single_source_dijkstra(static, 0, departure_time="08:00")


def test_arrival_time_finds_the_latest_departure():
    graph = timetable_graph()
    # Be at D by 08:25: the trip arriving 08:24 leaves A at 08:12, so leave home at 08:09.
    result = single_source_dijkstra(graph, 4, target_nodes=[0], reverse=True, arrival_time="08:25", output="distances")
    assert result.loc[0] == pytest.approx(16.0)
    # By 08:23 only the trip arriving 08:14 is in time: leave home at 07:59.
    result = single_source_dijkstra(graph, 4, target_nodes=[0], reverse=True, arrival_time="08:23", output="distances")
    assert result.loc[0] == pytest.approx(24.0)
    routes = single_source_dijkstra(graph, 4, target_nodes=[0], reverse=True, arrival_time="08:25", output="both")
    assert routes.paths.loc[0] == [0, 1, 10, 11, 12, 13, 4]


def test_arrival_time_through_a_transfer_and_in_od_tables():
    graph = timetable_graph()
    # Be at E by 08:22: line 20 leaves C at 08:20, the trip reaching C at 08:19 leaves A at 08:12.
    result = single_source_dijkstra(graph, 5, target_nodes=[0], reverse=True, arrival_time="08:22", output="distances")
    assert result.loc[0] == pytest.approx(13.0)
    limited = single_source_dijkstra(
        graph, 5, target_nodes=[0], reverse=True, arrival_time="08:22", output="distances", max_transfers=0
    )
    assert np.isinf(limited.loc[0])
    matrix = od_matrix(graph, origins_nodes=[0, 3], destination_nodes=[4, 5], arrival_time="08:25")
    assert matrix.loc[0, 4] == pytest.approx(16.0)
    assert matrix.loc[3, 4] == pytest.approx(6.0)  # the trip arriving 08:24 passes C at 08:19
    assert matrix.loc[3, 5] == pytest.approx(5.0)  # line 20 leaves C at 08:20 and arrives 08:22
    with pytest.raises(ValueError, match="pairwise"):
        od_matrix(graph, origins_nodes=[0], destination_nodes=[4], mode="pairwise", arrival_time="08:25")


def test_arrival_time_option_errors():
    graph = timetable_graph()
    with pytest.raises(ValueError, match="reverse=True"):
        single_source_dijkstra(graph, 4, arrival_time="08:25")
    with pytest.raises(ValueError, match="not both"):
        single_source_dijkstra(graph, 4, reverse=True, arrival_time="08:25", departure_time="08:00")


ORIGINS = [0, 1, 2, 3]
OBJECTS = [3, 4, 5, 13]
CLOCKS = range(7 * 60 + 50, 8 * 60 + 45, 3)


def _od(graph, origins, destinations, **clock):
    table = od_matrix(graph, origins_nodes=origins, destination_nodes=destinations, **clock)
    return table.reindex(index=origins, columns=destinations).to_numpy(dtype=float)


@pytest.mark.parametrize(
    "direction, key",
    [("from", "departure_time"), ("to", "arrival_time"), ("from", "arrival_time"), ("to", "departure_time")],
)
def test_aggregate_objects_follows_the_timetable(direction, key):
    from iduedu.graph.aggregations import aggregate_objects

    graph = timetable_graph()
    for clock in CLOCKS:
        sums = aggregate_objects(
            graph, [10, 20, 30], origins_nodes=ORIGINS, object_nodes=OBJECTS, direction=direction, **{key: clock}
        )
        # The time stays at the end it is given for: origins leave (from) or are reached (to) at it, or the
        # objects are reached (from, arrival) or left (to, departure) at it.
        if direction == "from":
            costs = _od(graph, ORIGINS, OBJECTS, **{key: clock})
        else:
            costs = _od(graph, OBJECTS, ORIGINS, **{key: clock}).T
        for band in (10, 20, 30):
            assert sums[f"count_{band}"].tolist() == (costs <= band).sum(axis=1).tolist(), (clock, band)


def test_nearest_objects_and_centrality_follow_the_timetable():
    from iduedu.graph.aggregations import nearest_objects
    from iduedu.graph.centrality import centrality

    graph = timetable_graph()
    for clock in CLOCKS:
        found = nearest_objects(graph, origins_nodes=ORIGINS, object_nodes=OBJECTS, k=4, departure_time=clock)
        costs = _od(graph, ORIGINS, OBJECTS, departure_time=clock)
        for row, origin in enumerate(ORIGINS):
            expected = sorted(c for c in costs[row] if np.isfinite(c))
            got = found.loc[origin, "dist"].tolist() if origin in found.index.get_level_values(0) else []
            assert got == pytest.approx(expected[: len(got)]) and len(got) == len(expected)

        reach = centrality(graph, ["reach"], cutoffs=15, weight="time_min", departure_time=clock)
        nodes = list(graph.nodes_gdf.index)
        everything = _od(graph, nodes, nodes, departure_time=clock)
        np.fill_diagonal(everything, np.inf)
        assert reach["reach_15"].tolist() == (everything <= 15).sum(axis=1).tolist()
        back = centrality(graph, ["reach"], cutoffs=15, weight="time_min", direction="to", arrival_time=clock)
        everything = _od(graph, nodes, nodes, arrival_time=clock)
        np.fill_diagonal(everything, np.inf)
        assert back["reach_15"].tolist() == (everything <= 15).sum(axis=0).tolist()


def test_aggregations_with_a_time_reject_bad_combinations():
    from iduedu.graph.aggregations import aggregate_objects, nearest_objects
    from iduedu.graph.centrality import centrality

    graph = timetable_graph()
    with pytest.raises(ValueError, match="nearest_objects"):
        nearest_objects(graph, origins_nodes=[0], object_nodes=[4], arrival_time="09:00")
    with pytest.raises(ValueError, match="max_transfers"):
        aggregate_objects(graph, 10, origins_nodes=[0], object_nodes=[4], max_transfers=1)
    with pytest.raises(ValueError, match="time_min"):
        aggregate_objects(graph, 10, origins_nodes=[0], object_nodes=[4], weight="length_meter", departure_time=480)
    with pytest.raises(ValueError, match="betweenness"):
        centrality(graph, ["betweenness"], weight="time_min", direction="to", arrival_time=480)
    with pytest.raises(ValueError, match="direction"):
        centrality(graph, ["reach"], weight="time_min", direction="to", departure_time=480)
    limited = aggregate_objects(graph, 30, origins_nodes=[0], object_nodes=[5], departure_time=480, max_transfers=0)
    assert limited["count_30"].tolist() == [0]
    assert graph.aggregate_objects(30, origins_nodes=[0], object_nodes=[5], departure_time=480)[
        "count_30"
    ].tolist() == [1]


def test_route_stop_is_reached_when_the_trip_leaves():
    graph = timetable_graph()
    # At A at 08:05; the trip of 08:12 leaves A, so its route-stop node is reached at 08:12, as boarding
    # carries the wait on the static graph too. The route-stop node at D is reached on board at 08:24.
    result = single_source_dijkstra(graph, 0, target_nodes=[10, 13, 4], departure_time="08:02", output="distances")
    assert result.loc[10] == pytest.approx(10.0)
    assert result.loc[13] == pytest.approx(22.0)
    assert result.loc[4] == pytest.approx(22.0)
    # After the last departure from A its route-stop node is not reached.
    late = single_source_dijkstra(graph, 0, target_nodes=[10], departure_time="08:30", output="distances")
    assert np.isinf(late.loc[10]) if 10 in late.index else True
