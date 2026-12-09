"""Generated schedules for route-specific OSM stop nodes and shared platforms."""

from dataclasses import replace
from datetime import time

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from shapely.geometry import box

from iduedu import UrbanGraph, generate_timetable, get_gtfs_public_transport_graph, join_pt_walk_graph
from iduedu.constants.transport_specs import DEFAULT_REGISTRY_W_TRAIN, TransportRegistry
from iduedu.graph_builders.headway_model import predict_headways, route_features
from iduedu.graph_builders.osm_timetable import logger
from tests.factories import CRS, _edges, _nodes, write_gtfs_feed

pytestmark = pytest.mark.unit

BUS_WAIT = DEFAULT_REGISTRY_W_TRAIN.get("bus").avg_wait_time_min
LINE = ("osm:r1", [(0, 1, 4.0), (1, 2, 3.0)], None)


def _pt_graph(*routes):
    """Each leg uses platform IDs. Route nodes are distinct even at shared platforms."""
    coords, types, keys, records, metadata = {}, {}, {}, [], []
    for number, (route, legs, interval) in enumerate(routes, start=1):
        platforms = sorted({stop for tail, head, _ in legs for stop in (tail, head)})
        route_nodes = {stop: 100 * number + stop for stop in platforms}
        metadata.append({"route_key": route, "source": "osm", "mode": "bus", "interval": interval})
        for platform, node in route_nodes.items():
            coords[platform] = (100.0 * platform, 0.0)
            coords[node] = (100.0 * platform, 5.0)
            types[platform], types[node] = "platform", "bus"
            keys.setdefault(platform, []).append(route)
            keys[node] = route
            records.append((platform, node, "boarding", BUS_WAIT, route))
            records.append((node, platform, "alighting", 0.0, route))
        records.extend((route_nodes[tail], route_nodes[head], "bus", run, route) for tail, head, run in legs)
    nodes = _nodes(coords).assign(type=pd.Series(types), route_key=pd.Series(keys))
    columns = ["u", "v", "type", "time_min", "route_key"]
    edges = _edges(coords, [dict(zip(columns, record), oneway=True) for record in records])
    edges["k"] = edges.groupby(["u", "v"], sort=False).cumcount()
    return UrbanGraph(
        nodes,
        edges,
        is_multigraph=True,
        is_directed=True,
        edge_direction_column="oneway",
        graph_type="public_transport",
        routes=pd.DataFrame(metadata),
    )


def _departures(graph, pattern=0):
    table = graph.timetable
    return table.loc[table["pattern_id"].eq(pattern) & table["stop_position"].eq(0), "departure_min"].sort_values()


def _od(graph, origin, dest, **kwargs):
    return graph.od_matrix(origins_nodes=[origin], destination_nodes=[dest], **kwargs).loc[origin, dest]


def test_seeded_service_day_and_edge_annotations():
    graph = _pt_graph(("osm:r2", [(2, 3, 2.0)], None), LINE)
    original = graph.edges_gdf.copy()
    options = dict(start_time=time(23, 50), end_time="24:15:00", headway_min=10)
    result = generate_timetable(graph, seed=17, **options)
    other = generate_timetable(graph, seed=19, **options)
    assert_frame_equal(result.timetable, generate_timetable(graph, seed=17, **options).timetable)
    assert_frame_equal(
        result.timetable,
        generate_timetable(_pt_graph(LINE, ("osm:r2", [(2, 3, 2.0)], None)), seed=17, **options).timetable,
    )
    assert not result.timetable["departure_min"].equals(other.timetable["departure_min"])
    phases = np.random.default_rng(17).uniform(0, 10, size=2)
    for pattern, phase in enumerate(phases):
        starts = 1430 + phase + np.arange(3) * 10
        np.testing.assert_allclose(_departures(result, pattern), starts[starts <= 1455])

    table = result.timetable
    stops = table.loc[table["pattern_id"].eq(0), "stop_position"]
    offsets = table.loc[stops.index, "departure_min"] - table.loc[stops.index].groupby("trip_id")[
        "departure_min"
    ].transform("first")
    np.testing.assert_allclose(offsets, np.array([0, 4, 7])[stops])
    np.testing.assert_array_equal(table.arrival_min, table.departure_min)
    assert table.departure_min.max() > 1455

    edges = result.edges_gdf
    main_route = edges[edges["route_key"].eq("osm:r1")]
    travel = main_route[main_route["type"].eq("bus")]
    assert travel[["pattern_id", "stop_position", "timetable_base_min"]].values.tolist() == [[0, 0, 4], [0, 1, 3]]
    for kind in ("boarding", "alighting"):
        links = main_route[main_route["type"].eq(kind)]
        assert links[["pattern_id", "stop_position"]].values.tolist() == [[0, 0], [0, 1], [0, 2]]
        assert links["timetable_base_min"].isna().all()
    assert_frame_equal(edges[original.columns], original)
    assert_frame_equal(graph.edges_gdf, original)
    assert_frame_equal(result.nodes_gdf, graph.nodes_gdf)
    assert_frame_equal(result.routes[graph.routes.columns], graph.routes)
    assert result.routes["headway_min"].tolist() == [10, 10]
    assert result.routes["headway_source"].tolist() == ["override", "override"]
    assert "headway_min" not in graph.routes
    assert graph.timetable is None
    assert_frame_equal(generate_timetable(result, seed=2).timetable, result.timetable)


@pytest.mark.parametrize(
    ("override", "interval", "expected", "source"),
    [
        ({"osm:r1": 6, "bus": 8}, "00:12:30;20", 6, "override"),
        ({"osm:r2": 6, "bus": 8}, "00:12:30;20", 8, "override"),
        (9.0, "00:12:30;20", 9, "override"),
        ({"osm:r2": 6}, "00:12:30;20", 12.5, "interval"),
        (None, "14;20", 14, "interval"),
        (None, None, None, "model"),
    ],
)
def test_headway_precedence(override, interval, expected, source):
    registry = TransportRegistry({"bus": replace(DEFAULT_REGISTRY_W_TRAIN.get("bus"), avg_wait_time_min=8)})
    graph = _pt_graph((LINE[0], LINE[1], interval))
    result = generate_timetable(graph, start_time=10, end_time=100, headway_min=override, registry=registry, seed=0)
    if source == "model":
        expected = predict_headways(graph).at[LINE[0]]
    np.testing.assert_allclose(np.diff(_departures(result)), expected)
    assert result.routes.at[LINE[0], "headway_min"] == pytest.approx(expected)
    assert result.routes.at[LINE[0], "headway_source"] == source


@pytest.mark.parametrize("interval", [None, "0", "00:00", "-2", "inf", "nan", "invalid;21", [10]])
def test_invalid_interval_uses_model_or_registry(interval):
    graph = _pt_graph((LINE[0], LINE[1], interval))
    modeled = generate_timetable(graph, seed=0)
    legacy = generate_timetable(graph, headway_model=False, seed=0)
    assert modeled.routes.at[LINE[0], "headway_source"] == "model"
    assert legacy.routes.at[LINE[0], "headway_source"] == "registry"
    assert legacy.routes.at[LINE[0], "headway_min"] == 2 * BUS_WAIT
    np.testing.assert_allclose(np.diff(_departures(legacy)), 2 * BUS_WAIT)


def test_disabled_model_uses_registry_when_another_route_has_an_interval():
    graph = _pt_graph(LINE, ("osm:r2", [(2, 3, 2.0)], "13"))
    result = generate_timetable(graph, headway_model=False, seed=0)
    np.testing.assert_allclose(np.diff(_departures(result, 0)), 2 * BUS_WAIT)
    np.testing.assert_allclose(np.diff(_departures(result, 1)), 13)


def test_mode_without_model_uses_registry():
    graph = _pt_graph(LINE)
    graph.routes["mode"] = "taxi"
    graph.edges_gdf.loc[graph.edges_gdf["type"].eq("bus"), "type"] = "taxi"
    result = generate_timetable(graph, seed=0)
    assert result.routes.at[LINE[0], "headway_source"] == "registry"
    assert result.routes.at[LINE[0], "headway_min"] == 2 * DEFAULT_REGISTRY_W_TRAIN.get("taxi").avg_wait_time_min


def test_headway_columns_survive_clipping_and_archive_round_trip(tmp_path):
    result = generate_timetable(_pt_graph(LINE), headway_min=10, seed=0)
    area = gpd.GeoSeries([box(-10, -10, 210, 10)], crs=CRS)
    assert_frame_equal(UrbanGraph.read(result.write(tmp_path / "pt.urbangraph")).routes, result.routes)
    assert_frame_equal(result.clip(area).routes, result.routes)


@pytest.mark.parametrize(
    ("headway", "interval"),
    [(0, "10"), (-1, None), (np.inf, None), (np.nan, None), ({"bus": 0}, None), ({"osm:r1": None}, None)],
)
def test_invalid_headway(headway, interval):
    with pytest.raises(ValueError, match="Headway for osm:r1 must be positive and finite"):
        generate_timetable(_pt_graph((LINE[0], LINE[1], interval)), headway_min=headway, seed=0)


def test_departure_window():
    graph = _pt_graph(LINE)
    with pytest.raises(ValueError, match="end_time"):
        generate_timetable(graph, start_time="24:01")
    end = 10 + np.random.default_rng(0).uniform(0, 10)
    result = generate_timetable(graph, start_time=0, end_time=end, headway_min=10, seed=0)
    np.testing.assert_allclose(_departures(result), [end - 10, end])
    assert result.timetable["departure_min"].max() == pytest.approx(end + 7)


def test_circular_pattern_binds_the_segment_returning_to_its_first_stop():
    graph = _pt_graph(("osm:r1", [(1, 2, 3), (2, 0, 2), (0, 1, 4)], None))
    result = generate_timetable(graph, start_time=0, end_time=100, headway_min=10, seed=0)
    edges = result.edges_gdf
    travel = edges.loc[edges["type"].eq("bus")].sort_values("stop_position")
    assert travel[["u", "v", "stop_position"]].values.tolist() == [[100, 101, 0], [101, 102, 1], [102, 100, 2]]
    assert "stop_position" not in result.nodes_gdf
    assert result.timetable["stop_position"].max() == 3
    departure = _departures(result).iloc[0] + 6
    assert _od(result, 2, 0, departure_time=departure) == pytest.approx(3, abs=1e-4)


@pytest.mark.parametrize(
    ("legs", "size"),
    [
        ([(0, 1, 4), (2, 3, 2)], 2),
        ([(0, 1, 4), (1, 2, 3), (1, 3, 2)], 3),
        ([(0, 1, 4), (0, 1, 3)], 2),
    ],
)
def test_broken_or_branching_routes_keep_all_travel_edges(legs, size):
    messages = []
    sink = logger.add(lambda message: messages.append((message.record["level"].name, message.record["message"])))
    try:
        graph = _pt_graph(("osm:r1", legs, None))
        result = generate_timetable(graph, start_time=0, end_time=100, headway_min=10, seed=0)
    finally:
        logger.remove(sink)

    assert ("DEBUG", f"OSM route osm:r1 has {len(legs)} travel edges split into {size} patterns") in messages
    assert not [level for level, _ in messages if level not in ("DEBUG", "INFO")]
    summary = [text for level, text in messages if level == "INFO"]
    assert len(summary) == 1 and summary[0].startswith("Timetable: 0 OSM routes have no travel edges")
    assert "1 are split" in summary[0]
    travel = result.edges_gdf.loc[result.edges_gdf["type"].eq("bus")]
    assert travel["pattern_id"].nunique() == size
    assert travel["pattern_id"].notna().all()
    np.testing.assert_allclose(
        [_departures(result, pattern).iloc[0] for pattern in range(size)],
        np.random.default_rng(0).uniform(0, 10, size=size),
    )
    assert result.timetable["pattern_id"].nunique() == size


def test_preserves_real_gtfs_pattern_edges_and_trips(tmp_path):
    feed = write_gtfs_feed(
        tmp_path / "feed",
        {
            "agency.txt": "agency_name,agency_url,agency_timezone\nAgency,https://example.com,Europe/Moscow\n",
            "calendar_dates.txt": "service_id,date,exception_type\ns,20250101,1\n",
            "routes.txt": "route_id,route_short_name,route_type\nr,1,3\n",
            "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\na,A,59.93,30.30\nb,B,59.94,30.30\n",
            "trips.txt": "route_id,service_id,trip_id\nr,s,t\n",
            "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "t,08:00:00,08:00:00,a,1\nt,08:04:00,08:04:00,b,2\n",
        },
    )
    gtfs = get_gtfs_public_transport_graph(feed, service_date="20250101", crs=CRS)
    graph = gtfs.join(_pt_graph(LINE))
    result = generate_timetable(graph, seed=7)
    gtfs_ids = gtfs.timetable["pattern_id"].unique()
    old_edges = graph.edges_gdf["route_key"].isin(gtfs.routes.index)
    assert_frame_equal(result.edges_gdf.loc[old_edges], graph.edges_gdf.loc[old_edges])
    assert_frame_equal(
        result.timetable.loc[result.timetable["pattern_id"].isin(gtfs_ids)].reset_index(drop=True), gtfs.timetable
    )
    assert result.timetable["pattern_id"].nunique() == 2
    assert_frame_equal(result.nodes_gdf, graph.nodes_gdf)
    osm_platform = graph.edges_gdf.loc[~old_edges & graph.edges_gdf["type"].eq("boarding"), "u"]
    assert np.isfinite(_od(result, osm_platform.iloc[0], osm_platform.iloc[-1], departure_time="08:00"))


def test_next_departure_mean_wait_and_transfer_limit():
    graph = _pt_graph(LINE, ("osm:r2", [(2, 3, 2.0)], None))
    result = generate_timetable(graph, start_time="08:00", end_time="10:00", headway_model=False, seed=0)
    first = _departures(result).iloc[0]
    headway = 2 * BUS_WAIT
    assert _od(result, 0, 2, departure_time=first + 1) == pytest.approx(headway - 1 + 7, abs=1e-4)
    times = first + (np.arange(24) + 0.5) * headway / 24
    avg = np.mean([_od(result, 0, 2, departure_time=minute) for minute in times])
    assert avg == pytest.approx(_od(graph, 0, 2), abs=1e-4)
    assert np.isinf(_od(result, 0, 3, departure_time="08:00", max_transfers=0))
    next_connection = _departures(result, 1).loc[lambda starts: starts >= first + 7].iloc[0]
    assert _od(result, 0, 3, departure_time="08:00", max_transfers=1) == pytest.approx(
        next_connection + 2 - 480, abs=1e-4
    )


def test_intermodal_join_before_and_after_generation():
    pt = _pt_graph(LINE)
    coords = {100: (0.0, 0.0), 101: (200.0, 0.0)}
    walk = UrbanGraph(
        _nodes(coords),
        _edges(coords, [{"u": 100, "v": 101, "type": "walk", "time_min": 90}]),
        is_multigraph=False,
        is_directed=False,
        graph_type="walk",
    )
    options = dict(start_time="08:00", end_time="09:00", headway_min=10, seed=0)
    generated_pt = generate_timetable(pt, **options)
    combined = join_pt_walk_graph(generated_pt, walk, add_link_edge=False, keep_largest_subgraph=False)
    intermodal = join_pt_walk_graph(pt, walk, add_link_edge=False, keep_largest_subgraph=False)
    assert_frame_equal(route_features(intermodal), route_features(pt))
    from_intermodal = generate_timetable(intermodal, **options)
    for result in (combined, from_intermodal):
        assert_frame_equal(result.timetable, generated_pt.timetable)
        assert_frame_equal(result.routes, generated_pt.routes)
        assert result.edges_gdf.loc[result.edges_gdf["type"].eq("walk"), "pattern_id"].isna().all()
        assert _od(result, 100, 101, departure_time="08:00") == pytest.approx(
            _departures(result).iloc[0] + 7 - 480, abs=1e-4
        )


def test_parallel_travel_edges_share_their_trips():
    graph = _pt_graph(("osm:r1", [(0, 1, 4.0), (0, 1, 3.0)], None))
    result = generate_timetable(graph, start_time="08:00", end_time="10:00", headway_min=10, seed=0)
    table = result.timetable
    starts = table.loc[table["stop_position"].eq(0)].set_index("trip_id")["departure_min"]
    ends = table.loc[table["stop_position"].eq(1)].set_index("trip_id")["arrival_min"]
    for minute in (480.0, 495.5, 530.0):
        # The earliest arrival over the trips of both patterns leaving the first stop after ``minute``.
        best = ends[starts[starts >= minute].index].min()
        assert _od(result, 0, 1, departure_time=minute) == pytest.approx(best - minute, abs=1e-4)


def test_pattern_without_trips_does_not_run():
    graph = _pt_graph(LINE, ("osm:r2", [(2, 3, 2.0)], None))
    # The phase of osm:r1 (seed 0: 637 minutes) falls after the end of the window, osm:r2 runs every minute.
    result = generate_timetable(
        graph, start_time="08:00", end_time="08:05", headway_min={"osm:r1": 1000, "osm:r2": 1}, seed=0
    )
    assert len(_departures(result, 0)) == 0 and len(_departures(result, 1)) > 0
    assert np.isfinite(_od(graph, 0, 2))
    assert np.isinf(_od(result, 0, 2, departure_time="08:00"))
    assert np.isfinite(_od(result, 2, 3, departure_time="08:00"))


def test_route_without_travel_edges_is_summarised_not_warned():
    graph = _pt_graph(("osm:r1", [(0, 1, 4)], None), ("osm:r2", [(0, 1, 3)], None))
    edges = graph.edges_gdf
    # A clipped route: one stop left inside the territory, its travel edges cut away.
    clipped = graph.copy()
    clipped.edges_gdf = edges.loc[~(edges["route_key"].eq("osm:r2") & edges["type"].eq("bus"))]
    messages = []
    sink = logger.add(lambda message: messages.append((message.record["level"].name, message.record["message"])))
    try:
        result = generate_timetable(clipped, start_time=0, end_time=100, headway_min=10, seed=0)
    finally:
        logger.remove(sink)

    assert [text for level, text in messages if level == "INFO"] == [
        "Timetable: 1 OSM routes have no travel edges in the graph and get no trips, 0 are split into several "
        "patterns (a clipped or broken route); per-route details at DEBUG"
    ]
    assert not [level for level, _ in messages if level not in ("DEBUG", "INFO")]
    assert set(result.timetable["pattern_id"]) == set(
        result.edges_gdf.loc[result.edges_gdf["type"].eq("bus"), "pattern_id"]
    )
