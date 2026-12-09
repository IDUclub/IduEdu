import pickle

import geopandas as gpd
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from shapely import LineString, box

from iduedu import UrbanGraph, get_gtfs_public_transport_graph, get_intermodal_graph, join_pt_walk_graph
from iduedu.graph.timetable import TIMETABLE_COLUMNS, concat_timetables, normalize_timetable, prune_timetable
from iduedu.graph_builders import intermodal_builders
from tests.factories import undirected_line_graph, write_gtfs_feed

pytestmark = pytest.mark.unit
SERVICE_DATE = "20250101"


def _table(rows):
    return pd.DataFrame(rows, columns=TIMETABLE_COLUMNS)


def test_normalize_timetable():
    source = _table([(1, "trip", 3, "1500.5", "1501"), ("1", "trip", 0, 1490, 1491), (0, 25, 0, 0, 0)])
    source.index = [10, 20, 30]
    source["unused"] = 1
    actual = normalize_timetable(source)
    expected = _table([(0, "25", 0, 0.0, 0.0), (1, "trip", 0, 1490.0, 1491.0), (1, "trip", 3, 1500.5, 1501.0)])
    expected["trip_id"] = expected["trip_id"].astype(object)
    assert_frame_equal(actual, expected)
    actual.loc[0, "pattern_id"] = 99
    assert source.loc[30, "pattern_id"] == 0
    assert normalize_timetable(None) is None
    assert normalize_timetable(_table([])) is None


@pytest.mark.parametrize("column", TIMETABLE_COLUMNS)
def test_normalize_rejects_missing_column_and_value(column):
    valid = _table([(0, "trip", 0, 0, 0)])
    with pytest.raises(ValueError, match="missing columns"):
        normalize_timetable(valid.drop(columns=column))
    with pytest.raises(ValueError, match="missing values"):
        normalize_timetable(valid.assign(**{column: None}))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([(0, "trip", 0, -1, 0)], "negative"),
        ([(0, "trip", 0, 2, 1)], "precedes arrival"),
        ([(0, "trip", 0, 1, 1), (0, "trip", 0, 1, 1)], "duplicate"),
        ([(0, "trip", 4, 12, 12), (0, "trip", 0, 10, 13)], "decrease"),
    ],
)
def test_normalize_rejects_invalid_times_and_keys(rows, message):
    with pytest.raises(ValueError, match=message):
        normalize_timetable(_table(rows))


def test_prune_and_concat_timetables():
    first = normalize_timetable(_table([(0, "trip", 0, 0, 0)]))
    second = normalize_timetable(_table([(1, "trip", 0, 3, 3)]))
    both = concat_timetables(second, None, first, second, _table([]))
    assert_frame_equal(both, pd.concat([first, second], ignore_index=True))
    assert_frame_equal(prune_timetable(both, pd.DataFrame({"pattern_id": [1, None]})), second)
    assert prune_timetable(both, pd.DataFrame({"pattern_id": [2, None]})) is None
    assert prune_timetable(both, pd.DataFrame()) is None
    assert prune_timetable(_table([]), pd.DataFrame({"pattern_id": [1]})) is None
    assert concat_timetables(None, _table([])) is None
    with pytest.raises(ValueError, match="conflicting"):
        concat_timetables(second, second.assign(departure_min=4))


@pytest.fixture
def timetable_graph():
    graph = undirected_line_graph()
    table = _table([(0, "first", 0, 0, 0), (0, "first", 1, 2, 2), (1, "last", 0, 3, 3)])
    return UrbanGraph(
        graph.nodes_gdf,
        graph.edges_gdf.assign(pattern_id=[0, None, 1]),
        is_multigraph=False,
        is_directed=False,
        timetable=table,
    )


def test_graph_copy_validate_and_pickle(timetable_graph):
    graph = timetable_graph
    assert "timetable=3" in repr(graph)
    for derived in (graph.copy(), pickle.loads(pickle.dumps(graph))):
        assert_frame_equal(derived.timetable, graph.timetable)
        derived.timetable.loc[0, "arrival_min"] = -1
        with pytest.raises(ValueError, match="negative"):
            derived.validate()
        graph.validate()

    old_state = graph.__getstate__()
    old_state.pop("timetable")
    old = UrbanGraph.__new__(UrbanGraph)
    old.__setstate__(old_state)
    assert old.timetable is None
    assert UrbanGraph.empty(timetable=graph.timetable).timetable is None


def test_graph_clip_subgraph_relabel_and_join(timetable_graph):
    graph = timetable_graph
    first = graph.subgraph_by_nodes([0, 1])
    last = graph.subgraph_by_nodes([2, 3])
    area = gpd.GeoSeries([box(-1, -1, 11, 1)], crs=graph.crs)
    assert first.timetable["trip_id"].tolist() == ["first", "first"]
    assert last.timetable["trip_id"].tolist() == ["last"]
    assert graph.subgraph_by_nodes([1, 2]).timetable is None
    assert_frame_equal(graph.clip(area).timetable, first.timetable)
    assert_frame_equal(last.relabel().timetable, last.timetable)
    assert_frame_equal(first.join(last).timetable, graph.timetable)
    assert_frame_equal(graph.clip(area, inplace=True).timetable, first.timetable)


def test_graph_archive_round_trip(tmp_path, timetable_graph):
    pytest.importorskip("pyarrow")
    path = timetable_graph.write(tmp_path / "timetable.urbangraph")
    assert_frame_equal(UrbanGraph.read(path).timetable, timetable_graph.timetable)
    old_path = undirected_line_graph().write(tmp_path / "no-timetable.urbangraph")
    assert UrbanGraph.read(old_path).timetable is None


@pytest.fixture
def timetable_feed(tmp_path):
    return write_gtfs_feed(
        tmp_path / "feed",
        {
            "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\na,Agency,https://example.com,Europe/Moscow\n",
            "calendar_dates.txt": (
                "service_id,date,exception_type\nactive,20250101,1\nactive,20250102,1\nactive,20250103,1\n"
                "other,20250102,1\n"
            ),
            "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nA,A,59.93,30.30\nB,B,59.94,30.30\nC,C,59.95,30.30\n",
            "routes.txt": "route_id,route_short_name,route_type\nR,1,3\n",
            "trips.txt": "route_id,service_id,trip_id\nR,active,night\nR,active,headway\nR,other,inactive\n",
            "stop_times.txt": (
                "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                "night,25:00:00,25:00:00,A,10\nnight,,,B,20\nnight,25:18:00,25:18:00,C,30\n"
                "headway,07:59:00,08:00:00,A,10\nheadway,08:06:00,08:07:00,B,20\n"
                "headway,08:17:00,08:17:00,C,30\n"
                "inactive,08:00:00,08:00:00,A,10\ninactive,08:08:00,08:08:00,B,20\n"
                "inactive,08:17:00,08:17:00,C,30\n"
            ),
            "frequencies.txt": (
                "trip_id,start_time,end_time,headway_secs,exact_times\n"
                "headway,08:00:00,08:20:00,600,0\nheadway,26:00:00,26:05:00,300,1\n"
            ),
        },
    )


@pytest.mark.parametrize(
    "selection",
    [
        {"service_date": SERVICE_DATE},
        {"service_dates": [SERVICE_DATE, SERVICE_DATE]},
        {"service_period": (SERVICE_DATE, SERVICE_DATE)},
    ],
)
def test_gtfs_single_day_timetable_is_independent_of_wait_window(timetable_feed, selection):
    graph = get_gtfs_public_transport_graph(timetable_feed, start_time="08:00", end_time="08:20", **selection)
    expected = [(0, "night", pos, minute, minute) for pos, minute in enumerate([1500, 1509, 1518])]
    for trip, start in [("headway@08:00:00", 480), ("headway@08:10:00", 490), ("headway@26:00:00", 1560)]:
        for position, (arrival, departure) in enumerate([(-1, 0), (6, 7), (17, 17)]):
            expected.append((0, trip, position, start + arrival, start + departure))
    assert_frame_equal(graph.timetable, normalize_timetable(_table(expected)))

    travel = graph.edges_gdf.loc[graph.edges_gdf["type"].eq("bus")]
    assert travel["stop_position"].tolist() == [0, 1]
    assert travel["stop_position"].tolist() == graph.nodes_gdf.loc[travel["u"], "stop_position"].tolist()
    assert travel["pattern_id"].tolist() == graph.nodes_gdf.loc[travel["u"], "pattern_id"].tolist()
    assert travel["timetable_base_min"].tolist() == travel["time_min"].tolist()
    assert graph.edges_gdf.loc[~graph.edges_gdf["type"].eq("bus"), "timetable_base_min"].isna().all()
    assert set(graph.edges_gdf.loc[graph.edges_gdf["type"].eq("boarding"), "time_min"]) == {5}


def test_gtfs_timetable_opt_out_and_multiple_days(timetable_feed):
    options = dict(service_date=SERVICE_DATE, start_time="08:00", end_time="08:20")
    enabled = get_gtfs_public_transport_graph(timetable_feed, **options)
    disabled = get_gtfs_public_transport_graph(timetable_feed, timetable=False, **options)
    assert disabled.timetable is None
    assert_frame_equal(disabled.nodes_gdf, enabled.nodes_gdf)
    assert_frame_equal(disabled.edges_gdf, enabled.edges_gdf.drop(columns="timetable_base_min"))
    assert_frame_equal(disabled.routes, enabled.routes)
    # These two days have identical service, but each date still counts separately.
    multi_day = get_gtfs_public_transport_graph(timetable_feed, service_dates=[SERVICE_DATE, "20250103"])
    assert multi_day.timetable is None
    assert "timetable_base_min" not in multi_day.edges_gdf
    assert get_gtfs_public_transport_graph(timetable_feed).timetable is None


def test_gtfs_timetable_expands_repeated_frequency_rows_once(tmp_path):
    # Every timed trip carries a copy of its route's frequency row (as in the Saint Petersburg feed).
    copies = "".join(f"{trip},08:00:00,08:20:00,600,0\n" for trip in ("t3", "t1", "t2"))
    feed = write_gtfs_feed(
        tmp_path / "feed",
        {
            "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\na,Agency,https://example.com,Europe/Moscow\n",
            "calendar_dates.txt": "service_id,date,exception_type\nactive,20250101,1\n",
            "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nA,A,59.93,30.30\nB,B,59.94,30.30\n",
            "routes.txt": "route_id,route_short_name,route_type\nR,1,3\n",
            "trips.txt": "route_id,service_id,trip_id\nR,active,t1\nR,active,t2\nR,active,t3\n",
            "stop_times.txt": "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            + "".join(
                f"{trip},08:{m:02d}:00,08:{m:02d}:00,A,1\n{trip},08:{m + 10:02d}:00,08:{m + 10:02d}:00,B,2\n"
                for trip, m in (("t1", 0), ("t2", 7), ("t3", 14))
            ),
            "frequencies.txt": "trip_id,start_time,end_time,headway_secs,exact_times\n"
            + copies
            + "t2,09:00:00,09:10:00,300,0\n",
        },
    )
    graph = get_gtfs_public_transport_graph(feed, service_date=SERVICE_DATE)
    expected = [
        (0, f"{trip}@{clock}", position, start + 10 * position, start + 10 * position)
        for trip, clock, start in (("t1", "08:00:00", 480), ("t1", "08:10:00", 490), ("t2", "09:00:00", 540))
        + (("t2", "09:05:00", 545),)
        for position in (0, 1)
    ]
    assert_frame_equal(graph.timetable, normalize_timetable(_table(expected)))
    # The average wait weighs each window once: (20 min x 10 + 10 min x 5) / 30 min / 2.
    boarding = graph.edges_gdf.loc[graph.edges_gdf["type"].eq("boarding"), "time_min"]
    assert boarding.tolist() == pytest.approx([25 / 6] * len(boarding))


def test_gtfs_merged_timetable_patterns_are_unique(tmp_path, timetable_feed):
    second = write_gtfs_feed(
        tmp_path / "second", {path.name: path.read_text(encoding="utf-8") for path in timetable_feed.iterdir()}
    )
    graph = get_gtfs_public_transport_graph([timetable_feed, second], service_date=SERVICE_DATE)
    variants = graph.nodes_gdf.loc[graph.nodes_gdf["type"].eq("bus"), ["route_id", "pattern_id"]].drop_duplicates()
    assert len(variants) == variants["pattern_id"].nunique() == 2
    counts = graph.timetable.groupby("pattern_id")["trip_id"].nunique()
    assert counts.index.tolist() == sorted(variants["pattern_id"].astype(int))
    assert counts.tolist() == [4, 4]
    assert graph.timetable["trip_id"].nunique() == 8


def test_intermodal_builders_keep_timetable(timetable_feed, monkeypatch):
    pt = get_gtfs_public_transport_graph(timetable_feed, service_date=SERVICE_DATE)
    platforms = pt.nodes_gdf.loc[pt.nodes_gdf["type"].eq("platform")].iloc[[0, -1]].copy()
    platforms.index = pd.Index([0, 5])
    platforms = platforms[["geometry"]]
    geometry = LineString(platforms.geometry.tolist())
    walk_edges = gpd.GeoDataFrame(
        {"u": [0], "v": [5], "length_meter": [geometry.length], "time_min": [geometry.length / 80]},
        geometry=[geometry],
        crs=pt.crs,
    )
    walk = UrbanGraph(platforms, walk_edges, is_multigraph=False, is_directed=False)
    joined = join_pt_walk_graph(pt, walk, max_dist=100, keep_largest_subgraph=False)
    assert_frame_equal(joined.timetable, pt.timetable)
    assert joined.edges_gdf.loc[joined.edges_gdf["type"].eq("walk"), "timetable_base_min"].isna().all()

    monkeypatch.setattr(intermodal_builders, "get_walk_graph", lambda **_: walk)
    monkeypatch.setattr(intermodal_builders, "get_public_transport_graph", lambda **_: pt)
    built = get_intermodal_graph(territory=box(30.29, 59.92, 30.31, 59.96), max_dist=100, keep_largest_subgraph=False)
    assert_frame_equal(built.timetable, pt.timetable)
