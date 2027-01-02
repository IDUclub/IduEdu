import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from iduedu.graph.editors import (
    UrbanGraphChanges,
    _nearest_projection_rows,
    apply_urban_graph_changes,
    clip_urban_graph,
    join_urban_graphs,
    project_objects2urban_graph,
    relabel_urban_graph,
    subgraph_by_nodes,
)
from iduedu.graph.urban_graph import UrbanGraph
from tests.factories import CRS, _edges, _nodes, directed_oneway_graph, disconnected_graph, undirected_line_graph

pytestmark = pytest.mark.unit

WALK_SPEED_M_PER_MIN = 100.0


def _two_node_graph(coords, edge_rows, *, crs=CRS, tag=None) -> UrbanGraph:
    nodes = _nodes(coords)
    if tag is not None:
        nodes["tag"] = tag
    edges = _edges(coords, edge_rows, crs=crs)
    return UrbanGraph(nodes, edges, is_multigraph=False, is_directed=False, crs=crs, graph_type="walk")


def _degree(graph: UrbanGraph, node) -> int:
    return int(((graph.edges_gdf["u"] == node) | (graph.edges_gdf["v"] == node)).sum())


# ---------------------------------------------------------------------------
# relabel / subgraph / clip
# ---------------------------------------------------------------------------


def test_relabel_urban_graph_remaps_sparse_node_ids_to_range_index():
    graph = disconnected_graph()  # node ids: 0, 1, 2, 10, 11

    relabeled = relabel_urban_graph(graph)

    assert relabeled.nodes_gdf.index.tolist() == [0, 1, 2, 3, 4]
    edge_pairs = set(zip(relabeled.edges_gdf["u"], relabeled.edges_gdf["v"]))
    assert (3, 4) in edge_pairs  # old (10, 11) edge
    # Source graph is left untouched.
    assert graph.nodes_gdf.index.tolist() == [0, 1, 2, 10, 11]


def test_relabel_urban_graph_reassigns_parallel_keys_in_row_order():
    coords = {10: (0, 0), 20: (10, 0), 30: (20, 0)}
    edges = _edges(coords, [{"u": 10, "v": 20, "k": 9}, {"u": 20, "v": 30, "k": 5}, {"u": 10, "v": 20, "k": 2}])
    graph = UrbanGraph(_nodes(coords), edges, is_multigraph=True, is_directed=False)

    result = relabel_urban_graph(graph)

    assert result.edges_gdf[["u", "v", "k"]].values.tolist() == [[0, 1, 0], [1, 2, 0], [0, 1, 1]]
    assert graph.edges_gdf["k"].tolist() == [9, 5, 2]


def test_subgraph_by_nodes_keeps_only_internal_edges():
    graph = undirected_line_graph()

    sub = subgraph_by_nodes(graph, [0, 1, 2])

    assert set(sub.nodes_gdf.index) == {0, 1, 2}
    edge_pairs = set(zip(sub.edges_gdf["u"], sub.edges_gdf["v"]))
    assert edge_pairs == {(0, 1), (1, 2)}  # (2, 3) dropped


def test_subgraph_by_nodes_rejects_unknown_node():
    graph = undirected_line_graph()

    with pytest.raises(ValueError, match="absent in graph"):
        subgraph_by_nodes(graph, [0, 999])


def test_clip_urban_graph_keeps_nodes_inside_polygon():
    graph = undirected_line_graph()  # nodes at x = 0, 10, 20, 30 (y = 0)
    polygon = gpd.GeoSeries([box(-5.0, -5.0, 15.0, 5.0)], crs=CRS)  # metres, in the graph CRS

    clipped = clip_urban_graph(graph, polygon)

    assert set(clipped.nodes_gdf.index) == {0, 1}
    # A bare shapely geometry is in EPSG:4326, as territory in the graph builders.
    assert set(clip_urban_graph(graph, polygon.to_crs(4326).iloc[0]).nodes_gdf.index) == {0, 1}
    edge_pairs = set(zip(clipped.edges_gdf["u"], clipped.edges_gdf["v"]))
    assert edge_pairs == {(0, 1)}


def test_clip_urban_graph_rejects_non_geometry_polygon():
    graph = undirected_line_graph()

    with pytest.raises(TypeError, match="shapely geometry"):
        clip_urban_graph(graph, "not-a-polygon")


# ---------------------------------------------------------------------------
# join
# ---------------------------------------------------------------------------


def test_join_urban_graphs_merges_nodes_and_edges():
    left = _two_node_graph({0: (0.0, 0.0), 1: (10.0, 0.0)}, [{"u": 0, "v": 1}])
    right = _two_node_graph({1: (10.0, 0.0), 2: (20.0, 0.0)}, [{"u": 1, "v": 2}])

    joined = join_urban_graphs(left, right, graph_type="merged")

    assert set(joined.nodes_gdf.index) == {0, 1, 2}
    assert set(zip(joined.edges_gdf["u"], joined.edges_gdf["v"])) == {(0, 1), (1, 2)}
    assert joined.type == "merged"


def test_join_urban_graphs_node_conflict_selects_winning_side():
    left = _two_node_graph({0: (0.0, 0.0), 1: (10.0, 0.0)}, [{"u": 0, "v": 1}], tag="L")
    right = _two_node_graph({1: (10.0, 0.0), 2: (20.0, 0.0)}, [{"u": 1, "v": 2}], tag="R")

    keep_left = join_urban_graphs(left, right, node_conflict="left")
    keep_right = join_urban_graphs(left, right, node_conflict="right")

    assert keep_left.nodes_gdf.loc[1, "tag"] == "L"
    assert keep_right.nodes_gdf.loc[1, "tag"] == "R"


def test_join_urban_graphs_rejects_duplicate_edge_keys():
    left = _two_node_graph({0: (0.0, 0.0), 1: (10.0, 0.0)}, [{"u": 0, "v": 1}])
    right = _two_node_graph({0: (0.0, 0.0), 1: (10.0, 0.0)}, [{"u": 0, "v": 1}])

    with pytest.raises(ValueError, match="Duplicate edge keys"):
        join_urban_graphs(left, right)


def test_join_urban_graphs_rejects_crs_mismatch():
    left = _two_node_graph({0: (0.0, 0.0), 1: (10.0, 0.0)}, [{"u": 0, "v": 1}])
    right_coords = {2: (0.0, 0.0), 3: (1.0, 0.0)}
    right_nodes = gpd.GeoDataFrame(
        geometry=[Point(xy) for xy in right_coords.values()],
        index=list(right_coords),
        crs="EPSG:4326",
    )
    right_edges = gpd.GeoDataFrame(
        [{"u": 2, "v": 3, "geometry": LineString([(0, 0), (1, 0)]), "length_meter": 1.0, "time_min": 1.0}],
        geometry="geometry",
        crs="EPSG:4326",
    )
    right = UrbanGraph(right_nodes, right_edges, is_multigraph=False, is_directed=False, crs="EPSG:4326")

    with pytest.raises(ValueError, match="CRS mismatch"):
        join_urban_graphs(left, right)


# ---------------------------------------------------------------------------
# project_objects2urban_graph + apply_urban_graph_changes
# ---------------------------------------------------------------------------


def test_project_objects_splits_nearest_edge_and_connects_object():
    graph = undirected_line_graph()
    objects = gpd.GeoDataFrame(index=[1000], geometry=[Point(15.0, 5.0)], crs=CRS)

    changes, object2node = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)

    assert object2node.index.tolist() == [1000]
    assert changes.nodes_gdf is not None and not changes.nodes_gdf.empty
    assert changes.edges_gdf is not None and not changes.edges_gdf.empty
    # Nearest edge (1, 2) is scheduled for replacement by the split segments.
    deleted = set(zip(changes.edges_to_delete["u"], changes.edges_to_delete["v"]))
    assert (1, 2) in deleted

    new_graph = apply_urban_graph_changes(graph, changes)
    obj_node = object2node.loc[1000]
    assert obj_node in new_graph.nodes_gdf.index
    assert len(new_graph.nodes_gdf) > len(graph.nodes_gdf)
    remaining = set(zip(new_graph.edges_gdf["u"], new_graph.edges_gdf["v"]))
    assert (1, 2) not in remaining  # original edge replaced by split parts
    assert changes.edges_gdf[["u", "v"]].dtypes.tolist() == [np.int64, np.int64]
    assert new_graph.edges_gdf[["u", "v"]].dtypes.tolist() == [np.int64, np.int64]


@pytest.mark.parametrize("cut_x", [(17.123,), (17.123, 61.234)], ids=["one-cut", "two-cuts"])
@pytest.mark.parametrize(
    "edge_type, length, time, route_key",
    [
        pytest.param("drive", 100.0, 0.083, None, id="drive"),
        pytest.param("subway", 150.0, 0.051, "subway:1", id="subway"),
        pytest.param("boarding", 0.0, 4.5, "subway:1", id="boarding"),
        pytest.param("walk", np.nan, np.nan, None, id="missing-costs"),
    ],
)
def test_projection_preserves_split_edge_costs(cut_x, edge_type, length, time, route_key):
    coords = {0: (0.0, 0.0), 1: (100.0, 0.0)}
    attrs = {"type": edge_type, "route_key": route_key, "name": "example", "speed_kmh": 72, "custom": "value"}
    edge = {"u": 0, "v": 1, "oneway": True, "length_meter": length, "time_min": time, **attrs}
    graph = UrbanGraph(
        _nodes(coords),
        _edges(coords, [edge]),
        is_multigraph=False,
        is_directed=True,
        edge_direction_column="oneway",
        crs=CRS,
    )
    objects = gpd.GeoDataFrame(geometry=[Point(x, 7.1259) for x in cut_x], crs=CRS)

    changes, mapping = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)
    result = apply_urban_graph_changes(graph, changes)
    assert changes.edges_to_delete[["u", "v"]].values.tolist() == [[0, 1]]
    connectors = result.edges_gdf.loc[result.edges_gdf["u"].isin(mapping)]
    pieces = result.edges_gdf.drop(index=connectors.index)
    assert len(pieces) == len(cut_x) + 1
    assert pieces["oneway"].tolist() == [True] * len(pieces)
    assert pieces["u"].tolist() == [0, *pieces["v"].iloc[:-1]]
    assert pieces["v"].iloc[-1] == 1
    for name, value in attrs.items():
        assert pieces[name].tolist() == [value] * len(pieces)

    fractions = np.diff((0.0, *cut_x, 100.0)) / 100.0
    for name, value in (("length_meter", length), ("time_min", time)):
        if np.isnan(value):
            assert pieces[name].isna().all()
        else:
            assert pieces[name].to_numpy() == pytest.approx(fractions * value, rel=1e-12, abs=0)
            assert pieces[name].sum() == pytest.approx(value, rel=1e-12, abs=0)

    assert connectors["oneway"].tolist() == [False] * len(cut_x)
    assert connectors["length_meter"].tolist() == [7.126] * len(cut_x)
    assert connectors["time_min"].tolist() == [0.07] * len(cut_x)


def test_projection_does_not_split_zero_length_edge():
    coords = {0: (0.0, 0.0), 1: (0.0, 0.0)}
    graph = _two_node_graph(coords, [{"u": 0, "v": 1, "time_min": 2.0}])
    objects = gpd.GeoDataFrame(geometry=[Point(0.0, 1.0)], crs=CRS)

    changes, _ = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)

    assert changes.edges_to_delete.empty
    assert len(changes.edges_gdf) == 1  # Only the connector was added.


def test_project_objects_snaps_to_existing_endpoint_without_splitting():
    graph = undirected_line_graph()
    objects = gpd.GeoDataFrame(index=[1000], geometry=[Point(0.0, 3.0)], crs=CRS)

    changes, object2node = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)

    assert changes.edges_to_delete.empty  # endpoint snap does not split any edge
    new_graph = apply_urban_graph_changes(graph, changes)
    # Original edge (0, 1) is preserved.
    assert ((new_graph.edges_gdf["u"] == 0) & (new_graph.edges_gdf["v"] == 1)).any()
    object_node = object2node.loc[1000]
    assert object_node in new_graph.nodes_gdf.index
    assert _degree(new_graph, object_node) > 0  # the connector edge is part of the changes
    # The endpoint id comes from the nearest-edge join; it stays an integer.
    assert changes.edges_gdf[["u", "v"]].dtypes.tolist() == [np.int64, np.int64]


def test_project_objects_preserves_node_ids_and_connector_order_across_groups():
    graph = undirected_line_graph()
    graph.is_directed = True  # Connector edges come in forward/reverse pairs.
    objects = gpd.GeoDataFrame(
        index=["first", "end", "second", "shared"],
        geometry=[Point(15, 5), Point(0, 3), Point(25, 4), Point(15, 5)],
        crs=CRS,
    )

    changes, mapping = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)

    assert list(mapping.items()) == [("end", 4), ("first", 7), ("shared", 8), ("second", 9)]
    assert changes.nodes_gdf.index.tolist() == [4, 5, 7, 8, 6, 9]
    assert list(zip(changes.edges_gdf["u"], changes.edges_gdf["v"])) == [
        (4, 0),
        (0, 4),
        (7, 5),
        (5, 7),
        (8, 5),
        (5, 8),
        (9, 6),
        (6, 9),
        (1, 5),
        (5, 2),
        (2, 6),
        (6, 3),
    ]


@pytest.mark.parametrize("add_link_edge", [True, False])
def test_project_objects_lying_on_edge_reuses_projection_node(add_link_edge):
    graph = undirected_line_graph()
    # The object sits exactly on edge (1, 2): a connector edge would have zero length.
    objects = gpd.GeoDataFrame(index=[1000], geometry=[Point(15.0, 0.0)], crs=CRS)

    changes, object2node = project_objects2urban_graph(
        graph, objects, WALK_SPEED_M_PER_MIN, add_link_edge=add_link_edge
    )

    # Only the projection node is created, and the object is mapped onto it.
    assert len(changes.nodes_gdf) == 1
    object_node = object2node.loc[1000]
    assert object_node == changes.nodes_gdf.index[0]

    new_graph = apply_urban_graph_changes(graph, changes)
    assert _degree(new_graph, object_node) > 0
    assert not new_graph.nodes_gdf.geometry.duplicated().any()


@pytest.mark.parametrize("add_link_edge", [True, False])
def test_project_objects_lying_on_node_reuses_existing_node(add_link_edge):
    graph = undirected_line_graph()
    objects = gpd.GeoDataFrame(index=[1000], geometry=[Point(10.0, 0.0)], crs=CRS)  # exactly node 1

    changes, object2node = project_objects2urban_graph(
        graph, objects, WALK_SPEED_M_PER_MIN, add_link_edge=add_link_edge
    )

    assert object2node.loc[1000] == 1
    assert changes.nodes_gdf is None  # nothing to add, the object reuses node 1
    assert changes.edges_to_delete.empty

    new_graph = apply_urban_graph_changes(graph, changes)
    assert len(new_graph.nodes_gdf) == len(graph.nodes_gdf)
    assert _degree(new_graph, 1) == _degree(graph, 1)


def test_project_objects_prefers_endpoint_over_equally_distant_edge_interior():
    coords = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (13.0, 3.0), 3: (13.0, -3.0)}
    graph = _two_node_graph(coords, [{"u": 0, "v": 1}, {"u": 2, "v": 3}])
    # 1.5 m from node 1 and 1.5 m from the interior of edge (2, 3).
    objects = gpd.GeoDataFrame(index=[1000], geometry=[Point(11.5, 0.0)], crs=CRS)

    changes, object2node = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)

    # Snapping to the existing node wins, so no edge is split.
    assert changes.edges_to_delete.empty
    new_graph = apply_urban_graph_changes(graph, changes)
    object_node = object2node.loc[1000]
    assert _degree(new_graph, object_node) > 0
    assert set(zip(new_graph.edges_gdf["u"], new_graph.edges_gdf["v"])) >= {(0, 1), (2, 3)}


def test_project_objects_returns_empty_changes_when_outside_max_dist():
    graph = undirected_line_graph()
    objects = gpd.GeoDataFrame(index=[1000], geometry=[Point(15.0, 1000.0)], crs=CRS)

    changes, object2node = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN, max_dist=10.0)

    assert object2node.empty
    assert changes.nodes_gdf is None
    assert changes.edges_gdf is None


@pytest.mark.parametrize(
    "objects, kwargs, exc, match",
    [
        (pd.DataFrame({"geometry": [Point(0, 0)]}), {}, TypeError, "GeoDataFrame"),
        (gpd.GeoDataFrame(geometry=[], crs=CRS), {}, ValueError, "empty"),
        (
            gpd.GeoDataFrame(index=["a", "a"], geometry=[Point(0, 0), Point(1, 0)], crs=CRS),
            {},
            ValueError,
            "unique",
        ),
    ],
)
def test_project_objects_validates_objects(objects, kwargs, exc, match):
    graph = undirected_line_graph()
    with pytest.raises(exc, match=match):
        project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN, **kwargs)


@pytest.mark.parametrize("speed", [0.0, -5.0])
def test_project_objects_rejects_non_positive_speed(speed):
    graph = undirected_line_graph()
    objects = gpd.GeoDataFrame(index=["obj"], geometry=[Point(15.0, 5.0)], crs=CRS)

    with pytest.raises(ValueError, match="must be > 0"):
        project_objects2urban_graph(graph, objects, speed)


def test_nearest_projection_keeps_join_order_and_distance_boundary():
    coords = {0: (0, 0), 1: (10, 0), 2: (0, 4), 3: (10, 4)}
    edges = _edges(coords, [{"u": 2, "v": 3}, {"u": 0, "v": 1}])
    edges.index = [9, 5]
    objects = gpd.GeoDataFrame(
        geometry=[Point(5, -2), Point(5, 2), Point(5, 6.01), Point()], index=[4, 1, 3, 2], crs=CRS
    )
    expected = (
        objects.reset_index(names="object_index")
        .sjoin_nearest(edges.assign(edge_geometry=edges.geometry), how="inner", max_distance=2)
        .rename_geometry("object_geometry")
        .rename(columns={"index_right": "edge_index"})
        .reset_index(drop=True)
    )

    actual = _nearest_projection_rows(objects, edges, ["u", "v"], max_dist=2)

    assert expected["object_index"].tolist() == [4, 1, 1]
    pd.testing.assert_frame_equal(actual, expected[actual.columns])


def test_projection_uses_the_cached_index_in_a_projected_metre_crs(monkeypatch):
    graph = undirected_line_graph()
    objects = gpd.GeoDataFrame(geometry=[Point(3, 4)], crs=CRS)

    def unexpected_estimate(*args, **kwargs):  # pylint: disable=unused-argument
        pytest.fail("a projected metre CRS does not need a UTM estimate")

    monkeypatch.setattr(gpd.GeoDataFrame, "estimate_utm_crs", unexpected_estimate)
    changes, first = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)
    assert graph.edges_gdf.has_sindex
    index = graph.edges_gdf.sindex
    _, second = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)

    assert graph.edges_gdf.sindex is index
    assert changes.edges_gdf["length_meter"].tolist() == [4.0, 3.0, 7.0]
    pd.testing.assert_series_equal(first, second)


def test_apply_changes_rejects_multigraph_flag_mismatch():
    graph = undirected_line_graph()  # is_multigraph=False
    changes = UrbanGraphChanges(is_multigraph=True, is_directed=False)

    with pytest.raises(ValueError, match="is_multigraph"):
        apply_urban_graph_changes(graph, changes)


def test_apply_changes_rejects_deleting_absent_edge():
    graph = undirected_line_graph()
    changes = UrbanGraphChanges(
        edges_to_delete=pd.DataFrame([{"u": 0, "v": 99}]),
        is_multigraph=False,
        is_directed=False,
    )

    with pytest.raises(ValueError, match="not present"):
        apply_urban_graph_changes(graph, changes)


def test_apply_changes_rejects_node_id_collision():
    graph = undirected_line_graph()
    colliding = gpd.GeoDataFrame(index=[0], geometry=[Point(0.0, 0.0)], crs=CRS)
    changes = UrbanGraphChanges(nodes_gdf=colliding, is_multigraph=False, is_directed=False)

    with pytest.raises(ValueError, match="collision"):
        apply_urban_graph_changes(graph, changes)


def test_apply_changes_rejects_unknown_new_edge_endpoint():
    graph = undirected_line_graph()
    edges = graph.edges_gdf.iloc[[0]].assign(v=99)
    changes = UrbanGraphChanges(edges_gdf=edges)

    with pytest.raises(ValueError, match=r"Some edge endpoints are missing in nodes_gdf.index: \[99\]"):
        apply_urban_graph_changes(graph, changes)


def test_apply_changes_allows_replacing_an_edge_but_rejects_a_duplicate_key():
    graph = undirected_line_graph()
    edge = graph.edges_gdf.iloc[[0]].assign(time_min=8.0)

    with pytest.raises(ValueError, match=r"edges_gdf must have unique \['u','v'\]"):
        apply_urban_graph_changes(graph, UrbanGraphChanges(edges_gdf=edge))

    result = apply_urban_graph_changes(graph, UrbanGraphChanges(edges_gdf=edge, edges_to_delete=edge[["u", "v"]]))
    pd.testing.assert_frame_equal(result.edges_gdf, pd.concat([graph.edges_gdf.iloc[1:], edge], ignore_index=True))
    result.validate()


def test_apply_changes_rejects_missing_direction_on_new_edge():
    graph = directed_oneway_graph()
    edge = graph.edges_gdf.iloc[[0]].drop(columns="oneway").assign(v=2)

    with pytest.raises(ValueError, match=r"edges_gdf\['oneway'\] contains NaN"):
        apply_urban_graph_changes(graph, UrbanGraphChanges(edges_gdf=edge, is_directed=True))


def test_apply_changes_rejects_nonboolean_updated_direction():
    graph = directed_oneway_graph()
    update = pd.DataFrame({"u": [0], "v": [1], "oneway": [2]})

    with pytest.raises(ValueError, match="must contain only boolean values"):
        apply_urban_graph_changes(graph, UrbanGraphChanges(edges_to_update=update, is_directed=True))


# ---------------------------------------------------------------------------
# UrbanGraphChanges validation
# ---------------------------------------------------------------------------


def test_changes_rejects_non_geodataframe_nodes():
    with pytest.raises(TypeError, match="nodes_gdf must be GeoDataFrame"):
        UrbanGraphChanges(nodes_gdf=pd.DataFrame({"geometry": [Point(0, 0)]}))


def test_changes_rejects_edges_missing_required_columns():
    bad_edges = gpd.GeoDataFrame(
        [{"u": 0, "geometry": LineString([(0, 0), (1, 0)])}],
        geometry="geometry",
        crs=CRS,
    )
    with pytest.raises(ValueError, match="missing required columns"):
        UrbanGraphChanges(edges_gdf=bad_edges, is_multigraph=False)


# ---------------------------------------------------------------------------
# large and coordinate node ids
# ---------------------------------------------------------------------------

BIG = 5_400_000_000_000_000_001  # floats cannot hold it


def test_project_objects_keeps_node_ids_above_2_53():
    coords = {BIG: (0.0, 0.0), BIG + 2: (100.0, 0.0)}
    graph = _two_node_graph(coords, [{"u": BIG, "v": BIG + 2}])
    objects = gpd.GeoDataFrame(geometry=[Point(0.0, 5.0), Point(50.0, 5.0)], crs=CRS)
    changes, object2node = project_objects2urban_graph(graph, objects, WALK_SPEED_M_PER_MIN)
    result = apply_urban_graph_changes(graph, changes)
    ids = set(result.nodes_gdf.index)
    assert {BIG, BIG + 2} <= ids and set(object2node) <= ids
    assert set(result.edges_gdf["u"]) | set(result.edges_gdf["v"]) <= ids
    assert changes.edges_to_delete[["u", "v"]].values.tolist() == [[BIG, BIG + 2]]


def test_relabel_by_coordinates_keeps_exact_int64_ids():
    result = relabel_urban_graph(undirected_line_graph(), by="coordinates")
    assert result.edges_gdf["u"].dtype == "int64" and result.nodes_gdf.index.min() > 2**53
    assert set(result.edges_gdf["u"]) | set(result.edges_gdf["v"]) <= set(result.nodes_gdf.index)


def test_relabel_by_coordinates_hashes_nodes_that_share_a_point():
    coords = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0), 3: (10.0, 0.0)}
    nodes = _nodes(coords)
    nodes["route"] = ["1", "2", "2", None]
    edges = _edges(coords, [{"u": 0, "v": 3}, {"u": 1, "v": 3}, {"u": 2, "v": 3}])
    graph = UrbanGraph(nodes, edges, is_multigraph=False, is_directed=True, crs=CRS, graph_type="public_transport")
    with pytest.raises(ValueError, match="on_duplicate='hash'"):
        relabel_urban_graph(graph, by="coordinates")
    first = relabel_urban_graph(graph, by="coordinates", on_duplicate="hash")
    again = relabel_urban_graph(graph, by="coordinates", on_duplicate="hash")
    ids = first.nodes_gdf.index
    assert ids.equals(again.nodes_gdf.index) and ids.is_unique
    assert (ids[:3] < 0).all() and ids[3] > 0  # equal points hashed, the lone node keeps its coordinate id
    assert set(first.edges_gdf["u"]) == set(ids[:3])
    with pytest.raises(ValueError, match="on_duplicate"):
        relabel_urban_graph(graph, by="coordinates", on_duplicate="skip")


def test_another_object_does_not_move_the_projections():
    nodes = gpd.GeoDataFrame(geometry=[Point(500_000, 6_000_000), Point(500_100, 6_000_000)], crs=32636)
    edges = gpd.GeoDataFrame(
        {"u": [0], "v": [1], "length_meter": [100.0], "time_min": [1.25]},
        geometry=[LineString(nodes.geometry.tolist())],
        crs=32636,
    )
    graph = UrbanGraph(nodes, edges, is_multigraph=False, is_directed=False)

    def metres_to_the_end(*positions):
        houses = gpd.GeoDataFrame(geometry=[Point(500_000 + x, 6_000_005) for x in positions], crs=32636)
        after, house_nodes = graph.project_objects(houses, speed_m_per_min=80)
        return after, after.shortest_path(house_nodes.iloc[-1], 1, weight="length_meter")[0]

    _, alone = metres_to_the_end(44)
    _, with_a_neighbour = metres_to_the_end(36, 44)
    shared, with_the_house_opposite = metres_to_the_end(44, 44)

    assert alone == pytest.approx(61.0)
    assert with_a_neighbour == pytest.approx(alone)
    assert with_the_house_opposite == pytest.approx(alone)
    assert len(shared.nodes_gdf) == 2 + 1 + 2  # equal projections still share one node of the street
