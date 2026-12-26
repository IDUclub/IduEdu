"""Evaluate the exported OSM headway models without a network connection."""

from pathlib import Path
from runpy import run_path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from iduedu import UrbanGraph, join_urban_graphs, read_urban_graph
from iduedu.graph_builders.headway_model import load_models, predict_headways, predict_ln, route_features
from iduedu.graph_builders.public_transport_builders import osm_routes_table
from tests.factories import _edges, _nodes

pytestmark = pytest.mark.unit


def _pt_graph(*routes):
    coords, edges, metadata = {}, [], []
    for number, (mode, midpoint, half_length) in enumerate(routes, start=1):
        key = f"osm:r{number}"
        u, v = 2 * number, 2 * number + 1
        coords[u], coords[v] = (midpoint - half_length, 0.0), (midpoint + half_length, 0.0)
        edges.append({"u": u, "v": v, "route_key": key, "type": mode})
        metadata.append({"route_key": key, "mode": mode, "ref": str(number)})
    return UrbanGraph(
        _nodes(coords),
        _edges(coords, edges),
        is_multigraph=False,
        is_directed=True,
        graph_type="public_transport",
        routes=pd.DataFrame(metadata),
    )


def test_route_features_count_nearby_midpoints_of_the_same_mode():
    graph = _pt_graph(
        ("bus", 0, 100),
        ("bus", 3000, 400),
        ("bus", 10000, 200),
        ("bus", 10001, 500),
        ("tram", 0, 100),
        ("bus", 0, 100),
    )
    graph.nodes_gdf.at[13, "geometry"] = Point()
    features = route_features(graph).reindex(graph.routes.index)
    assert len(features.columns) == 26
    assert features.columns.tolist() == load_models()["features"]
    np.testing.assert_allclose(features["ln_routes_3km"], np.log1p([2, 2, 2, 2, 1, np.nan]))
    np.testing.assert_allclose(features["ln_routes_10km"], np.log1p([3, 4, 4, 3, 1, np.nan]))


def test_route_number_features_use_ref_and_rank_numbered_neighbours_of_the_same_mode():
    graph = _pt_graph(
        ("bus", 0, 100),
        ("bus", 2000, 100),
        ("bus", 5000, 100),
        ("bus", 10000, 100),
        ("bus", 25000, 100),
        ("bus", 25000, 100),
        ("tram", 0, 100),
    )
    graph.routes["ref"] = ["1", "N2-42", " 02 ", "10A", "99", "Airport", "1"]
    graph.routes["name"] = "Route 50"
    features = route_features(graph).reindex(graph.routes.index)
    np.testing.assert_allclose(features["ln_number"], np.log1p([1, 2, 2, 10, 99, np.nan, 1]))
    np.testing.assert_allclose(features["num_rank10"], [0, 0.5, 0.5, 1, np.nan, np.nan, np.nan])
    assert features["shelter_share"].isna().all()


def test_osm_shelter_share_survives_graph_operations(tmp_path):
    platform = {"type": "node", "ref": 1, "role": " Platform_ENTRY_ONLY "}
    stop = {"type": "node", "ref": 2, "role": " STOP_exit_only "}
    relations = [
        [platform, platform, {"type": "way", "ref": 1, "role": "platform"}, stop],
        [stop],
        [{"type": "relation", "ref": 1, "role": "platform"}],
    ]
    elements = [
        {"type": "node", "id": 1, "tags": {"shelter": " YeS "}},
        {"type": "node", "id": 2, "tags": {"shelter": "yes"}},
        # The platform way with id 1 is missing. The node with that id cannot supply its tags.
    ]
    elements += [
        {"type": "relation", "id": rid, "tags": {"route": "bus"}, "transport_type": "bus", "members": members}
        for rid, members in enumerate(relations, start=1)
    ]
    routes = osm_routes_table(pd.DataFrame(elements), ["bus"])
    expected = routes["shelter_share"]
    np.testing.assert_array_equal(expected, [0.5, 1.0, np.nan])

    graph = _pt_graph(("bus", 0, 100), ("bus", 2000, 100), ("bus", 4000, 100))
    graph.routes["shelter_share"] = expected
    pd.testing.assert_series_equal(route_features(graph)["shelter_share"].sort_index(), expected.sort_index())
    kept = gpd.GeoSeries([box(-200, -1, 200, 1), box(3800, -1, 4200, 1)], crs=graph.crs)
    clipped = graph.clip(kept).relabel()
    old_graph = graph.clip(gpd.GeoSeries([box(1800, -1, 2200, 1)], crs=graph.crs))
    old_graph.routes = old_graph.routes.drop(columns="shelter_share")
    joined = join_urban_graphs(clipped, old_graph)
    restored = read_urban_graph(joined.write(tmp_path / "shelters.urbangraph"))
    expected_restored = expected.copy()
    expected_restored.loc["osm:r2"] = np.nan
    pd.testing.assert_series_equal(restored.routes["shelter_share"].sort_index(), expected_restored)


def test_distant_route_does_not_change_predicted_headway():
    routes = (("bus", 0, 100), ("bus", 2000, 200))
    baseline = predict_headways(_pt_graph(*routes))
    extended = predict_headways(_pt_graph(*routes, ("bus", 15000, 500)))
    assert extended.at["osm:r1"] == baseline.at["osm:r1"]


def test_evaluate_tree_and_linear_model():
    features = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [3.0, 2.0, 1.0, 0.0]})
    tree = [[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 1], [0, -1, 2]]
    boosted = {"kind": "boosting", "columns": ["a"], "baseline": 1.5, "trees": [tree, tree]}
    linear = {"kind": "linear", "columns": ["b", "a"], "intercept": 2.0, "coef": [3.0, -1.0]}
    np.testing.assert_array_equal(predict_ln(boosted, features), [-0.5, -0.5, 5.5, -0.5])
    np.testing.assert_array_equal(predict_ln(linear, features), [10.0, 6.0, 2.0, np.nan])


def test_evaluate_models_on_matched_osm_rows(monkeypatch):
    draft = Path(__file__).resolve().parents[1] / "paper2026" / "drafts" / "headway_model"
    scripts = ("headway_trees.py", "exp_robust.py", "eval_v2.py")
    if not all((draft / name).is_file() for name in ("osm_matched.parquet", *scripts)):
        pytest.skip("The research data and evaluator are optional in a source checkout")
    pytest.importorskip("pyarrow")
    pytest.importorskip("sklearn")
    cities = ("amsterdam", "milan")
    paths = [draft / "osm_train" / f"{city}.parquet" for city in cities]
    tag_paths = [draft / "route_tags" / f"{city}.parquet" for city in cities]
    if not all(path.is_file() for path in paths + tag_paths):
        pytest.skip("Full route features for the matched sample are unavailable")

    keys = ["city_key", "route_key", "mode"]
    matched = pd.read_parquet(draft / "osm_matched.parquet", columns=keys)
    training = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    monkeypatch.syspath_prepend(str(draft))
    prepare = run_path(str(draft / "exp_robust.py"))["prepare"]
    number_rank = run_path(str(draft / "eval_v2.py"))["number_rank"]
    models = load_models()
    features = prepare(training).assign(
        ln_number=np.log1p(training["number_value"].astype(float)), num_rank10=number_rank(training)
    )
    tags = pd.concat([pd.read_parquet(path) for path in tag_paths], ignore_index=True)
    tag_keys = ["city_key", "route_key"]
    rows = (
        training[keys]
        .join(features.drop(columns=keys, errors="ignore"))
        .merge(tags.drop_duplicates(tag_keys)[[*tag_keys, "shelter_share"]], on=tag_keys, how="left")
        .merge(matched.drop_duplicates(), on=keys)
        .groupby("mode")
        .head(4)
    )
    reference = run_path(str(draft / "headway_trees.py"))["predict_ln"]
    for mode, entry in models["modes"].items():
        sample = rows.loc[rows["mode"].eq(mode), models["features"]].fillna(models["fill"]).fillna(0.0)
        assert len(sample) >= 2, mode
        np.testing.assert_allclose(predict_ln(entry, sample), reference(entry, sample), rtol=1e-14, atol=1e-14)
