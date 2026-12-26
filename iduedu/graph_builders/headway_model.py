"""Estimate OSM route headways using route and neighbourhood features that are less sensitive to graph clipping."""

import json
import re
from collections import defaultdict
from functools import cache
from importlib.resources import files

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_CELL_M = 100.0
_NIGHT = re.compile(r"night|nacht|nuit|noct|notte|natt|nocne|ночн|nachtbus|\bn\d", re.I)
_EXPRESS = re.compile(r"express|expres|xpress|экспресс|rapid|schnell|\bx\d|\d+x\b|\be\d", re.I)
_SCHOOL = re.compile(r"school|schul|scol|escolar|школ|skole|skol", re.I)
_ENDS = ["x0", "y0", "x1", "y1"]


@cache
def load_models() -> dict:
    """Load the exported model parameters from the installed package."""
    return json.loads(files("iduedu.constants").joinpath("headway_models.json").read_text(encoding="utf-8"))


def _buckets(points: np.ndarray, width: float) -> dict:
    buckets = defaultdict(list)
    for index, cell in enumerate(np.floor(points / width).astype(np.int64)):
        buckets[tuple(cell)].append(index)
    return buckets


def _neighbours(points: np.ndarray, queries: np.ndarray, radius: float) -> list[np.ndarray]:
    """Indices within radius, in query order. Only the surrounding grid buckets can contain a match."""
    buckets = _buckets(points, radius)
    neighbours = [np.empty(0, dtype=int)] * len(queries)
    for (x, y), rows in _buckets(queries, radius).items():
        ids = [i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for i in buckets.get((x + dx, y + dy), ())]
        if not ids:
            continue
        indices = np.asarray(ids)
        # Bound the temporary distance matrix even for many coincident stops.
        chunk = max(1, 250_000 // len(indices))
        for start in range(0, len(rows), chunk):
            batch = rows[start : start + chunk]
            delta = queries[batch, None, :] - points[indices]
            inside = np.sum(delta**2, axis=2) <= radius**2
            for row, mask in zip(batch, inside):
                neighbours[row] = indices[mask]
    return neighbours


def _local_counts(cells: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return np.fromiter(map(len, _neighbours(cells, xy, 1000.0)), dtype=int, count=len(xy))


def _route_rows(travel: pd.DataFrame, routes: pd.DataFrame, xy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, stops = [], []
    for key, group in travel.groupby("route_key", sort=False, observed=True):
        route = routes.loc[key]
        stop_ids = pd.unique(np.r_[group["u"].to_numpy(), group["v"].to_numpy()])
        coords = xy.reindex(stop_ids)
        # Match endpoint selection in the training table, including disconnected routes and closed rings.
        tails, heads = set(group["u"]), set(group["v"])
        start = next(iter(tails - heads), group["u"].iloc[0])
        end = next(iter(heads - tails), group["v"].iloc[-1])
        ref = route["ref"]
        line = key if ref is pd.NA else str(ref or key)
        stops.append(coords.assign(route_key=key, line=line, mode=route["mode"]))
        endpoints = coords.loc[[start, end]].to_numpy().ravel()
        rows.append((key, len(stop_ids), float(group["length_meter"].sum()), *endpoints))
    frame = pd.DataFrame(rows, columns=["route_key", "n_stops", "length_m", *_ENDS]).set_index("route_key")
    return frame.join(routes), pd.concat(stops, ignore_index=True) if stops else pd.DataFrame()


def _mode_stop_features(stops: pd.DataFrame, ends: pd.DataFrame) -> pd.DataFrame:
    stops = stops.loc[np.isfinite(stops[["x", "y"]]).all(axis=1)]
    xy = stops[["x", "y"]].to_numpy()
    grid = np.unique(np.floor(xy / _CELL_M).astype(np.int64), axis=0)
    cells = (grid + 0.5) * _CELL_M
    lines = stops["line"].to_numpy()
    other_lines = [len(set(lines[near]) - {line}) for line, near in zip(lines, _neighbours(xy, xy, 50.0))]
    local = _local_counts(cells, xy)
    by_route = stops.assign(
        others=other_lines,
        unique=np.asarray(other_lines) == 0,
        local=local,
        sparse=local < 10,
    ).groupby("route_key")
    out = by_route.agg(
        lines_at_stops=("others", "median"),
        unique_share=("unique", "mean"),
        local_cells_1km=("local", "median"),
        sparse_share=("sparse", "mean"),
    )
    terminals = ends.reindex(out.index).to_numpy().reshape(-1, 2)
    valid = np.isfinite(terminals).all(axis=1)
    terminal_counts = np.full(len(terminals), np.nan)
    terminal_counts[valid] = _local_counts(cells, terminals[valid])
    out["terminal_local"] = terminal_counts.reshape(-1, 2).min(axis=1)
    return out


def _midpoints(frame: pd.DataFrame) -> np.ndarray:
    return (frame[["x0", "y0"]].to_numpy() + frame[["x1", "y1"]].to_numpy()) / 2


def _route_neighbourhood(frame: pd.DataFrame, radii: dict[str, float]) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index, columns=list(radii), dtype=float)
    midpoints = _midpoints(frame)
    valid = np.isfinite(midpoints).all(axis=1)
    for indices in frame.groupby("mode").indices.values():
        indices = indices[valid[indices]]
        if not indices.size:
            continue
        points = midpoints[indices]
        tree = cKDTree(points)
        for column, radius in radii.items():
            counts = tree.query_ball_point(points, r=radius, return_length=True)
            out.iloc[indices, out.columns.get_loc(column)] = np.log1p(counts)
    return out


def _number_features(frame: pd.DataFrame, radius: float) -> pd.DataFrame:
    refs = frame["ref"].astype(object).fillna("").astype(str).str.extract(r"(\d+)", expand=False)
    numbers = np.array([int(ref) if isinstance(ref, str) else np.nan for ref in refs], dtype=object)
    midpoints = _midpoints(frame)
    valid = refs.notna().to_numpy() & np.isfinite(midpoints).all(axis=1)
    ranks = np.full(len(frame), np.nan)
    for indices in frame.groupby("mode").indices.values():
        indices = indices[valid[indices]]
        if len(indices) < 2:
            continue
        points = midpoints[indices]
        for index, nearby in zip(indices, cKDTree(points).query_ball_point(points, r=radius)):
            if len(nearby) > 1:
                local = numbers[indices[nearby]]
                smaller = np.count_nonzero(local < numbers[index])
                tied = np.count_nonzero(local == numbers[index]) - 1
                ranks[index] = (smaller + 0.5 * tied) / (len(nearby) - 1)
    return pd.DataFrame({"ln_number": np.log1p(numbers.astype(float)), "num_rank10": ranks}, index=frame.index)


def _tag_features(routes: pd.DataFrame) -> pd.DataFrame:
    # through object: a column without a single value is float, and pandas 4 refuses to fill it with text
    tags = routes[["ref", "name", "service"]].astype(object).fillna("").astype(str)
    ref = tags["ref"].str.strip()
    name = tags["name"]
    text = tags["ref"] + " " + name
    service = tags["service"].str.lower()
    mode = routes["mode"]
    digits = ref.str.count(r"\d")
    key = ref.str.lower().str.replace(r"\s+", "", regex=True)
    variants = key.groupby([mode, key]).transform("size").where(key.ne(""), 1)
    return pd.DataFrame(
        {
            "digits": ref.str.fullmatch(r"\d+"),
            "n_digits": digits.clip(upper=4),
            "letter_prefix": ref.str.match(r"^[^\W\d_]+") & digits.gt(0),
            "has_colour": routes["colour"].notna(),
            "operator_known": routes["operator"].notna(),
            "ln_variants": np.log(variants),
            "night": text.str.contains(_NIGHT),
            "express": text.str.contains(_EXPRESS),
            "school": text.str.contains(_SCHOOL),
            "ref_letter_suffix": ref.str.match(r"^\d+\s*[^\W\d_]+$"),
            "long_service": service.str.contains("long_distance|high_speed|international|night"),
        },
        index=routes.index,
    )


def _model_columns(frame: pd.DataFrame) -> pd.DataFrame:
    spacing = frame["length_m"] / (frame["n_stops"] - 1).clip(lower=1)
    chord = np.hypot(frame["x0"] - frame["x1"], frame["y0"] - frame["y1"])
    return (
        frame[["unique_share", "sparse_share"]]
        .assign(
            ln_local=np.log1p(frame["local_cells_1km"]),
            ln_spacing=np.log(spacing.clip(lower=50)),
            ln_length=np.log(frame["length_m"].clip(lower=200)),
            ln_stops=np.log(frame["n_stops"].clip(lower=2)),
            ln_lines_at_stops=np.log1p(frame["lines_at_stops"]),
            ln_terminal_local=np.log1p(frame["terminal_local"]),
            loop=chord.lt(200),
            straightness=(chord / frame["length_m"].clip(lower=1)).clip(upper=1).where(chord.ge(200)),
        )
        .join(_tag_features(frame))
    )


def route_features(graph) -> pd.DataFrame:
    """Return the bundled model's inputs by route key in model order, before filling missing values."""
    models = load_models()
    columns = models["features"]
    edges, routes, nodes = graph.edges_gdf, graph.routes, graph.nodes_gdf
    if routes is None or not {"route_key", "type"}.issubset(edges.columns):
        return pd.DataFrame(columns=columns, dtype=float)
    tags = routes.reindex(columns=["mode", "ref", "name", "operator", "colour", "service", "shelter_share"])
    travel = edges.loc[edges["type"].eq(edges["route_key"].map(tags["mode"])), ["route_key", "u", "v", "length_meter"]]
    xy = pd.DataFrame({"x": nodes.geometry.x, "y": nodes.geometry.y})
    frame, stops = _route_rows(travel, tags, xy)
    if frame.empty:
        return pd.DataFrame(columns=columns, dtype=float)
    spatial = pd.concat([_mode_stop_features(part, frame[_ENDS]) for _, part in stops.groupby("mode")])
    neighbourhood = _route_neighbourhood(frame, models["neighbourhood_m"])
    features = _model_columns(frame.join(spatial)).join(
        [neighbourhood, _number_features(frame, models["number_rank_m"])]
    )
    return features.assign(shelter_share=frame["shelter_share"])[columns].astype(float)


def predict_ln(entry: dict, features: pd.DataFrame) -> np.ndarray:
    """Evaluate the exported trees or linear coefficients, before clipping log minutes."""
    values = features[entry["columns"]].to_numpy(dtype=float)
    if entry["kind"] == "linear":
        return entry["intercept"] + values @ np.asarray(entry["coef"])
    rows = np.arange(len(values))
    total = np.full(len(values), entry["baseline"])
    for tree in entry["trees"]:
        feature, threshold, missing_left, left, right, is_leaf, value = map(np.asarray, tree)
        node = np.zeros(len(values), dtype=int)
        active = ~is_leaf[node].astype(bool)
        while active.any():
            inputs = values[rows, feature[node]]
            go_left = np.where(np.isnan(inputs), missing_left[node], inputs <= threshold[node])
            node = np.where(active, np.where(go_left, left[node], right[node]), node)
            active = ~is_leaf[node].astype(bool)
        total += value[node]
    return total


def predict_headways(graph) -> pd.Series:
    """Model estimates in minutes for routes with an available model and features."""
    models = load_models()
    if graph.routes is None or not graph.routes["mode"].isin(models["modes"]).any():
        return pd.Series(dtype=float)
    features = route_features(graph).fillna(models["fill"]).fillna(0.0)
    features = features.loc[features.index.map(lambda key: isinstance(key, str) and key.startswith("osm:r"))]
    modes = graph.routes["mode"].reindex(features.index)
    predictions = pd.Series(dtype=float)
    for mode, entry in models["modes"].items():
        current = features.loc[modes.eq(mode)]
        if not current.empty:
            predictions = pd.concat(
                [predictions, pd.Series(np.exp(np.clip(predict_ln(entry, current), *entry["clip_ln"])), current.index)]
            )
    return predictions
