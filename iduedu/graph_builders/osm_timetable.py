"""Generate trips from the static run times of OSM public-transport routes."""

from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import time
from functools import cache
from itertools import count

import numpy as np
import pandas as pd

from iduedu import config
from iduedu.constants.transport_specs import DEFAULT_REGISTRY_W_TRAIN, TransportRegistry
from iduedu.graph.timetable import concat_timetables
from iduedu.graph.timetable_routing import TRAVEL_EXCLUDED_TYPES, parse_clock
from iduedu.graph.urban_graph import UrbanGraph
from iduedu.graph_builders.headway_model import predict_headways

logger = config.logger


def _parse_interval(interval) -> float | None:
    """Read the first OSM interval value, if it is a number of minutes or a clock duration."""
    if not pd.api.types.is_scalar(interval) or pd.isna(interval):
        return None
    value = str(interval).split(";", 1)[0].strip()
    try:
        minutes = parse_clock(value, name="interval") if ":" in value else float(value)
    except ValueError:
        return None
    return minutes if np.isfinite(minutes) and minutes > 0 else None


def _headway(
    route_key: str,
    route: pd.Series,
    override: float | dict | None,
    registry: TransportRegistry,
    model: Callable[[], pd.Series] | None = None,
) -> tuple[float, str]:
    mode = route["mode"]
    overrides = override if isinstance(override, dict) else {route_key: override}
    if override is not None and (route_key in overrides or mode in overrides):
        value, source = overrides.get(route_key, overrides.get(mode)), "override"
    else:
        interval = _parse_interval(route.get("interval"))
        if interval is not None:
            return interval, "interval"
        estimate = model().get(route_key) if model is not None else None
        if estimate is not None and np.isfinite(estimate) and estimate > 0:
            return float(estimate), "model"
        value, source = 2 * registry.get(mode).avg_wait_time_min, "registry"
    try:
        headway = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Headway for {route_key} must be positive and finite, got {value!r}") from exc
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(headway) or headway <= 0:
        raise ValueError(f"Headway for {route_key} must be positive and finite, got {value!r}")
    return headway, source


def _chains(travel: pd.DataFrame) -> list[list[int]]:
    """Partition edge positions into maximal non-branching chains and closed rings."""
    outgoing = defaultdict(list)
    heads = travel["v"].to_dict()
    incoming = Counter(heads.values())
    for edge, tail in travel["u"].items():
        outgoing[tail].append(edge)
    used = set()

    def follow(edge: int) -> list[int]:
        chain = []
        while edge not in used:
            chain.append(edge)
            used.add(edge)
            head = heads[edge]
            if incoming[head] != 1 or len(outgoing.get(head, ())) != 1:
                break
            edge = outgoing[head][0]
        return chain

    tails = sorted(outgoing)
    chains = []
    for tail in tails:
        if incoming[tail] != 1 or len(outgoing[tail]) != 1:
            chains.extend(follow(edge) for edge in outgoing[tail])
    # The only unused edges form rings. OSM stop-member ranks are discarded by the parser.
    for tail in tails:
        chains.extend(follow(edge) for edge in outgoing[tail] if edge not in used)
    return chains


def _pattern_trips(pattern: int, run_times: np.ndarray, first: float, end: float, headway: float) -> pd.DataFrame:
    offsets = np.r_[0.0, np.cumsum(run_times)]
    count_to_end = max(0, int(np.ceil((end - first) / headway)) + 1)
    departures = first + np.arange(count_to_end) * headway
    departures = departures[departures <= end]
    times = (departures[:, None] + offsets).ravel()
    return pd.DataFrame(
        {
            "pattern_id": pattern,
            "trip_id": np.repeat([f"osm:{pattern}:{trip}" for trip in range(len(departures))], len(offsets)),
            "stop_position": np.tile(np.arange(len(offsets)), len(departures)),
            "arrival_min": times,
            "departure_min": times,
        }
    )


def _annotate_route(edges, route_edges, chains, pattern_ids):
    """Set pattern and stop positions, preferring a departing leg for a shared boarding node."""
    boarding, alighting = {}, {}
    pattern_col, position_col, base_col = edges.columns.get_indexer(
        ["pattern_id", "stop_position", "timetable_base_min"]
    )
    for pattern, chain in zip(pattern_ids, chains):
        edges.iloc[chain, pattern_col] = pattern
        edges.iloc[chain, position_col] = np.arange(len(chain))
        edges.iloc[chain, base_col] = edges.iloc[chain]["time_min"].to_numpy()
        for position, (tail, head) in enumerate(route_edges.loc[chain, ["u", "v"]].itertuples(index=False, name=None)):
            boarding.setdefault(tail, (pattern, position))
            alighting.setdefault(head, (pattern, position + 1))

    links = route_edges.loc[route_edges["type"].isin(TRAVEL_EXCLUDED_TYPES), ["u", "v", "type"]]
    for edge, tail, head, kind in links.itertuples():
        if kind == "boarding":
            stop = boarding.get(head, alighting.get(head))
        else:
            stop = alighting.get(tail, boarding.get(tail))
        if stop is not None:
            edges.iloc[edge, [pattern_col, position_col]] = stop


def generate_timetable(
    graph: UrbanGraph,
    *,
    start_time: str | time | float = "05:00",
    end_time: str | time | float = "24:00",
    headway_min: float | dict | None = None,
    headway_model: bool = True,
    registry: TransportRegistry | None = None,
    seed: int | None = None,
) -> UrbanGraph:
    """Generate one service day of trips for the OSM routes of a public-transport or intermodal graph.

    Every route runs at a fixed headway. Its first departure falls at a random moment within the first headway
    after ``start_time``, and later stops follow by the ``time_min`` of the travel edges, which already include
    the dwell at the stops. A route whose travel edges do not form one chain (gaps, branches) gets one pattern
    per chain, each with its own phase. A closed ring starts at its smallest node id. Routes that already have
    a pattern, such as GTFS routes, keep their trips.

    The headway model uses OSM route and stop features and was trained on routes with GTFS headways. On held-out
    cities, the typical multiplicative error by mode was about 1.3–1.7× for the model and 1.4–2.2× for the registry
    constant.

    Args:
        graph: Graph with OSM routes (``route_key`` ``osm:r<id>`` on its edges and in ``graph.routes``).
        start_time: Start of service: ``"HH:MM[:SS]"``, a ``datetime.time`` or minutes after midnight.
        end_time: No trip leaves its first stop later than this; may pass 24:00. Trips may end after it.
        headway_min: Minutes between departures. Supply one number for all routes or a dict keyed by
            ``route_key`` or mode, with the route key taking priority. Without an override, the first
            available source is a positive finite OSM ``interval`` tag, then the headway model, then twice
            the average wait of the mode in ``registry``.
        headway_model: Estimate missing intervals for bus, trolleybus, train, tram and subway by default.
            Set to ``False`` to fall back directly from the OSM tag to the registry.
        registry: Transport specifications; ``DEFAULT_REGISTRY_W_TRAIN`` by default.
        seed: Seed of the phases; the same seed gives the same trips.

    Returns:
        A copy of the graph with ``timetable`` and, on the edges of the new patterns, ``pattern_id``,
        ``stop_position`` and ``timetable_base_min``. Newly scheduled routes in ``routes`` record ``headway_min``
        and ``headway_source`` (``"override"``, ``"interval"``, ``"model"`` or ``"registry"``).

    Raises:
        ValueError: If a time or a headway is invalid, or ``end_time`` is before ``start_time``.

    Examples:
        >>> import iduedu
        >>> trams = iduedu.get_public_transport_graph(osm_id=1114252, transport_types="tram")
        >>> scheduled = iduedu.generate_timetable(
        ...     trams, start_time="07:00", end_time="09:00", headway_min=10, seed=1
        ... )
        >>> scheduled.routes["headway_min"].dropna().unique().tolist()
        [10.0]
    """
    start = parse_clock(start_time, name="start_time")
    end = parse_clock(end_time, name="end_time")
    if end < start:
        raise ValueError("end_time must be at or after start_time")
    result = graph.copy()
    edges, routes = result.edges_gdf, result.routes
    if routes is None or "route_key" not in edges or "type" not in edges:
        return result

    osm_keys = pd.Index([key for key in routes.index if isinstance(key, str) and key.startswith("osm:r")])
    occupied = set()
    if "pattern_id" in edges:
        patterned = edges["pattern_id"].notna()
        osm_keys = osm_keys.difference(edges.loc[patterned, "route_key"])
        occupied.update(pd.to_numeric(edges.loc[patterned, "pattern_id"], errors="coerce").dropna())
    if result.timetable is not None:
        occupied.update(result.timetable["pattern_id"])
    if osm_keys.empty:
        return result

    @cache
    def model_headways() -> pd.Series:
        return predict_headways(graph)

    registry = DEFAULT_REGISTRY_W_TRAIN if registry is None else registry
    rng = np.random.default_rng(seed)
    available_ids = (pattern for pattern in count() if pattern not in occupied)
    rows = np.flatnonzero(edges["route_key"].isin(osm_keys).to_numpy())
    osm_edges = edges.iloc[rows][["route_key", "type", "u", "v", "time_min"]].set_axis(rows)
    for column in ("pattern_id", "stop_position", "timetable_base_min"):
        if column not in edges:
            edges[column] = np.nan

    tables, headways = [], {}
    without_travel, split = 0, 0
    for route_key, group in osm_edges.groupby("route_key", sort=True):
        route = routes.loc[route_key]
        travel = group.loc[group["type"].eq(route["mode"])]
        chains = _chains(travel)
        # Both are common on a clipped graph: a route with only one stop inside the territory keeps its boarding
        # edges and no travel edge, and a route leaving and re-entering it keeps separate pieces.
        if len(chains) != 1:
            logger.debug("OSM route {} has {} travel edges split into {} patterns", route_key, len(travel), len(chains))
            without_travel += not chains
            split += len(chains) > 1
        if not chains:
            continue
        headway, source = _headway(route_key, route, headway_min, registry, model_headways if headway_model else None)
        headways[route_key] = (headway, source)
        pattern_ids = [next(available_ids) for _ in chains]
        _annotate_route(edges, group, chains, pattern_ids)
        for pattern, chain in zip(pattern_ids, chains):
            first = start + rng.uniform(0, headway)
            run_times = travel.loc[chain, "time_min"].to_numpy(dtype=float)
            tables.append(_pattern_trips(pattern, run_times, first, end, headway))
    if without_travel or split:
        logger.info(
            "Timetable: {} OSM routes have no travel edges in the graph and get no trips, {} are split into "
            "several patterns (a clipped or broken route); per-route details at DEBUG",
            without_travel,
            split,
        )
    result.timetable = concat_timetables(result.timetable, *tables)
    if headways:
        selected = pd.DataFrame.from_dict(headways, orient="index", columns=["headway_min", "headway_source"])
        for column in selected:
            routes[column] = selected[column].combine_first(routes[column]) if column in routes else selected[column]
    return result
