"""Point-to-point routes: one shortest path, alternative routes and the k shortest paths."""

from typing import Any, Literal

import numpy as np
import pandas as pd

from iduedu.graph.routing import (
    ALT_LANDMARKS,
    PairMethod,
    _check_pair_method,
    _csr_graph,
    _cutoff_float,
    _node_coordinates,
    _node_ids,
    _pair_route,
    _positions,
    _prepare_graph,
    _resolve_cutoff,
    _search_graph,
    _turn_graph,
    _validate_options,
)
from iduedu.graph.timetable_routing import WindowStat, require_clock
from iduedu.graph.turns import check_turns
from iduedu.graph.urban_graph import UrbanGraph


def _point_clock(
    graph, *, weight, cutoff, departure_time, arrival_time, max_transfers, min_transfer_min, stat, method=None
):
    if stat is not None or isinstance(departure_time, tuple) or isinstance(arrival_time, tuple):
        raise ValueError("point-to-point routing does not support time windows or stat")
    if not require_clock(departure_time, arrival_time, max_transfers, min_transfer_min):
        return None
    if method == "bidirectional":
        raise ValueError("method='bidirectional' cannot follow a timetable; use 'dijkstra' or 'astar'")
    return _search_graph(
        graph,
        weight=weight,
        cutoff=cutoff,
        reverse=arrival_time is not None,
        departure_time=departure_time,
        arrival_time=arrival_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
    )


def _path_positions(graph, source_node, target_node, *, backward):
    source, target = _positions(graph, [source_node, target_node])
    return (int(target), int(source)) if backward else (int(source), int(target))


def _ranked_paths(graph, costs, flat, offsets, *, source_node, target_node, weight, backward, overlaps=None):
    ids = _node_ids(graph)
    step = -1 if backward else 1
    paths = [ids[flat[start:end][::step]].tolist() for start, end in zip(offsets[:-1], offsets[1:])]
    data = {"dist": costs.astype(np.float64)}
    if overlaps is not None:
        data["overlap"] = overlaps.astype(np.float64)
    data["path"] = pd.Series(paths, dtype=object)
    result = pd.DataFrame(data, index=pd.RangeIndex(len(paths), name="rank"))
    result.attrs.update({"source_node": source_node, "target_node": target_node, "weight": weight})
    return result


def shortest_path(
    urban_graph: UrbanGraph,
    source_node: Any,
    target_node: Any,
    *,
    weight: Literal["length_meter", "time_min"] = "time_min",
    cutoff: float | None = None,
    method: PairMethod | Literal["auto"] = "auto",
    departure_time: Any = None,
    arrival_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    stat: WindowStat | None = None,
    turn_cost: float | None = None,
    turn_angle: float = 45.0,
) -> tuple[float, list[Any]]:
    """Return the cost and the node route of one shortest path from source_node to target_node.

    Args:
        urban_graph: Urban graph to search.
        source_node: Graph id of the start node.
        target_node: Graph id of the end node.
        weight: Edge cost column: time_min (minutes) or length_meter (metres).
        cutoff: Inclusive maximum cost, or None for no limit.
        method: ``auto`` picks bidirectional for static costs and Dijkstra for a timetable.
            ``bidirectional`` searches from both ends with static costs and
            stops where they meet. ``astar`` searches from the start towards the
            straight-line direction of the end; it needs point geometries of the
            nodes. ``alt`` is A* with an estimate from the costs to and from a few
            landmark nodes; their tables are built on the first call and kept
            with the graph, so it pays off for many queries on one graph.
            ``dijkstra`` is a one-sided search that stops at the end. All return a
            shortest path; they differ in speed only, and a tie between paths of
            equal cost may be resolved differently.
            With a timetable, A* uses minimum run times and ALT builds its landmark
            tables with the same travel times and zero boarding costs.
        departure_time: Earliest departure on the timetable, in minutes after midnight or HH:MM[:SS].
        arrival_time: Latest arrival on the timetable, instead of departure_time.
        max_transfers: Maximum transfers after the first boarding.
        min_transfer_min: Minimum time in minutes before each boarding after the first.
        stat: Reserved for window statistics. Point-to-point searches take a single time.
        turn_cost: Price of one turn in the units of ``weight``: 30 with ``length_meter`` makes a turn as unwelcome
            as 30 more metres. Turns at nodes and bends inside an edge count alike, bends within 15 m, as at
            a crossing, count as one; costs and ``cutoff`` include them. None (default) makes turns free. Not with a timetable, ``astar`` or ``alt``.
        turn_angle: Smallest change of direction that counts as a turn, in degrees.

    Returns:
        ``(cost, path)``: the cost in the units of ``weight`` and the node ids from
        source_node to target_node, or ``(inf, [])`` when the end is not reached
        within cutoff.

    Examples:
        >>> import iduedu
        >>> import geopandas as gpd
        >>> graph = iduedu.load_example("graph")
        >>> stations = gpd.GeoSeries(gpd.points_from_xy([30.2345, 30.2783], [59.9486, 59.9427]), crs=4326)
        >>> start, end = graph.nearest_nodes(stations.to_frame("geometry"))
        >>> minutes, path = iduedu.shortest_path(graph, start, end)
        >>> round(minutes, 1)
        15.2
        >>> graph.path_to_edges(path).groupby("type")["time_min"].sum().round(1)
        type
        alighting          0.0
        boarding           3.3
        subway             3.1
        subway_entrance    4.6
        subway_exit        3.9
        subway_station     0.0
        walk               0.4
        Name: time_min, dtype: float64
    """
    if method != "auto":
        _check_pair_method(method)
    cutoff = _resolve_cutoff(cutoff)
    clock = _point_clock(
        urban_graph,
        weight=weight,
        cutoff=cutoff,
        departure_time=departure_time,
        arrival_time=arrival_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        stat=stat,
        method=method,
    )
    turns = check_turns(turn_cost, turn_angle, clock is not None)
    if turns is not None and method not in ("auto", "bidirectional"):
        raise ValueError(f"turn_cost needs method='auto' or 'bidirectional', got {method!r}")
    if clock is None:
        method = "bidirectional" if method == "auto" else method
        return _pair_route(
            urban_graph, source_node, target_node, weight=weight, cutoff=cutoff, method=method, turns=turns
        )
    backward = arrival_time is not None
    source, target = _path_positions(urban_graph, source_node, target_node, backward=backward)
    cost, route = clock.shortest_pair(
        source,
        target,
        _cutoff_float(cutoff),
        coordinates=_node_coordinates(urban_graph) if method == "astar" else None,
        landmarks=ALT_LANDMARKS if method == "alt" else 0,
    )
    if backward:
        route.reverse()
    return cost, _node_ids(urban_graph)[route].tolist()


def k_shortest_paths(
    urban_graph: UrbanGraph,
    source_node: Any,
    target_node: Any,
    k: int,
    *,
    weight: Literal["length_meter", "time_min"] = "time_min",
    cutoff: float | None = None,
    max_workers: int | None = None,
    departure_time: Any = None,
    arrival_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    stat: WindowStat | None = None,
) -> pd.DataFrame:
    """Return up to k shortest loopless paths from source_node to target_node (Yen's algorithm).

    Every next path leaves an earlier one at some node and takes the shortest way
    on from there that repeats no node of the shared part and no way taken
    before. The paths are often small variations of one another (another
    sidewalk, the other side of a square); for routes along other streets use
    :func:`alternative_paths`.

    With a timetable, each detour starts with the time and boarding state reached
    along the shared part. The clock options are the same as for :func:`shortest_path`.

    Args:
        urban_graph: Urban graph to search.
        source_node: Graph id of the start node.
        target_node: Graph id of the end node.
        k: Maximum number of paths, at least 1.
        weight: Edge cost column: time_min (minutes) or length_meter (metres).
        cutoff: Inclusive maximum cost of a path, or None for no limit.
        max_workers: Worker threads for the searches of each step (default: one per CPU).

    Returns:
        DataFrame indexed by ``rank`` (0 is the shortest path) with columns
        ``dist`` (cost in the units of ``weight``) and ``path`` (node ids from
        source_node to target_node), cheapest first. It has fewer than k rows when
        there are fewer loopless paths within cutoff, and none when the end is
        not reached.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
        >>> start, end = walk.nearest_nodes(homes)
        >>> routes = iduedu.k_shortest_paths(walk, start, end, k=3, weight="length_meter")
        >>> routes["dist"].round(1).tolist()
        [1053.2, 1053.7, 1067.9]
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be int, got {type(k).__name__}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    _validate_options("distances", "eager", max_workers)
    cutoff = _resolve_cutoff(cutoff)
    clock = _point_clock(
        urban_graph,
        weight=weight,
        cutoff=cutoff,
        departure_time=departure_time,
        arrival_time=arrival_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        stat=stat,
    )
    backward = arrival_time is not None
    if clock is None:
        matrix = _prepare_graph(urban_graph, weight=weight, cutoff=cutoff, reverse=False)
        source, target = _path_positions(urban_graph, source_node, target_node, backward=backward)
        found = matrix.k_shortest(
            _csr_graph(urban_graph, reverse=True), source, target, int(k), _cutoff_float(cutoff), max_workers
        )
    else:
        source, target = _path_positions(urban_graph, source_node, target_node, backward=backward)
        found = clock.k_shortest(source, target, int(k), _cutoff_float(cutoff), max_workers)
    return _ranked_paths(
        urban_graph, *found, source_node=source_node, target_node=target_node, weight=weight, backward=backward
    )


def alternative_paths(
    urban_graph: UrbanGraph,
    source_node: Any,
    target_node: Any,
    k: int = 3,
    *,
    weight: Literal["length_meter", "time_min"] = "time_min",
    penalty: float = 1.5,
    max_overlap: float = 0.7,
    max_cost_ratio: float = 1.4,
    cutoff: float | None = None,
    departure_time: Any = None,
    arrival_time: Any = None,
    max_transfers: int | None = None,
    min_transfer_min: float | None = None,
    stat: WindowStat | None = None,
    turn_cost: float | None = None,
    turn_angle: float = 45.0,
) -> pd.DataFrame:
    """Return up to k distinct routes from source_node to target_node by the penalty method.

    The shortest route comes first. Then the costs of the edges it uses are
    multiplied by ``penalty`` in both directions and the search runs again, so
    the next route leaves those streets wherever a detour exists; every route
    found is penalized in turn. A route is kept when its real cost is at most
    ``max_cost_ratio`` times the shortest one and at most ``max_overlap`` of
    that cost runs on the streets of a route kept earlier. Unlike
    :func:`k_shortest_paths`, whose routes on a street graph often differ by a
    sidewalk, the routes differ by whole streets. Streets are graph edges: on a
    walk graph the sidewalk on the other side of an avenue is another street.

    With a timetable, each penalty delays the arrival along a static or scheduled
    travel arc. Scheduled arcs use their minimum run time to size the penalty
    and measure overlap. Returned costs use the original timetable. The clock
    options are the same as for :func:`shortest_path`.

    Args:
        urban_graph: Urban graph to search.
        source_node: Graph id of the start node.
        target_node: Graph id of the end node.
        k: Maximum number of routes, at least 1. At most ``4 * k`` searches run.
        weight: Edge cost column: time_min (minutes) or length_meter (metres).
        penalty: Factor applied to the edges of every route found, above 1.
        max_overlap: Largest share of a route's cost on the streets of an
            earlier route, from 0 (nothing shared) to 1 (no limit).
        max_cost_ratio: Largest cost of a route relative to the shortest one, at least 1.
        cutoff: Inclusive maximum cost of a route, or None for no limit.
        turn_cost: Price of one turn in the units of ``weight``: 30 with ``length_meter`` makes a turn as unwelcome
            as 30 more metres. Turns at nodes and bends inside an edge count alike, bends within 15 m, as at
            a crossing, count as one; costs and ``cutoff`` include them. None (default) makes turns free. Not with a timetable.
        turn_angle: Smallest change of direction that counts as a turn, in degrees.

    Returns:
        DataFrame indexed by ``rank`` (0 is the shortest route, then by cost)
        with columns ``dist`` (real cost in the units of ``weight``), ``overlap``
        (the largest share of it on the streets of another route of the table)
        and ``path`` (node ids from source_node to target_node). It has fewer
        than k rows when no more routes meet the limits, and none when the end
        is not reached.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
        >>> start, end = walk.nearest_nodes(homes)
        >>> routes = iduedu.alternative_paths(walk, start, end, k=3, weight="length_meter")
        >>> routes["dist"].round(0).astype(int).tolist()
        [1053, 1236, 1368]
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be int, got {type(k).__name__}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if np.isnan(penalty) or penalty <= 1:
        raise ValueError(f"penalty must be > 1, got {penalty}")
    if np.isnan(max_overlap) or max_overlap < 0 or max_overlap > 1:
        raise ValueError(f"max_overlap must be between 0 and 1, got {max_overlap}")
    if np.isnan(max_cost_ratio) or max_cost_ratio < 1:
        raise ValueError(f"max_cost_ratio must be >= 1, got {max_cost_ratio}")
    cutoff = _resolve_cutoff(cutoff)
    clock = _point_clock(
        urban_graph,
        weight=weight,
        cutoff=cutoff,
        departure_time=departure_time,
        arrival_time=arrival_time,
        max_transfers=max_transfers,
        min_transfer_min=min_transfer_min,
        stat=stat,
    )
    turns = check_turns(turn_cost, turn_angle, clock is not None)
    backward = arrival_time is not None
    if clock is None:
        matrix = _prepare_graph(urban_graph, weight=weight, cutoff=cutoff, reverse=False)
        source, target = _path_positions(urban_graph, source_node, target_node, backward=backward)
        if turns is None:
            with_turns, reverse = None, _csr_graph(urban_graph, reverse=True)
        else:
            with_turns = _turn_graph(urban_graph, weight, turns)
            matrix, reverse, target = with_turns.csr, with_turns.reverse, target + with_turns.homes
        costs, overlaps, flat, offsets = matrix.alternatives(
            reverse,
            source,
            target,
            int(k),
            float(penalty),
            float(max_overlap),
            float(max_cost_ratio),
            _cutoff_float(cutoff),
        )
        if with_turns is not None:
            flat, offsets = with_turns.routes(flat, offsets)
    else:
        source, target = _path_positions(urban_graph, source_node, target_node, backward=backward)
        costs, overlaps, flat, offsets = clock.alternatives(
            source, target, int(k), float(penalty), float(max_overlap), float(max_cost_ratio), _cutoff_float(cutoff)
        )
    return _ranked_paths(
        urban_graph,
        costs,
        flat,
        offsets,
        source_node=source_node,
        target_node=target_node,
        weight=weight,
        backward=backward,
        overlaps=overlaps,
    )
