"""Car traffic: trips on roads whose travel time grows with the flow (user equilibrium)."""

from typing import Any

import numpy as np
import pandas as pd

from iduedu import _rust
from iduedu.config import config
from iduedu.graph.routing import _prepare_graph
from iduedu.graph.trips import TripFlows, TripTable, grouped, warn_unserved
from iduedu.graph.urban_graph import UrbanGraph

#: Vehicles per hour on one lane by the OSM ``highway`` tag, as in the OpenStreetMap reader of MATSim.
LANE_CAPACITY = {
    "motorway": 2000.0,
    "motorway_link": 1500.0,
    "trunk": 2000.0,
    "trunk_link": 1500.0,
    "primary": 1500.0,
    "primary_link": 1500.0,
    "secondary": 800.0,
    "secondary_link": 800.0,
    "tertiary": 600.0,
    "tertiary_link": 600.0,
    "unclassified": 600.0,
    "residential": 600.0,
    "living_street": 300.0,
}
#: Lanes of one direction where OpenStreetMap has no ``lanes`` tag (other classes: 1).
DEFAULT_LANES = {"motorway": 2.0, "trunk": 2.0}


def add_road_capacity(
    urban_graph: UrbanGraph,
    lane_capacity: dict[str, float] | None = None,
    *,
    column: str = "capacity",
) -> UrbanGraph:
    """Add the capacity of roads, in vehicles per hour and direction, to the edges of a drive graph.

    The capacity is that of one lane for the class of the road times the number of lanes of one direction. On two-way
    roads the ``lanes`` tag counts both directions, so each gets half of them, at least one. Without the tag a
    motorway or trunk road gets two lanes in each direction and other roads one.

    Args:
        urban_graph: Graph with the ``highway`` column on its edges and, where known, ``lanes``.
        lane_capacity: Vehicles per hour on one lane by ``highway`` value, replacing or adding to the defaults: 2000
            on motorways and trunk roads, 1500 on their links and on primary roads, 800 on secondary, 600 on
            tertiary, unclassified and residential roads, 300 on living streets.
        column: Name of the new column.

    Returns:
        A copy of the graph with the column. Edges of other classes have no capacity (NaN), which
        :func:`assign_traffic` reads as never congested.

    Examples:
        >>> import iduedu
        >>> drive = iduedu.add_road_capacity(iduedu.get_drive_graph(osm_id=1114252), {"residential": 400})
        >>> drive.edges_gdf.groupby("highway")["capacity"].median().head(3)
        highway
        living_street     300.0
        motorway         8000.0
        primary          4500.0
        Name: capacity, dtype: float64
    """
    edges = urban_graph.edges_gdf
    if "highway" not in edges:
        raise ValueError("add_road_capacity needs the 'highway' column of the edges")
    per_lane = LANE_CAPACITY | (lane_capacity or {})
    if any(not np.isfinite(value) or value <= 0 for value in per_lane.values()):
        raise ValueError("lane_capacity must hold positive numbers")
    lanes = pd.to_numeric(edges["lanes"], errors="coerce") if "lanes" in edges else pd.Series(np.nan, edges.index)
    lanes = lanes.where(lanes > 0)
    lanes = lanes.where(~_both_ways(urban_graph), np.maximum(lanes / 2, 1.0))
    lanes = lanes.fillna(edges["highway"].map(DEFAULT_LANES)).astype(float).fillna(1.0)
    result = urban_graph.copy()
    result.edges_gdf[column] = edges["highway"].map(per_lane).astype(float) * lanes
    return result


def _both_ways(urban_graph):
    """Which edges can be travelled from ``v`` to ``u`` as well."""
    edges, column = urban_graph.edges_gdf, urban_graph.edge_direction_column
    if not urban_graph.is_directed:
        return np.ones(len(edges), dtype=bool)
    if column is None or column not in edges:
        return np.zeros(len(edges), dtype=bool)
    return ~edges[column].to_numpy(dtype=bool)


def _per_edge(edges, value, name):
    """One float per edge from a column name, a Series by edge label, an array or a number."""
    if isinstance(value, str):
        if value not in edges:
            raise ValueError(f"the edges have no column {value!r}")
        value = edges[value]
    if isinstance(value, pd.Series):
        value = value.reindex(edges.index)
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 0:
        return np.full(len(edges), float(value))
    if value.shape != (len(edges),):
        raise ValueError(f"{name} must hold one value per edge")
    return value


class _Roads:  # pylint: disable=too-many-instance-attributes
    """Directed roads of a graph with their volume-delay functions.

    Minutes on a road with the hourly flow ``x``: ``free * (1 + alpha * (x / capacity) ** beta)``. Roads between the
    same two nodes stay apart: every search takes the one that is quickest at the moment.
    """

    def __init__(self, urban_graph, capacity, alpha, beta):
        edges = urban_graph.edges_gdf
        index = urban_graph.nodes_gdf.index
        u, v = index.get_indexer(edges["u"]), index.get_indexer(edges["v"])
        rows, back = np.arange(len(edges)), np.flatnonzero(_both_ways(urban_graph) & (u != v))
        self.edge = np.concatenate([rows, back])
        self.backward = np.repeat([False, True], [len(rows), len(back)])
        tail, head = np.concatenate([u, v[back]]), np.concatenate([v, u[back]])
        order, first, offsets = grouped(tail, head)
        self.edge, self.backward = self.edge[order], self.backward[order]
        self.arc = np.repeat(np.arange(len(first)), np.diff(offsets))
        self.starts = offsets[:-1]
        self.heads = head[first].astype(np.int32)
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(tail[first], minlength=len(index)))]).astype(np.int32)
        self.free = edges["time_min"].to_numpy(dtype=np.float64)[self.edge]
        limit = capacity[self.edge]
        self.limit = np.where(np.isnan(limit), np.inf, limit)
        self.alpha, self.beta = alpha[self.edge], beta[self.edge]
        self.congested = np.isfinite(self.limit) & (self.free > 0) & (self.alpha > 0)

    def minutes(self, flow):
        """Travel times at the hourly flows."""
        ratio = np.divide(flow, self.limit, out=np.zeros_like(flow), where=self.congested)
        delay = np.multiply(self.alpha, ratio**self.beta, out=ratio, where=self.congested)
        return self.free * (1 + delay)

    def slope(self, flow):
        """Derivatives of the travel times."""
        ratio = np.divide(flow, self.limit, out=np.zeros_like(flow), where=self.congested)
        power = ratio[self.congested] ** (self.beta[self.congested] - 1)
        ratio[self.congested] = (
            self.free[self.congested]
            * self.alpha[self.congested]
            * self.beta[self.congested]
            * power
            / self.limit[self.congested]
        )
        return ratio

    def shortest(self, minutes, demand, max_workers):
        """Hourly flows when everybody takes the path that is quickest at ``minutes``, and the paths' costs."""
        cheapest = np.minimum.reduceat(minutes, self.starts)
        graph = _rust.CsrGraph(self.indptr, self.heads, cheapest.astype(np.float32))
        arcs, cost = graph.load_trips(*demand, np.zeros(len(demand[2]), dtype=np.uint32), 1, None, max_workers)
        chosen = np.flatnonzero(minutes == cheapest[self.arc])
        road = np.empty(len(cheapest), dtype=np.int64)
        road[self.arc[chosen[::-1]]] = chosen[::-1]
        flow = np.zeros(len(minutes))
        flow[road] = arcs[:, 0]
        return flow, cost.astype(np.float64)


def _best_step(roads, flow, direction):
    """How far to go from ``flow`` along ``direction``: where the travel times no longer pull back (0 to 1)."""
    low, high = 0.0, 1.0
    if roads.minutes(flow + direction) @ direction <= 0:
        return 1.0
    for _ in range(30):
        middle = (low + high) / 2
        if roads.minutes(flow + middle * direction) @ direction > 0:
            high = middle
        else:
            low = middle
    return low


def _biconjugate_weights(direction, last, offset, slope):
    """Solve the two conjugacy equations of Mitradjieva and Lindberg (2013, Eq. 9)."""
    weighted_last = slope * last
    square = weighted_last @ last
    if square == 0:
        return None
    # The last direction and the difference of the targets span the two previous directions.
    projection = (weighted_last @ offset) / square
    orthogonal = offset - projection * last
    weighted_orthogonal = slope * orthogonal
    denominator = weighted_orthogonal @ orthogonal
    if denominator == 0:
        return None
    mu = -(weighted_orthogonal @ direction) / denominator
    nu = -(weighted_last @ direction) / square - mu * (1 + projection)
    total = 1 + mu + nu
    if mu >= 0 and nu >= 0 and np.isfinite(total):
        return 1 / total, nu / total, mu / total
    return None


def _search_target(quickest, flow, minutes, slope, targets):
    """Choose a descent target, falling back from bi-conjugate to conjugate to plain Frank-Wolfe."""
    previous, older = targets
    if previous is None:
        return quickest
    last = previous - flow
    direction = quickest - flow
    if older is not None:
        weights = _biconjugate_weights(direction, last, older - previous, slope)
        if weights is not None:
            new, last_weight, older_weight = weights
            target = new * quickest + last_weight * previous + older_weight * older
            if minutes @ (target - flow) < 0:
                return target
    weighted = last * slope
    denominator = weighted @ (quickest - previous)
    if denominator != 0:
        mix = (weighted @ direction) / denominator
        if 0 < mix <= 0.99:
            target = mix * previous + (1 - mix) * quickest
            if minutes @ (target - flow) < 0:
                return target
    return quickest


def _equilibrium(roads, demand, max_iterations, gap, max_workers):
    """Bi-conjugate Frank-Wolfe: flows, minutes, row costs, iterations and relative gap."""
    flow, cost = roads.shortest(roads.free, demand, max_workers)
    targets = (None, None)
    for iteration in range(1, max_iterations + 1):
        minutes = roads.minutes(flow)
        quickest, cost = roads.shortest(minutes, demand, max_workers)
        spent = flow @ minutes
        reached = np.isfinite(cost)
        found = 1 - (demand[3][reached] @ cost[reached]) / spent if spent > 0 else 0.0
        if found <= gap or iteration == max_iterations:
            break
        target = _search_target(quickest, flow, minutes, roads.slope(flow), targets)
        step = _best_step(roads, flow, target - flow)
        flow = (1 - step) * flow + step * target
        targets = (target, targets[0]) if 0 < step < 1 else (None, None)
    return flow, minutes, cost, iteration, max(found, 0.0)


def assign_traffic(  # pylint: disable=too-many-locals
    urban_graph: UrbanGraph,
    trips: pd.DataFrame,
    *,
    capacity: Any = "capacity",
    period_min: float = 60.0,
    interval_min: float | None = None,
    alpha: Any = 0.15,
    beta: Any = 4.0,
    gap: float = 1e-4,
    max_iterations: int = 500,
    max_workers: int | None = None,
) -> TripFlows:
    """Load roads with car trips when travel times grow with the traffic, for every period of the day.

    The minutes on a road grow with its flow ``x`` (vehicles per hour) as ``time_min * (1 + alpha * (x / capacity)
    ** beta)`` (the BPR function), and drivers spread until nobody can save time on another route: the user
    equilibrium. Every period is solved on its own, as if its flow lasted all along: queues do not pass from one
    period to the next, and a trip counts in the period in which it leaves.

    Args:
        urban_graph: Drive graph with ``time_min``, the travel time on an empty road.
        trips: Table with ``origin``, ``destination``, ``trips`` (vehicle counts) and optionally
            ``departure``, as in :func:`assign_trips`. Without ``departure`` the trips are those of one period.
        capacity: Vehicles per hour in one direction of every edge: a column of ``edges_gdf`` (``"capacity"`` as
            written by :func:`add_road_capacity` by default), a Series by edge label or an array. Missing values
            mean a road that is never congested.
        period_min: Length in minutes of the periods; the flows of a period are divided by it to get hourly flows.
        interval_min: The trips of a row leave evenly during this many minutes after ``departure``; None (default)
            for ``period_min``.
        alpha: Delay at capacity: 0.15 is 15 % more time. One number, or a value for every edge given like
            ``capacity``.
        beta: How sharply the delay grows, at least 1; one number or a value for every edge.
        gap: Stop when the drivers would save at most this share of their time in all by changing routes.
        max_iterations: Stop after this many rounds in any case (with a warning).
        max_workers: Number of threads; ``None`` uses all cores.

    Returns:
        :class:`TripFlows` with flows in vehicles per period, ``time_uv``, ``time_vu`` and ``saturation`` (flow
        divided by capacity) of every edge in every period; ``cost`` of the trips is their time with the traffic.

    Examples:
        >>> import iduedu
        >>> import pandas as pd
        >>> drive = iduedu.add_road_capacity(iduedu.get_drive_graph(osm_id=1114252))
        >>> homes = drive.nearest_nodes(iduedu.load_example("buildings").nlargest(200, "resident_number"))
        >>> east = drive.nodes_gdf.geometry.x.idxmax()  # a node at the eastern end of the island
        >>> trips = pd.DataFrame({"origin": homes, "destination": east, "departure": "08:00", "trips": 3})
        >>> trips = trips[trips["origin"] != trips["destination"]]
        >>> traffic = iduedu.assign_traffic(drive, trips)
        >>> round(float(traffic.saturation["08:00"].max()), 2)  # flow divided by capacity on the busiest road
        1.0
        >>> round(float(traffic.trips["cost"].mean()), 1)  # minutes of a trip with the traffic
        2.3
    """
    _prepare_graph(urban_graph, weight="time_min", cutoff=None, reverse=False)
    edges = urban_graph.edges_gdf
    if isinstance(capacity, str) and capacity not in edges:
        raise ValueError(f"the edges have no column {capacity!r}; see add_road_capacity")
    capacity, alpha, beta = (
        _per_edge(edges, value, name) for value, name in ((capacity, "capacity"), (alpha, "alpha"), (beta, "beta"))
    )
    if (capacity <= 0).any():
        raise ValueError("capacity must be positive; close a road by removing its edge")
    if np.isnan(alpha).any() or np.isnan(beta).any() or np.isnan(gap):
        raise ValueError("alpha, beta and gap must be numbers")
    beta = np.where(alpha == 0, 1.0, beta)  # no delay whatever the power
    if (alpha < 0).any() or (beta < 1).any():
        raise ValueError("alpha must be non-negative and beta at least 1")
    if max_iterations < 1 or gap < 0:
        raise ValueError("max_iterations must be positive and gap non-negative")
    table = TripTable(urban_graph, trips, period_min, interval_min)
    roads = _Roads(urban_graph, capacity, alpha, beta)
    row, period, count, names = table.by_period()
    hours = table.period / 60
    size = len(edges)
    tables = {name: np.zeros((size, len(names))) for name in ("flow_uv", "flow_vu", "time_uv", "time_vu")}
    spent, served, rounds = np.zeros(len(table.count)), np.zeros(len(table.count)), []
    share = np.where(table.count[row] > 0, count / np.where(table.count[row] > 0, table.count[row], 1), 0.0)
    parts = np.bincount(row, minlength=len(table.count))
    share = np.where(table.count[row] > 0, share, 1 / parts[row])
    for number in range(len(names)):
        here = np.flatnonzero(period == number)
        order, _, offsets = grouped(table.origins[row[here]])
        here = here[order]
        demand = (
            np.ascontiguousarray(table.origins[row[here[offsets[:-1]]]], dtype=np.int32),
            offsets,
            np.ascontiguousarray(table.destinations[row[here]], dtype=np.int32),
            np.ascontiguousarray(count[here] / hours, dtype=np.float64),
        )
        flow, minutes, cost, iterations, left = _equilibrium(roads, demand, max_iterations, gap, max_workers)
        rounds.append((iterations, left))
        for part, way in (("uv", ~roads.backward), ("vu", roads.backward)):
            tables[f"flow_{part}"][roads.edge[way], number] = flow[way] * hours
            tables[f"time_{part}"][roads.edge[way], number] = minutes[way]
        reached = np.isfinite(cost)
        spent += np.bincount(row[here[reached]], share[here[reached]] * cost[reached], len(table.count))
        served += np.bincount(row[here[reached]], share[here[reached]], len(table.count))
    convergence = pd.DataFrame(rounds, columns=["iterations", "gap"], index=pd.Index(names, name="period"))
    late = convergence[convergence["gap"] > gap]
    if len(late):
        config.logger.warning(
            f"traffic did not settle in {max_iterations} iterations in the periods {list(late.index)}: "
            f"relative gap up to {late['gap'].max():.2g}; raise max_iterations or gap"
        )
    served = np.where(served > 1 - 1e-9, 1.0, served)
    warn_unserved(table.count, served)
    tables["time_vu"][~(_both_ways(urban_graph) & (edges["u"] != edges["v"]).to_numpy())] = np.nan
    limit = np.where(np.isnan(capacity), np.inf, capacity)[:, None] * hours
    busier = np.maximum(tables["flow_uv"], tables["flow_vu"])
    frames = {name: pd.DataFrame(values, index=edges.index, columns=names) for name, values in tables.items()}
    return TripFlows(
        flow=frames["flow_uv"] + frames["flow_vu"],
        trips=table.result(spent / np.where(served > 0, served, 1), served),
        period_min=table.period,
        saturation=pd.DataFrame(busier / limit, index=edges.index, columns=names),
        convergence=convergence,
        **frames,
    )


__all__ = ["add_road_capacity", "assign_traffic"]
