"""Loading a network with given trips: who goes where, and when.

A table of trips (``origin``, ``destination``, ``departure``, ``trips``) is put on the network. On a graph without a
timetable every trip takes the cheapest path; on a graph with one, trips follow the vehicles, so the loads are known
for every vehicle between every two stops. :func:`iduedu.assign_traffic` loads roads whose travel times grow with the
traffic. Where the trips come from (population, jobs, surveys) is outside this module.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from iduedu.config import config
from iduedu.graph.centrality import arcs_to_edges
from iduedu.graph.graph_inputs import _positions
from iduedu.graph.passengers import VehicleLoads
from iduedu.graph.routing import _prepare_graph, _turn_graph
from iduedu.graph.timetable_routing import parse_clock, transfer_minutes
from iduedu.graph.turns import check_spread, check_turns, felt_graphs
from iduedu.graph.urban_graph import UrbanGraph

#: Name of the only period of trips without departure times.
ALL_DAY = "all"


@dataclass
class TripFlows:  # pylint: disable=too-many-instance-attributes
    """Loads of a network by trips: the result of :func:`assign_trips` and :func:`assign_traffic`.

    Flows are tables indexed like ``edges_gdf`` with one column per period, named by its start (``"08:00"``; hours
    may exceed 23; ``"all"`` when the trips have no departure times).

    Attributes:
        flow: Trips on every edge in every period, both directions together.
        flow_uv: The part of ``flow`` going from ``u`` to ``v``.
        flow_vu: The part going from ``v`` to ``u``.
        trips: The rows of the input with ``cost`` (mean cost of the trips that arrive, in the units of the weight,
            with waiting), ``served`` (share of the trips that arrive) and, with a timetable, ``boardings`` (mean
            number of vehicles boarded).
        period_min: Length of a period in minutes.
        vehicles: With a timetable, one row per vehicle and pair of neighbouring stops: ``route_key``, ``mode``,
            ``pattern_id``, ``trip_id``, ``stop_position``, ``edge`` (label in ``edges_gdf``), ``departure_min``,
            ``arrival_min``, ``passengers`` on board, those who ``boarded`` at the first stop and, with
            ``vehicle_capacity``, ``places``.
        time_uv: After :func:`assign_traffic`, minutes along every edge from ``u`` to ``v`` with the traffic.
        time_vu: The same from ``v`` to ``u`` (missing where the edge is one-way).
        saturation: After :func:`assign_traffic`, flow divided by the capacity in the busier direction.
        convergence: After :func:`assign_traffic`, ``iterations`` and the relative ``gap`` of every period.

    Examples:
        >>> import iduedu
        >>> import pandas as pd
        >>> walk = iduedu.load_example("walk")
        >>> homes = iduedu.load_example("buildings").nlargest(2, "resident_number")
        >>> start, end = walk.nearest_nodes(homes)
        >>> hours = {"departure": ["08:00", "09:00"], "trips": [120, 40]}
        >>> trips = pd.DataFrame({"origin": start, "destination": end, **hours})
        >>> flows = iduedu.assign_trips(walk, trips, weight="length_meter")
        >>> flows.flow.max().to_dict()
        {'08:00': 120.0, '09:00': 40.0}
        >>> flows.trips[["departure", "trips", "cost", "served"]].round(0)
          departure  trips    cost  served
        0     08:00    120  1053.0     1.0
        1     09:00     40  1053.0     1.0
    """

    flow: pd.DataFrame
    flow_uv: pd.DataFrame
    flow_vu: pd.DataFrame
    trips: pd.DataFrame
    period_min: float
    vehicles: pd.DataFrame | None = None
    time_uv: pd.DataFrame | None = None
    time_vu: pd.DataFrame | None = None
    saturation: pd.DataFrame | None = None
    convergence: pd.DataFrame | None = field(default=None, repr=False)

    def route_loads(self, capacity: float | dict | None = None) -> pd.DataFrame:
        """How full the vehicles of every route are in every period.

        A route is as full as its busiest section: the pair of neighbouring stops with the most passengers in the
        period. The places offered there are those of the vehicles that pass it in the period.

        Args:
            capacity: Places in one vehicle: one number, or a dict by mode (``"bus"``) or ``route_key``, the route
                key taking priority. None (default) takes the ``vehicle_capacity`` of :func:`assign_trips`; without
                it ``places`` and ``load`` are left out.

        Returns:
            DataFrame indexed by ``route_key`` and ``period`` with ``mode``, ``boardings`` (passengers who got on
            in the period), ``vehicles`` (passing the busiest section), ``passengers`` on that section, its
            ``edge``, ``fullest_vehicle`` (most passengers in one vehicle on any section) and, with ``capacity``,
            ``places`` offered on the section and ``load`` = ``passengers / places`` (above 1: not everyone fits).

        Examples:
            >>> import iduedu
            >>> import pandas as pd
            >>> graph = iduedu.load_example("graph")
            >>> graph = iduedu.generate_timetable(graph, start_time="07:00", end_time="12:00", seed=1)
            >>> homes = graph.nearest_nodes(iduedu.load_example("buildings").nlargest(200, "resident_number"))
            >>> station = graph.nodes_gdf.index[graph.nodes_gdf["type"] == "subway_platform"][0]
            >>> trips = pd.DataFrame({"origin": homes, "destination": station, "departure": "08:00", "trips": 20})
            >>> riders = iduedu.assign_trips(graph, trips)
            >>> loads = riders.route_loads(capacity={"bus": 90, "trolleybus": 90, "tram": 170, "subway": 1200})
            >>> loads.nlargest(3, "load")[["mode", "vehicles", "places", "load"]].round(1)
                                       mode  vehicles  places  load
            route_key    period
            osm:r969277  08:00   trolleybus         3   270.0   1.5
            osm:r946405  08:00          bus         3   270.0   1.1
            osm:r6207340 08:00          bus         3   270.0   1.1
        """
        if self.vehicles is None:
            raise ValueError("route_loads needs trips assigned to a graph with a timetable")
        legs = self.vehicles
        legs = legs.assign(period=period_names(np.floor(legs["departure_min"] / self.period_min), self.period_min))
        by = ["route_key", "period"]
        sections = legs.groupby([*by, "edge"], sort=False).agg(
            mode=("mode", "first"), vehicles=("passengers", "size"), passengers=("passengers", "sum")
        )
        sections = sections.reset_index().sort_values([*by, "passengers"], kind="stable")
        result = sections.drop_duplicates(by, keep="last").set_index(by)
        whole = legs.groupby(by).agg(boardings=("boarded", "sum"), fullest_vehicle=("passengers", "max"))
        result = result.join(whole)[["mode", "boardings", "vehicles", "passengers", "edge", "fullest_vehicle"]]
        places = None
        if capacity is not None:
            places = vehicle_places(result.index.get_level_values("route_key"), result["mode"], capacity)
        elif "places" in legs:
            places = legs.groupby(by)["places"].first().reindex(result.index).to_numpy()
        if places is not None:
            result["places"] = places * result["vehicles"]
            result["load"] = result["passengers"] / result["places"]
        return result.sort_index()


def vehicle_places(route_keys, modes, capacity) -> np.ndarray:
    """Places in the vehicles of the routes (NaN: unknown), from a number or a dict by route key or mode."""
    if isinstance(capacity, dict):
        limits = pd.Series(capacity, dtype=float)
        places = pd.Series(np.asarray(route_keys)).map(limits)
        places = places.fillna(pd.Series(np.asarray(modes)).map(limits)).to_numpy(dtype=float)
    else:
        limits = pd.Series([capacity], dtype=float)
        places = np.full(len(route_keys), limits.iloc[0])
    if not (limits > 0).all():
        raise ValueError("the capacity of vehicles must be positive")
    return places


def period_names(periods, period_min: float) -> np.ndarray:
    """Start of every period (its number from midnight) as ``"HH:MM"``."""
    minutes = np.rint(np.asarray(periods, dtype=float) * period_min).astype(np.int64)
    found, where = np.unique(minutes, return_inverse=True)
    return np.array([f"{m // 60:02d}:{m % 60:02d}" for m in found], dtype=object)[where]


class TripTable:  # pylint: disable=too-many-instance-attributes
    """Checked rows of trips as positions of ``urban_graph``, with their departures in minutes."""

    def __init__(self, urban_graph, trips, period_min, interval_min):
        if not isinstance(trips, pd.DataFrame):
            raise TypeError(f"trips must be a DataFrame, got {type(trips).__name__}")
        missing = [name for name in ("origin", "destination", "trips") if name not in trips]
        if missing:
            raise ValueError(f"trips is missing columns: {missing}")
        self.table = trips
        self.origins = _positions(urban_graph, trips["origin"].to_numpy())
        self.destinations = _positions(urban_graph, trips["destination"].to_numpy())
        self.count = trips["trips"].to_numpy(dtype=np.float64)
        if not np.isfinite(self.count).all() or (self.count < 0).any():
            raise ValueError("trips must hold finite non-negative numbers in the column 'trips'")
        self.period = _positive(period_min, "period_min")
        self.interval = self.period if interval_min is None else float(interval_min)
        if not np.isfinite(self.interval) or self.interval < 0:
            raise ValueError(f"interval_min must be a non-negative number of minutes, got {interval_min!r}")
        self.departures = None
        if "departure" in trips:
            codes, values = pd.factorize(trips["departure"])
            if (codes < 0).any():
                raise ValueError("trips has missing departures")
            minutes = np.array([parse_clock(value, name="departure") for value in values], dtype=np.float64)
            self.departures = minutes[codes]

    def by_period(self):
        """Rows split by the periods in which they leave: ``(row, period number, trips)`` and the periods' names.

        The trips of a row leave evenly during ``interval`` minutes after its departure.
        """
        rows = np.arange(len(self.count))
        if self.departures is None:
            return rows, np.zeros(len(rows), dtype=np.int64), self.count, [ALL_DAY]
        if len(rows) == 0:
            return rows, np.zeros(0, dtype=np.int64), self.count, []
        start, end = self.departures, self.departures + self.interval
        first = np.floor(start / self.period).astype(np.int64)
        last = np.maximum(np.ceil(end / self.period).astype(np.int64) - 1, first)
        size = last - first + 1
        row = np.repeat(rows, size)
        number = first[row] + np.arange(len(row)) - np.repeat(np.cumsum(size) - size, size)
        if self.interval > 0:
            part = np.minimum(end[row], (number + 1) * self.period) - np.maximum(start[row], number * self.period)
            count = self.count[row] * part / self.interval
        else:
            count = self.count[row]
        low = first.min()
        return row, number - low, count, list(period_names(np.arange(low, last.max() + 1), self.period))

    def result(self, cost, served, **more):
        """The input rows with their costs."""
        return self.table.assign(cost=np.where(served > 0, cost, np.nan), served=served, **more)


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number of minutes, got {value}")
    return value


def _weight(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 1:
        raise ValueError(f"{name} must be a number not below 1, got {value}")
    return value


def grouped(*keys):
    """Order that puts equal keys together, the first row of every group and the groups' offsets."""
    order = np.lexsort(keys[::-1])
    size = len(order)
    new = np.zeros(size, dtype=bool)
    new[:1] = True
    for key in keys:
        new[1:] |= key[order][1:] != key[order][:-1]
    first = np.flatnonzero(new)
    return order, order[first], np.append(first, size).astype(np.int64)


def warn_unserved(count, served):
    """Tell how many trips did not reach their destination."""
    lost = float((count * (1 - served)).sum())
    if lost > 1e-9 * max(count.sum(), 1.0):
        config.logger.warning(
            f"{lost:.6g} of {count.sum():.6g} trips cannot reach their destination and are left out; "
            "see the column 'served' of the result's trips"
        )


def _edge_tables(urban_graph, weight, arcs, names):
    forward, backward = arcs_to_edges(urban_graph, weight, arcs)
    index = urban_graph.edges_gdf.index
    return tuple(pd.DataFrame(values, index=index, columns=names) for values in (forward + backward, forward, backward))


def _static_flows(urban_graph, table, options):
    weight, turns, spread = options["weight"], options["turns"], options["spread"]
    csr = _prepare_graph(urban_graph, weight=weight, cutoff=options["cutoff"], reverse=False)
    row, period, count, names = table.by_period()
    order, _, offsets = grouped(table.origins[row])
    row, period, count = row[order], period[order], count[order]
    graph = None if turns is None else _turn_graph(urban_graph, weight, turns)
    destinations = table.destinations[row] + (0 if graph is None else graph.homes)
    args = (
        np.ascontiguousarray(table.origins[row[offsets[:-1]]], dtype=np.int32),
        offsets,
        np.ascontiguousarray(destinations, dtype=np.int32),
        np.ascontiguousarray(count, dtype=np.float64),
        np.ascontiguousarray(period, dtype=np.uint32),
        max(len(names), 1),
        options["cutoff"],
        options["max_workers"],
    )
    arcs, cost, served, runs = 0.0, np.zeros(len(table.count)), np.zeros(len(table.count)), 0
    for searched in felt_graphs(urban_graph, weight, csr, graph, spread, options["seed"]):
        loads, found = searched.load_trips(*args)
        arcs, runs = arcs + loads, runs + 1
        # The rows of one input row differ only in the period: any of them gives its cost.
        found_of = np.empty(len(table.count))
        found_of[row] = found
        reached = np.isfinite(found_of)
        cost[reached] += found_of[reached]
        served += reached
    arcs = (arcs if graph is None else graph.on_arcs(arcs)) / runs
    flow, flow_uv, flow_vu = _edge_tables(urban_graph, weight, arcs[:, : len(names)], names)
    warn_unserved(table.count, served / runs)
    trips = table.result(cost / np.maximum(served, 1), served / runs)
    return TripFlows(flow, flow_uv, flow_vu, trips, table.period)


def _clock_flows(urban_graph, table, options):
    step, random = _positive(options["step_min"], "step_min"), np.random.default_rng(options["seed"])
    _, first, offsets = grouped(table.origins, table.departures)
    samples = max(int(np.ceil(table.interval / step - 1e-9)), 1)
    # The people of one origin and departure leave together: every such group has its own random shift.
    group = np.empty(len(table.count), dtype=np.int64)
    group[grouped(table.origins, table.departures)[0]] = np.repeat(np.arange(len(first)), np.diff(offsets))
    phase = random.random(len(first))[group] if table.interval > 0 else np.zeros(len(group))
    departures = table.departures[:, None] + (np.arange(samples) + phase[:, None]) * (table.interval / samples)
    # Vehicles run and people leave from the first period on; the last one also holds what happens later.
    low = int(np.floor(departures.min(initial=np.inf) / table.period)) if len(first) else 0
    last = max(float(urban_graph.timetable["arrival_min"].max()), departures.max(initial=0.0))
    names = period_names(np.arange(low, max(int(last // table.period), low) + 1), table.period)
    loads = VehicleLoads(urban_graph, table, departures, options)
    vehicles, places = loads.vehicles, None
    if options["vehicle_capacity"] is not None:
        places = vehicle_places(vehicles["route_key"], vehicles["mode"], options["vehicle_capacity"])
        vehicles["places"] = places
    found = loads.settle(
        places, options["crowding"], options["max_iterations"], (low * table.period, table.period, len(names))
    )
    riders, boarded, *_, (part, cost, boardings, arcs) = found
    used = np.flatnonzero(arcs.any(axis=0))
    used = slice(0, used[-1] + 1 if len(used) else 0)
    flow, flow_uv, flow_vu = _edge_tables(urban_graph, "time_min", arcs[:, used], names[used])
    part = part.reshape(-1, samples)
    arrived = np.maximum(part.sum(axis=1), 1e-12)
    served = np.minimum(part.mean(axis=1), 1.0)
    cost, boardings = (
        (np.where(part > 0, values.reshape(-1, samples), 0.0) * part).sum(axis=1) / arrived
        for values in (cost, boardings)
    )
    warn_unserved(table.count, served)
    trips = table.result(cost, served, boardings=np.where(served > 0, boardings, np.nan))
    vehicles.insert(vehicles.columns.get_loc("arrival_min") + 1, "passengers", riders)
    vehicles.insert(vehicles.columns.get_loc("passengers") + 1, "boarded", boarded)
    vehicles = vehicles.sort_values(["pattern_id", "trip_id", "stop_position"], ignore_index=True)
    return TripFlows(flow, flow_uv, flow_vu, trips, table.period, vehicles)


def assign_trips(  # pylint: disable=too-many-arguments
    urban_graph: UrbanGraph,
    trips: pd.DataFrame,
    *,
    weight: str = "time_min",
    period_min: float = 60.0,
    interval_min: float | None = None,
    cutoff: float | None = None,
    step_min: float = 10.0,
    max_walk_min: float = 30.0,
    min_transfer_min: float | None = None,
    transfer_penalty: float | None = None,
    wait_weight: float = 1.0,
    walk_weight: float = 1.0,
    route_tolerance: float | None = None,
    vehicle_capacity: float | dict | None = None,
    crowding: float | None = None,
    max_iterations: int = 25,
    turn_cost: float | None = None,
    turn_angle: float = 45.0,
    route_spread: float | None = None,
    route_samples: int = 20,
    seed: int | None = 0,
    max_workers: int | None = None,
) -> TripFlows:
    """Load a network with given trips and return the flows by time of day.

    ``trips`` is an origin-destination matrix in long form, one row per pair and departure time:

    ========== ============= =========== =======
    origin     destination   departure   trips
    ========== ============= =========== =======
    10         52            "08:00"     14.5
    10         77            "08:00"     3
    10         52            "09:00"     6
    ========== ============= =========== =======

    On a street graph without a timetable, each trip is assigned to the cheapest path and counted in its departure
    period. With a timetable and departure times, the default route includes walking, waiting, and boarding to
    reach the destination at the earliest time. The edge counts use the time each trip enters the edge, and
    :attr:`TripFlows.vehicles` reports passenger counts for each vehicle between successive stops.

    With a timetable people choose by how long a trip feels: ``wait_weight``, ``walk_weight``, ``transfer_penalty`` and
    ``crowding`` make a minute at a stop, a minute on foot, a transfer and a minute in a full vehicle longer than a
    minute in an empty one. By default, all minutes have equal weight. With
    ``route_tolerance`` people split over the ways that feel almost as short as the best one. Values that fit the
    published loads of the London rail network: ``transfer_penalty=5, wait_weight=1.5, walk_weight=2``.

    Without ``vehicle_capacity`` the vehicles take everybody who comes: loads above the capacity show where people
    want to go and places are missing. With it, those who do not fit wait for the next vehicle or go another way, and
    people avoid the vehicles they may not get into. The trips are then loaded again and again until the loads agree
    with the places; what is still above the capacity at the end is reported in the log.

    Args:
        urban_graph: Streets, or an intermodal graph with a timetable (from GTFS with ``service_date`` or from
            :func:`iduedu.generate_timetable`).
        trips: Table with the columns ``origin`` and ``destination`` (ids of graph nodes), ``trips`` (any
            non-negative number) and optionally ``departure`` (``"HH:MM"``, a time or minutes after midnight). More
            columns are kept in the result. Without ``departure`` the trips are not split by time.
        weight: Edge cost column, ``time_min`` (minutes, default), ``length_meter`` or a column of your own. A
            timetable needs ``time_min``.
        period_min: Length in minutes of the periods the flows are given for.
        interval_min: The trips of a row leave evenly during this many minutes after ``departure``; None (default)
            for ``period_min``, 0 for exactly at ``departure``.
        cutoff: Largest cost of a trip; costlier ones are not served. None for no limit. With a timetable, the limit of
            the felt minutes.
        step_min: With a timetable, departures within an interval are sampled this many minutes apart, every origin
            with its own random shift. Smaller steps spread people over the vehicles better and take longer.
        max_walk_min: With a timetable, the longest walk in minutes: to the first stop, between two vehicles, from the
            last stop, or the whole way.
        min_transfer_min: With a timetable, the least time for a transfer.
        transfer_penalty: With a timetable, how many minutes longer a trip may feel to save one transfer.
        wait_weight: With a timetable, how many minutes on board a minute of waiting feels like.
        walk_weight: The same for a minute on foot.
        route_tolerance: With a timetable, minutes by which a way may feel longer than the best one and still be taken
            by some people; the closer to the best one, the more people take it. None or 0 (default): the best way only.
        vehicle_capacity: Places in one vehicle: one number, or a dict by mode (``"bus"``) or ``route_key``, the
            route key taking priority; modes left out have no limit. None (default): no limit at all.
        crowding: With ``vehicle_capacity``, how many minutes in an empty vehicle a minute in a full one feels like;
            in between it grows with the load. None (default) for 1: crowds do not matter.
        max_iterations: With ``vehicle_capacity``, the most repetitions of the loading.
        turn_cost: Price of one turn, as in :func:`iduedu.assign_flows`. Not with a timetable.
        turn_angle: Smallest change of direction that counts as a turn, in degrees.
        route_spread: Spread the trips over several near-shortest routes, as in :func:`iduedu.assign_flows`. Not with
            a timetable.
        route_samples: Number of runs with ``route_spread``.
        seed: Seed of these runs and of the shifts of departures.
        max_workers: Number of threads; ``None`` uses all cores.

    Returns:
        :class:`TripFlows`. Trips that cannot reach their destination are left out of the flows; their share is in
        ``served`` of :attr:`TripFlows.trips`.

    Examples:
        >>> import iduedu
        >>> import pandas as pd
        >>> graph = iduedu.load_example("graph")
        >>> graph = iduedu.generate_timetable(graph, start_time="07:00", end_time="12:00", seed=1)
        >>> homes = graph.nearest_nodes(iduedu.load_example("buildings").nlargest(200, "resident_number"))
        >>> station = graph.nodes_gdf.index[graph.nodes_gdf["type"] == "subway_platform"][0]
        >>> trips = pd.DataFrame({"origin": homes, "destination": station, "departure": "08:00", "trips": 20})
        >>> places = {"bus": 90, "trolleybus": 90, "tram": 170, "subway": 1200}
        >>> riders = iduedu.assign_trips(graph, trips, transfer_penalty=5, vehicle_capacity=places)
        >>> round(riders.trips["cost"].mean())  # minutes per trip, with the penalties
        17
        >>> round(float(riders.flow["08:00"].max()))  # people on the busiest section between 8 and 9
        2720
    """
    _prepare_graph(urban_graph, weight=weight, cutoff=cutoff, reverse=False)
    table = TripTable(urban_graph, trips, period_min, interval_min)
    clock = getattr(urban_graph, "timetable", None) is not None and table.departures is not None
    options = {
        "weight": weight,
        "cutoff": None if cutoff is None else float(cutoff),
        "turns": check_turns(turn_cost, turn_angle, clock),
        "spread": check_spread(route_spread, route_samples, clock),
        "seed": seed,
        "max_workers": max_workers,
        "step_min": step_min,
        "max_walk_min": _positive(max_walk_min, "max_walk_min"),
        "min_transfer_min": transfer_minutes(min_transfer_min),
        "transfer_penalty": transfer_minutes(transfer_penalty, "transfer_penalty"),
        "wait_weight": _weight(wait_weight, "wait_weight"),
        "walk_weight": _weight(walk_weight, "walk_weight"),
        "route_tolerance": transfer_minutes(route_tolerance, "route_tolerance"),
        "vehicle_capacity": vehicle_capacity,
        "crowding": 1.0 if crowding is None else _weight(crowding, "crowding"),
        "max_iterations": max_iterations,
    }
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError(f"max_iterations must be a positive integer, got {max_iterations!r}")
    if crowding is not None and vehicle_capacity is None:
        raise ValueError("crowding needs vehicle_capacity")
    if not clock:
        chosen = (min_transfer_min, transfer_penalty, route_tolerance, vehicle_capacity)
        if any(value is not None for value in chosen) or (wait_weight, walk_weight) != (1.0, 1.0):
            raise ValueError(
                "min_transfer_min, transfer_penalty, wait_weight, walk_weight, route_tolerance and vehicle_capacity "
                "need a graph with a timetable and trips with the column 'departure'"
            )
        return _static_flows(urban_graph, table, options)
    if weight != "time_min":
        raise ValueError(f"trips along a timetable use weight='time_min', got {weight!r}")
    return _clock_flows(urban_graph, table, options)


__all__ = ["TripFlows", "assign_trips"]
