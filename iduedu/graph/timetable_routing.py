"""Searches that leave at a given time on a graph with a timetable.

``UrbanGraph.timetable`` lists the trips of the public-transport patterns of the graph. A search with a
departure time reads it instead of the static weights of two kinds of edges:

* a travel edge (route-stop node to the next route-stop node of a pattern) is taken by the first trip that
  leaves at the time the search reaches it, or later, and costs the time until that trip arrives;
* a boarding edge waits for the next departure from its route-stop node and counts one boarding, so the
  route-stop node is reached when the trip leaves (on the reversed graph of arrive-by searches it costs nothing:
  the wait is part of the travel edge there).

Every other edge keeps its ``time_min``. Trips after a scenario edit of a travel edge are shifted by the
change of its ``time_min`` against ``timetable_base_min`` (the value it had when the timetable was built), at
that segment and every later stop of the pattern.

The compiled timetable is cached with the adjacency matrix, so it is rebuilt when the matrix or the
timetable table changes.

Searches with a boarding limit or a positive transfer time can settle multiple labels at a node.
When paths are requested, Rust follows the parent labels to return flat routes and offsets aligned
with the settled target nodes. Lazy results retain these arrays and create Python paths on demand.
"""

from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, time
from numbers import Real
from typing import Any, Literal

import numpy as np
import pandas as pd

from iduedu import _rust

#: Boarding arcs of the reversed graph (free) and of the forward graph (wait for the next departure).
BOARDING_KIND = -2
BOARDING_WAIT_KIND = -3
TRAVEL_EXCLUDED_TYPES = ("boarding", "alighting")
#: The mirrored clock of arrive-by searches starts at least this far after midnight (two service days).
MIN_HORIZON_MIN = 2880.0
WindowStat = Literal["mean", "median", "min", "max"] | Real


class _WindowRun:  # pylint: disable=too-few-public-methods
    """The window whose options are being iterated and the window searches already run for it."""

    __slots__ = ("name", "times", "results")

    def __init__(self, name: str, times: np.ndarray):
        self.name = name
        self.times = times
        self.results: dict = {}


_ACTIVE_WINDOW: ContextVar["_WindowRun | None"] = ContextVar("iduedu_clock_window", default=None)


def parse_clock(value: Any, *, name: str = "departure_time") -> float:
    """Minutes after midnight of the service day from ``"HH:MM"``, ``"HH:MM:SS"``, a time or minutes.

    Hours may exceed 23 (GTFS times after midnight belong to the same service day).
    """
    if isinstance(value, datetime):
        value = value.time()
    if isinstance(value, time):
        return value.hour * 60 + value.minute + value.second / 60 + value.microsecond / 60e6
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        minutes = float(value)
    elif isinstance(value, str):
        parts = value.strip().split(":")
        if len(parts) not in (2, 3) or not all(part.strip().isdigit() for part in parts):
            raise ValueError(f"{name} must look like 'HH:MM' or 'HH:MM:SS', got {value!r}")
        hours, minutes_part = int(parts[0]), int(parts[1])
        seconds = int(parts[2]) if len(parts) == 3 else 0
        if minutes_part > 59 or seconds > 59:
            raise ValueError(f"{name} must look like 'HH:MM' or 'HH:MM:SS', got {value!r}")
        minutes = hours * 60 + minutes_part + seconds / 60
    else:
        raise TypeError(f"{name} must be a time, 'HH:MM[:SS]' or minutes after midnight, got {type(value).__name__}")
    if not np.isfinite(minutes) or minutes < 0:
        raise ValueError(f"{name} must be a non-negative number of minutes after midnight, got {value!r}")
    return minutes


def parse_window(value: Any, name: str) -> np.ndarray | None:
    """Read a half-open service-day window, or return None for a single time."""
    if not isinstance(value, tuple):
        return None
    if len(value) not in (2, 3):
        raise ValueError(f"{name} window must be (start, end) or (start, end, step)")
    try:
        start = parse_clock(value[0], name=f"{name} window start")
        end = parse_clock(value[1], name=f"{name} window end")
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    if end <= start:
        raise ValueError(f"{name} window end must be after start")
    step = value[2] if len(value) == 3 else 1.0
    if isinstance(step, bool) or not isinstance(step, Real) or not np.isfinite(float(step)) or step <= 0:
        raise ValueError(f"{name} window step must be a positive number of minutes")
    times = start + np.arange(0, end - start, float(step))
    return times[times < end]


@dataclass(frozen=True)
class ClockWindow:
    """The clock argument to vary, its sampled times and their statistic."""

    name: str
    times: np.ndarray
    stat: Literal["mean", "min", "max"] | float

    def options(self):
        """Replace the window argument with one scalar time for each search.

        While the options are being iterated, the plain timetable searches of the window (no ``max_transfers``,
        no ``min_transfer_min``) run once for all its times, the first time one of them is asked for, and every
        later time takes its own result (see :class:`WindowClockSearch`).
        """
        token = _ACTIVE_WINDOW.set(_WindowRun(self.name, self.times))
        try:
            for time_min in self.times:
                yield {self.name: time_min}
        finally:
            try:
                _ACTIVE_WINDOW.reset(token)
            except ValueError:  # closed from another context; the run ends with that context
                pass

    def reduce(self, samples) -> np.ndarray:
        """Reduce aligned numeric samples, treating positive infinity as the largest value."""
        values = np.stack(list(samples))
        if self.stat == "mean":
            return np.mean(values, axis=0, dtype=np.float64)
        if self.stat == "min":
            return np.min(values, axis=0)
        if self.stat == "max":
            return np.max(values, axis=0)

        rank = (len(values) - 1) * (self.stat / 100)
        lo, hi = int(rank), int(np.ceil(rank))
        ordered = np.partition(values, (lo, hi), axis=0)
        if lo == hi:
            return ordered[lo]
        lower, upper = ordered[lo].astype(float), ordered[hi].astype(float)
        with np.errstate(invalid="ignore"):
            interpolated = lower + (rank - lo) * (upper - lower)
        return np.where(np.isposinf(upper), np.inf, interpolated)


def clock_window(departure_time, arrival_time, stat, *, output="distances") -> ClockWindow | None:
    """Validate the optional window and its statistic, leaving scalar clocks to parse_clock."""
    if not isinstance(departure_time, tuple) and not isinstance(arrival_time, tuple):
        if stat is not None:
            raise ValueError("stat needs a departure_time or arrival_time window")
        return None
    if departure_time is not None and arrival_time is not None:
        raise ValueError("pass departure_time or arrival_time, not both")
    if output != "distances":
        raise ValueError("time windows need output='distances'")
    if stat is None:
        stat = "mean"
    if isinstance(stat, str) and stat in ("mean", "min", "max", "median"):
        stat = 50.0 if stat == "median" else stat
    elif isinstance(stat, Real) and not isinstance(stat, bool) and 0 <= stat <= 100:
        stat = float(stat)
    else:
        raise ValueError("stat must be 'mean', 'median', 'min', 'max', or a percentile between 0 and 100")
    name, value = ("departure_time", departure_time) if arrival_time is None else ("arrival_time", arrival_time)
    return ClockWindow(name, parse_window(value, name), stat)


def reduce_clock(search, *args, clock, window, **kwargs):
    """Run an aligned analysis for one clock or reduce its per-time results over a window."""
    if window is None:
        return search(*args, clock=clock, **kwargs)
    return window.reduce(search(*args, clock=clock | times, **kwargs) for times in window.options())


def max_boardings(max_transfers: int | None) -> int | None:
    """Boardings allowed by ``max_transfers`` (None: no limit)."""
    if max_transfers is None:
        return None
    if isinstance(max_transfers, bool) or not isinstance(max_transfers, (int, np.integer)) or max_transfers < 0:
        raise ValueError(f"max_transfers must be a non-negative integer or None, got {max_transfers!r}")
    return int(max_transfers) + 1


def require_clock(departure_time, arrival_time, max_transfers, min_transfer_min) -> bool:
    """Whether a timetable time is set, if required by the transfer options."""
    if departure_time is not None or arrival_time is not None:
        return True
    if max_transfers is not None:
        raise ValueError("max_transfers needs departure_time or arrival_time")
    if min_transfer_min is not None:
        raise ValueError("min_transfer_min needs departure_time or arrival_time")
    return False


def transfer_minutes(value: float | None, name: str = "min_transfer_min") -> float:
    """Validate the transfer buffer and normalize its default to zero."""
    if value is None:
        return 0.0
    if isinstance(value, Real) and not isinstance(value, bool) and 0 <= value < np.inf:
        return float(value)
    raise ValueError(f"{name} must be a non-negative number of minutes, got {value!r}")


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame:
        return frame[name]
    return pd.Series(np.nan, index=frame.index)


def _travel_edges(graph, edges: pd.DataFrame, patterns: np.ndarray) -> pd.DataFrame:
    """Scheduled travel edges: positions, pattern, stop positions and the shift of edits.

    A travel edge is scheduled when its pattern has trips, or when it has ``timetable_base_min`` (it belonged
    to a timetable, so a pattern without trips in it does not run).
    """
    pattern = pd.to_numeric(_column(edges, "pattern_id"), errors="coerce")
    position = pd.to_numeric(_column(edges, "stop_position"), errors="coerce")
    kind = _column(edges, "type").astype(object)
    scheduled = pattern.isin(patterns) | pd.to_numeric(_column(edges, "timetable_base_min"), errors="coerce").notna()
    mask = pattern.notna() & position.notna() & ~kind.isin(TRAVEL_EXCLUDED_TYPES) & scheduled
    travel = edges.loc[mask.to_numpy()]
    nodes = graph.nodes_gdf
    next_position = (
        pd.to_numeric(nodes["stop_position"], errors="coerce").reindex(travel["v"]).to_numpy()
        if "stop_position" in nodes
        else np.full(len(travel), np.nan)
    )
    current = position[mask].to_numpy(dtype=np.float64)
    next_position = np.where(np.isnan(next_position), current + 1, next_position)
    base = pd.to_numeric(_column(travel, "timetable_base_min"), errors="coerce").to_numpy(dtype=np.float64)
    delta = travel["time_min"].to_numpy(dtype=np.float64) - base
    frame = pd.DataFrame(
        {
            "edge": np.flatnonzero(mask.to_numpy()),
            "pattern_id": pattern[mask].to_numpy(dtype=np.int64),
            "stop_position": current.astype(np.int64),
            "next_position": next_position.astype(np.int64),
            "delta": np.where(np.isnan(delta), 0.0, delta),
        }
    ).sort_values(["pattern_id", "stop_position"], kind="stable")
    # Shift of every departure at a stop: the edits of the segments before it on the same pattern.
    frame["shift"] = frame.groupby("pattern_id", sort=False)["delta"].cumsum() - frame["delta"]
    return frame


def timetable_legs(graph) -> tuple[pd.DataFrame, np.ndarray]:
    """Trips between neighbouring stops as the kernels keep them, and the edge row of every segment.

    A segment collects the trips of one arc; its legs are sorted by departure. ``departure`` and ``arrival`` are
    float32 minutes with the edits of travel times applied, ``edge`` is a row of ``edges_gdf``.
    """
    timetable, edges, nodes_index = graph.timetable, graph.edges_gdf, graph.nodes_gdf.index
    travel = _travel_edges(graph, edges, timetable["pattern_id"].unique())
    trips = timetable.sort_values(["pattern_id", "trip_id", "stop_position"], kind="stable")
    following = trips.groupby(["pattern_id", "trip_id"], sort=False)[["stop_position", "arrival_min"]].shift(-1)
    legs = pd.DataFrame(
        {
            "pattern_id": trips["pattern_id"].to_numpy(),
            "trip_id": trips["trip_id"].to_numpy(),
            "stop_position": trips["stop_position"].to_numpy(),
            "next_position": following["stop_position"].to_numpy(),
            "departure": trips["departure_min"].to_numpy(dtype=np.float64),
            "arrival": following["arrival_min"].to_numpy(dtype=np.float64),
        }
    ).dropna(subset=["next_position"])
    legs["next_position"] = legs["next_position"].astype(np.int64)
    # One segment per arc: travel edges between the same two nodes (a route passing twice, parallel edges)
    # share the trips of all of them, as the static matrix keeps the cheapest of parallel edges.
    travel_u = nodes_index.get_indexer(edges["u"].to_numpy()[travel["edge"].to_numpy()])
    travel_v = nodes_index.get_indexer(edges["v"].to_numpy()[travel["edge"].to_numpy()])
    first_of_arc, segment_of = np.unique(
        travel_u.astype(np.int64) * len(nodes_index) + travel_v, return_inverse=True, return_index=True
    )[1:]
    legs = legs.merge(
        travel.assign(segment=segment_of),
        on=["pattern_id", "stop_position", "next_position"],
        how="inner",
    )
    departures = legs["departure"].to_numpy() + legs["shift"].to_numpy()
    arrivals = np.maximum(legs["arrival"].to_numpy() + legs["shift"].to_numpy() + legs["delta"].to_numpy(), departures)
    legs["departure"], legs["arrival"] = departures.astype(np.float32), arrivals.astype(np.float32)
    order = np.lexsort((legs["arrival"], legs["departure"], legs["segment"]))
    return legs.iloc[order].reset_index(drop=True), travel["edge"].to_numpy()[first_of_arc]


def compile_timetable(graph, csr_graph, *, backward: bool = False) -> tuple["_rust.TimetableGraph", float]:
    """Bind ``graph.timetable`` to the arcs of ``csr_graph`` (the adjacency matrix of ``graph``).

    With ``backward``, ``csr_graph`` is the transposed matrix and the clock runs backwards: a time ``t`` becomes
    ``horizon - t``, so the latest trip arriving by ``t`` is the first trip leaving after ``horizon - t`` and the
    forward kernel answers arrive-by questions. Returns the compiled graph and ``horizon``.
    """
    timetable = getattr(graph, "timetable", None)
    if timetable is None or len(timetable) == 0:
        raise ValueError(
            "the graph has no timetable; build it from GTFS with a single service day "
            "(get_gtfs_public_transport_graph(..., service_date=...))"
        )
    if not graph.is_directed:
        raise ValueError("searches with a timetable need a directed graph")
    return bind_legs(graph, csr_graph, *timetable_legs(graph), backward=backward)


def bind_legs(graph, csr_graph, legs, segment_edges, *, backward: bool = False):
    """The kernel's graph for :func:`timetable_legs` or a part of its rows (see :func:`compile_timetable`)."""
    edges = graph.edges_gdf
    nodes_index = graph.nodes_gdf.index
    patterns = graph.timetable["pattern_id"].unique()
    counts = np.bincount(legs["segment"].to_numpy(), minlength=len(segment_edges))
    seg_off = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    departures = legs["departure"].to_numpy(dtype=np.float64)
    arrivals = legs["arrival"].to_numpy(dtype=np.float64)
    horizon = float(max(arrivals.max(initial=0.0), MIN_HORIZON_MIN) + MIN_HORIZON_MIN / 2)
    if backward:
        departures, arrivals = horizon - arrivals, horizon - departures

    kind = _column(edges, "type").astype(object)
    pattern = pd.to_numeric(_column(edges, "pattern_id"), errors="coerce")
    boarding = np.flatnonzero((kind.eq("boarding") & pattern.isin(patterns)).to_numpy())
    special = np.concatenate([segment_edges, boarding]).astype(np.int64)
    edge_kind = np.concatenate(
        [
            np.arange(len(segment_edges), dtype=np.int32),
            np.full(len(boarding), BOARDING_KIND if backward else BOARDING_WAIT_KIND, dtype=np.int32),
        ]
    )
    u = nodes_index.get_indexer(edges["u"].to_numpy()[special]).astype(np.int32)
    v = nodes_index.get_indexer(edges["v"].to_numpy()[special]).astype(np.int32)
    if backward:
        u, v = v, u
    compiled = _rust.TimetableGraph(
        csr_graph,
        np.ascontiguousarray(u),
        np.ascontiguousarray(v),
        np.ascontiguousarray(edge_kind),
        np.ascontiguousarray(seg_off),
        np.ascontiguousarray(departures, dtype=np.float32),
        np.ascontiguousarray(arrivals, dtype=np.float32),
    )
    return compiled, horizon


class ClockSearch:
    """A compiled timetable with a fixed start on its clock, searched like a ``CsrGraph``.

    ``departure`` is the kernel time: the departure itself, or ``horizon - arrival`` for a backward graph.
    """

    __slots__ = ("graph", "departure", "max_boardings", "min_transfer_min")

    def __init__(self, graph: "_rust.TimetableGraph", departure: float, boardings: int | None, min_transfer_min: float):
        self.graph = graph
        self.departure = float(departure)
        self.max_boardings = boardings
        self.min_transfer_min = min_transfer_min

    def shortest_pair(self, source, target, cutoff, *, coordinates=None, landmarks=0):
        """One clock search, optionally guided by coordinates or landmarks."""
        return self.graph.shortest_pair(
            source,
            target,
            cutoff,
            self.departure,
            self.max_boardings,
            min_transfer_min=self.min_transfer_min,
            coordinates=coordinates,
            landmarks=landmarks,
        )

    def k_shortest(self, source, target, k, cutoff, n_threads=None):
        """Up to k loopless clock routes."""
        return self.graph.k_shortest(
            source,
            target,
            k,
            cutoff,
            self.departure,
            self.max_boardings,
            n_threads,
            min_transfer_min=self.min_transfer_min,
        )

    def alternatives(self, source, target, k, penalty, max_overlap, max_cost_ratio, cutoff):
        """Distinct clock routes by the penalty method."""
        return self.graph.alternatives(
            source,
            target,
            k,
            penalty,
            max_overlap,
            max_cost_ratio,
            cutoff,
            self.departure,
            self.max_boardings,
            min_transfer_min=self.min_transfer_min,
        )

    def search(self, sources, targets, cutoff, store_predecessors):
        """One search from all ``sources`` at once."""
        return self.graph.search(
            sources,
            targets,
            cutoff,
            store_predecessors,
            self.departure,
            self.max_boardings,
            min_transfer_min=self.min_transfer_min,
        )

    def search_many(self, sources, targets, starts, ends, cutoff, store_predecessors, n_threads=None):
        """One search per source, in parallel."""
        return self.graph.search_many(
            sources,
            targets,
            starts,
            ends,
            cutoff,
            store_predecessors,
            self.departure,
            self.max_boardings,
            n_threads,
            min_transfer_min=self.min_transfer_min,
        )

    def aggregate(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, sources, indptr, cols, data, n_cols, cutoffs, decay, betas, skip_source, n_threads=None
    ):
        """``CsrGraph.aggregate`` with every search leaving at ``departure``."""
        return self.graph.aggregate(
            sources,
            indptr,
            cols,
            data,
            n_cols,
            cutoffs,
            decay,
            betas,
            skip_source,
            self.departure,
            self.max_boardings,
            n_threads,
            min_transfer_min=self.min_transfer_min,
        )

    def aggregate_scatter(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, sources, indptr, cols, data, n_cols, slots, n_slots, cutoffs, decay, betas, n_threads=None
    ):
        """``CsrGraph.aggregate_scatter`` with every search leaving at ``departure``."""
        return self.graph.aggregate_scatter(
            sources,
            indptr,
            cols,
            data,
            n_cols,
            slots,
            n_slots,
            cutoffs,
            decay,
            betas,
            self.departure,
            self.max_boardings,
            n_threads,
            min_transfer_min=self.min_transfer_min,
        )

    def nearest(self, sources, counts, k, cutoff, n_threads=None):
        """``CsrGraph.nearest`` with every search leaving at ``departure``."""
        return self.graph.nearest(
            sources,
            counts,
            k,
            cutoff,
            self.departure,
            self.max_boardings,
            n_threads,
            min_transfer_min=self.min_transfer_min,
        )

    def betweenness(self, sources, cutoffs, weights=None, edges=False, n_threads=None):
        """``CsrGraph.betweenness`` along earliest-arrival routes leaving at ``departure``."""
        return self.graph.betweenness(
            sources,
            cutoffs,
            weights,
            edges,
            n_threads,
            self.departure,
            self.max_boardings,
            min_transfer_min=self.min_transfer_min,
        )

    def assign_flows(self, *args, **options):
        """``CsrGraph.assign_flows`` along earliest-arrival forests leaving at ``departure``."""
        return self.graph.assign_flows(
            *args,
            **options,
            departure=self.departure,
            max_boardings=self.max_boardings,
            min_transfer_min=self.min_transfer_min,
        )


def _key(*parts) -> tuple:
    """Hashable key of search arguments (arrays by content)."""
    return tuple(part.tobytes() if isinstance(part, np.ndarray) else part for part in parts)


class WindowClockSearch(ClockSearch):
    """:class:`ClockSearch` at one time of a window whose options are being iterated.

    ``search``, ``search_many`` and ``aggregate`` without predecessors run once for every time of the window,
    the first time one of the times asks, and hand each time its own result. The kernel searches the times from
    the latest back and skips every arrival that is no earlier than the one found for a later time (leaving
    earlier never arrives later), so a time costs only the nodes whose arrival changes. The results are the
    same floats as separate searches; only the owner of a node reached at the same time from several sources
    can differ. Other searches run as in :class:`ClockSearch`.
    """

    __slots__ = ("run", "times", "position")

    def __init__(self, graph, departure: float, run: _WindowRun, times: np.ndarray):
        super().__init__(graph, departure, None, 0.0)
        self.run = run
        self.times = np.ascontiguousarray(times, dtype=np.float32)
        self.position = int(np.flatnonzero(np.asarray(times, dtype=float) == self.departure)[0])

    def _shared(self, key, compute):
        """This time's part of a window result, computing it for all times on first use (None once taken)."""
        results = self.run.results
        entry = results.get(key)
        if entry is None:
            entry = results[key] = [compute(), len(self.times)]
        part = entry[0][self.position]
        if part is None:
            return None
        entry[0][self.position] = None
        entry[1] -= 1
        if entry[1] == 0:
            del results[key]
        return part

    def search(self, sources, targets, cutoff, store_predecessors):
        if not store_predecessors:
            part = self._shared(
                _key("search", id(self.graph), sources, targets, float(cutoff)),
                lambda: self.graph.window_search(sources, targets, cutoff, self.times),
            )
            if part is not None:
                return part
        return super().search(sources, targets, cutoff, store_predecessors)

    def search_many(self, sources, targets, starts, ends, cutoff, store_predecessors, n_threads=None):
        if not store_predecessors:
            part = self._shared(
                _key("many", id(self.graph), sources, targets, starts, ends, float(cutoff)),
                lambda: self.graph.window_search_many(sources, targets, starts, ends, cutoff, self.times, n_threads),
            )
            if part is not None:
                return part
        return super().search_many(sources, targets, starts, ends, cutoff, store_predecessors, n_threads)

    def aggregate(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, sources, indptr, cols, data, n_cols, cutoffs, decay, betas, skip_source, n_threads=None
    ):
        args = (sources, indptr, cols, data, n_cols, cutoffs, decay, betas, skip_source)
        part = self._shared(
            _key("aggregate", id(self.graph), *args[:6], tuple(decay), betas, bool(skip_source)),
            lambda: list(self.graph.window_aggregate(*args, self.times, n_threads)),
        )
        if part is not None:
            return part
        return super().aggregate(*args, n_threads)


def clock_search(
    compiled, clock: float, boardings: int | None, transfer: float, *, name: str, horizon: float | None = None
) -> ClockSearch:
    """The search of ``compiled`` at kernel time ``clock``, shared with the other times of a window being iterated.

    ``name`` is the clock argument (``departure_time`` or ``arrival_time``); ``horizon`` mirrors arrival times.
    """
    run = _ACTIVE_WINDOW.get()
    if run is not None and run.name == name and boardings is None and not transfer:
        times = np.asarray(run.times, dtype=float)
        if horizon is not None:
            times = horizon - times
        if np.any(times == clock):
            return WindowClockSearch(compiled, clock, run, times)
    return ClockSearch(compiled, clock, boardings, transfer)
