"""Routing with a price for turns: every arc of the routing matrix becomes a state of a larger graph.

A shortest path cannot charge for turning at a node, because a node does not know where the path came from. In the
turn graph the states are the ``n`` nodes as origins, then the ``m`` arcs (having travelled the arc), then the
``n`` nodes as destinations. A step into an arc costs the arc plus ``turn_cost`` when the path bends there by at
least ``turn_angle``; the step to a destination is free. The ordinary kernels run on it unchanged.

Crossing a street is not two turns, although pavements and crossings drawn as separate lines bend twice there. So a
path keeps its direction over short edges: as long as the edges since the last long one add up to at most
:data:`MANOEUVRE` metres, no turn is charged, and the direction after them is compared with the one before them. Such
arcs get a state for every arc whose direction is kept.
"""

import numpy as np
import pandas as pd
import shapely
from scipy import sparse

from iduedu import _rust

#: Metres by which an edge may deviate from a straight line without this being a turn.
STRAIGHT_TOLERANCE = 5.0
#: Metres within which bends are one manoeuvre, judged by the directions before and after it.
MANOEUVRE = 15.0
_LINK_TYPES = ("boarding", "alighting")


def check_turns(turn_cost, turn_angle, clock=False):
    """The validated ``(turn_cost, turn_angle)``, or None when turns are free."""
    if turn_cost is None:
        return None
    turn_cost, turn_angle = float(turn_cost), float(turn_angle)
    if not np.isfinite(turn_cost) or turn_cost < 0:
        raise ValueError(f"turn_cost must be a finite non-negative number, got {turn_cost}")
    if not 0 < turn_angle < 180:
        raise ValueError(f"turn_angle must be between 0 and 180 degrees, got {turn_angle}")
    if clock:
        raise ValueError("turn_cost cannot be combined with a departure or arrival time")
    return (turn_cost, turn_angle) if turn_cost > 0 else None


def _bend(before, after):
    """Angle in degrees, from 0 (straight on) to 180, between two directions given in degrees."""
    return np.abs((after - before + 180.0) % 360.0 - 180.0)


def line_turns(geometry, turn_angle):
    """Directions of the first and the last part of every line, in degrees, and the number of turns inside it.

    Lines are simplified by :data:`STRAIGHT_TOLERANCE` first. Missing and zero-length lines get NaN directions.
    """
    lines = shapely.force_2d(
        shapely.simplify(np.asarray(geometry, dtype=object), STRAIGHT_TOLERANCE, preserve_topology=False)
    )
    size = len(lines)
    start, end, inner = np.full(size, np.nan), np.full(size, np.nan), np.zeros(size, dtype=np.int64)
    xy, owner = shapely.get_coordinates(lines, return_index=True)
    step = np.diff(xy, axis=0)
    part = (owner[1:] == owner[:-1]) & (step != 0).any(axis=1)
    step, owner = step[part], owner[1:][part]
    if len(owner) == 0:
        return start, end, inner
    course = np.degrees(np.arctan2(step[:, 1], step[:, 0]))
    end[owner] = course
    start[owner[::-1]] = course[::-1]
    same = owner[1:] == owner[:-1]
    turning = same & (_bend(course[:-1], course[1:]) >= turn_angle)
    np.add.at(inner, owner[1:][turning], 1)
    return start, end, inner


def _arc_edges(urban_graph, weight):
    """For every arc of the matrix, the row of the cheapest edge that realises it and whether it runs v → u."""
    matrix, edges = urban_graph.adjacency_matrix, urban_graph.edges_gdf
    index = pd.Index(urban_graph.adjacency_nodelist)
    u, v = index.get_indexer(edges["u"]), index.get_indexer(edges["v"])
    rows = np.arange(len(edges))
    column = urban_graph.edge_direction_column
    if not urban_graph.is_directed:
        both = rows
    elif column is not None and column in edges.columns:
        both = rows[~edges[column].to_numpy(dtype=bool)]
    else:
        both = rows[:0]
    n = matrix.shape[0]
    row = np.concatenate([rows, both])
    backward = np.repeat([False, True], [len(rows), len(both)])
    key = np.where(backward, v[row], u[row]).astype(np.int64) * n + np.where(backward, u[row], v[row])
    order = np.lexsort((backward, row, edges[weight].to_numpy(dtype=float)[row], key))
    found, first = np.unique(key[order], return_index=True)
    tails = np.repeat(np.arange(n, dtype=np.int64), np.diff(matrix.indptr))
    chosen = order[first[np.searchsorted(found, tails * n + matrix.indices)]]
    return row[chosen], backward[chosen]


def _steps(heads, tails, indptr, arcs):
    """Every way on from ``arcs``: positions in ``arcs`` and the next arcs, without turning back."""
    first, last = indptr[heads[arcs]], indptr[heads[arcs] + 1]
    count = last - first
    came = np.repeat(np.arange(len(arcs)), count)
    goes = np.repeat(first - (np.cumsum(count) - count), count) + np.arange(count.sum())
    onward = heads[goes] != tails[arcs[came]]
    return came[onward], goes[onward]


def _manoeuvres(heads, tails, indptr, length):
    """States of the short arcs passed within a manoeuvre: ``(arc before it, short arc)``, sorted.

    A manoeuvre starts after any arc and takes in arcs while their lengths add up to at most
    :data:`MANOEUVRE`. Of several ways to the same state the shortest counts. Returns also that length.
    """
    size = len(heads)
    short = length <= MANOEUVRE
    came, goes = _steps(heads, tails, indptr, np.arange(size))
    kept = short[goes]
    key = came[kept] * size + goes[kept]
    done = length[key % size]
    order = np.argsort(key)
    known, reach = key[order], done[order]
    front, front_reach = known, reach
    while len(front):
        came, goes = _steps(heads, tails, indptr, front % size)
        total = front_reach[came] + length[goes]
        kept = total <= MANOEUVRE
        key, total = front[came[kept]] // size * size + goes[kept], total[kept]
        order = np.lexsort((total, key))
        key, total = key[order], total[order]
        first = np.append(True, key[1:] != key[:-1])[: len(key)]
        key, total = key[first], total[first]
        at = np.minimum(np.searchsorted(known, key), len(known) - 1)
        old = known[at] == key
        better = ~old | (total < reach[at])
        front, front_reach = key[better], total[better]
        reach[at[old & better]] = total[old & better]
        key, total = key[~old], total[~old]
        order = np.argsort(np.concatenate([known, key]), kind="stable")
        known, reach = np.concatenate([known, key])[order], np.concatenate([reach, total])[order]
    return known // size, known % size, reach


def _alike(state_arc, came, target, turning):
    """Classes of the states from which every way on costs the same: ``(class of every state, a state per class)``.

    Most directions before a crossing lead to the same turns after it. States start as alike when they stand for the
    same arc, and are told apart by the turns and the classes of their next states until nothing changes.
    """

    def mixed(values):
        values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return values ^ (values >> np.uint64(31))

    order = np.argsort(came, kind="stable")
    came, target, turning = came[order], target[order], turning[order].astype(np.uint64)
    starts = np.flatnonzero(np.append(True, came[1:] != came[:-1])[: len(came)])
    own = mixed(state_arc.astype(np.uint64) + np.uint64(1))
    mark, found = own, len(np.unique(state_arc))
    while len(came):
        ways = mixed(mark[target] + turning * np.uint64(0x9E3779B97F4A7C15))
        mark = own.copy()
        mark[came[starts]] = mixed(own[came[starts]] + np.add.reduceat(ways, starts))
        count = len(np.unique(mark))
        if count == found:
            break
        found = count
    _, one, label = np.unique(mark, return_index=True, return_inverse=True)
    # States of neighbouring arcs lie together in memory: searches run several times faster than in random order.
    order = np.argsort(state_arc[one], kind="stable")
    place = np.empty(len(one), dtype=np.int64)
    place[order] = np.arange(len(one))
    return place[label], one[order]


class TurnGraph:
    """The routing matrix of ``urban_graph`` with a price for turns (see the module description).

    ``csr`` and ``reverse`` are the kernels' graphs; a node at position ``p`` starts paths as state ``p`` and ends
    them as state ``homes + p``. ``arc`` tells for every step of ``csr`` which arc of the matrix it enters
    (-1 for the steps to a destination).
    """

    # pylint: disable=too-many-instance-attributes

    def __init__(self, urban_graph, weight, turn_cost, turn_angle):  # pylint: disable=too-many-locals
        matrix, edges = urban_graph.adjacency_matrix, urban_graph.edges_gdf
        n, m = matrix.shape[0], matrix.nnz
        self._reverse, self._arcs = None, m
        indptr, heads = matrix.indptr.astype(np.int64), matrix.indices.astype(np.int64)
        tails = np.repeat(np.arange(n), np.diff(indptr))
        edge, backward = _arc_edges(urban_graph, weight)
        start, end, inner = line_turns(edges.geometry.to_numpy(), turn_angle)
        street = np.ones(len(edges), dtype=bool)
        if "type" in edges:
            street &= ~edges["type"].isin(_LINK_TYPES).to_numpy()
        if "route" in edges:
            street &= edges["route"].isna().to_numpy()
        start, end = np.where(street, start, np.nan), np.where(street, end, np.nan)
        # Lines are drawn from u to v; against the line the way starts opposite to its last part.
        leaving = np.where(backward, end[edge] + 180.0, start[edge])
        arriving = np.where(backward, start[edge] + 180.0, end[edge])
        cost = matrix.data.astype(np.float64) + turn_cost * np.where(street, inner, 0)[edge]
        length = np.where(street, np.nan_to_num(shapely.length(edges.geometry.to_numpy())), np.inf)[edge]

        # The states after the origins: every arc on its own, then the short arcs within a manoeuvre.
        before, passed, reach = _manoeuvres(heads, tails, indptr, length)
        run_key = before * m + passed
        state_arc = np.concatenate([np.arange(m), passed])
        kept_from = np.concatenate([np.arange(m), before])
        reach = np.concatenate([np.zeros(m), reach])
        direction = arriving[kept_from]
        came, goes = _steps(heads, tails, indptr, state_arc)
        within = reach[came] + length[goes] <= MANOEUVRE
        target = goes.copy()
        target[within] = m + np.searchsorted(run_key, kept_from[came[within]] * m + goes[within])
        with np.errstate(invalid="ignore"):
            turning = ~within & (_bend(direction[came], leaving[goes]) >= turn_angle)
        label, one = _alike(state_arc, came, target, turning)
        # One state of every class stays, with its ways on.
        left = np.zeros(len(state_arc), dtype=bool)
        left[one] = True
        left = left[came]
        came, goes, turning, target = label[came[left]], goes[left], turning[left], label[target[left]]
        first = label[np.arange(m)]
        states = np.arange(len(one))
        self.n, self.homes = n, n + len(one)
        self.heads = heads[state_arc[one]]
        rows = np.concatenate([tails, np.arange(n), n + came, n + states])
        cols = np.concatenate([n + first, self.homes + np.arange(n), n + target, self.homes + self.heads])
        data = np.concatenate([cost, np.zeros(n), cost[goes] + turn_cost * turning, np.zeros(len(states))])
        arcs = np.concatenate([np.arange(m), np.full(n, -1), goes, np.full(len(states), -1)])
        order = np.lexsort((cols, rows))
        self.arc = arcs[order]
        pointers = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=self.homes + n))])
        if pointers[-1] > np.iinfo(np.int32).max:
            raise ValueError("the graph is too large for routing with turn_cost")
        self._parts = pointers.astype(np.int32), cols[order].astype(np.int32), data[order].astype(np.float32)
        self.csr = _rust.CsrGraph(*self._parts)

    def changed(self, difference):
        """The kernels' graph with ``difference`` added to the costs of the arcs of the matrix."""
        indptr, indices, data = self._parts
        added = np.append(difference, 0.0)[self.arc]
        return _rust.CsrGraph(indptr, indices, np.maximum(data + added, 0.0).astype(np.float32))

    @property
    def reverse(self):
        """The transposed graph, built on first use."""
        if self._reverse is None:
            self._reverse = self.csr.transpose()
        return self._reverse

    def node_values(self, values):
        """Values of the nodes as values of the states: origins and destinations keep them, arcs get 0."""
        out = np.zeros(self.homes + self.n, dtype=values.dtype)
        out[: self.n] = values
        out[self.homes :] = values
        return out

    def destination_values(self, values):
        """Values of the nodes given to their destination states only."""
        out = np.zeros(self.homes + self.n, dtype=values.dtype)
        out[self.homes :] = values
        return out

    def on_arcs(self, values):
        """Sums of step values on the arcs of the matrix they enter."""
        used = np.flatnonzero(self.arc >= 0)
        shape = (self._arcs, len(self.arc))
        return sparse.csr_matrix((np.ones(len(used)), (self.arc[used], used)), shape=shape) @ values

    def routes(self, flat, offsets):
        """Node positions of routes over states: ``(flat, offsets)`` without the destination states."""
        flat, offsets = np.asarray(flat), np.asarray(offsets)
        kept = flat < self.homes
        arc = kept & (flat >= self.n)
        nodes = flat.copy()
        nodes[arc] = self.heads[flat[arc] - self.n]
        return nodes[kept], np.concatenate([[0], np.cumsum(kept)])[offsets]


def check_spread(route_spread, route_samples, clock=False):
    """The validated ``(route_spread, route_samples)``, or None for the shortest paths only."""
    if route_spread is None:
        return None
    route_spread = float(route_spread)
    if not np.isfinite(route_spread) or route_spread < 0:
        raise ValueError(f"route_spread must be a finite non-negative number, got {route_spread}")
    if isinstance(route_samples, bool) or not isinstance(route_samples, (int, np.integer)) or route_samples < 1:
        raise ValueError(f"route_samples must be a positive integer, got {route_samples!r}")
    if clock:
        raise ValueError("route_spread cannot be combined with a departure time")
    return (route_spread, int(route_samples)) if route_spread > 0 else None


def felt_differences(urban_graph, weight, route_spread, route_samples, seed):
    """How much dearer or cheaper every arc of the matrix feels, once per sample.

    The felt cost of a street of cost ``c`` is drawn from a gamma distribution with mean ``c`` and variance
    ``route_spread * c``. Sums of such costs follow the same rule, so splitting a street into pieces changes nothing.
    Both directions of a street feel the same.
    """
    edge, _ = _arc_edges(urban_graph, weight)
    cost = urban_graph.edges_gdf[weight].to_numpy(dtype=np.float64)
    random = np.random.default_rng(seed)
    for _ in range(route_samples):
        yield (random.gamma(cost / route_spread, route_spread) - cost)[edge]


def felt_graphs(urban_graph, weight, csr, turn_graph, spread, seed):
    """The kernels' graphs to average over: one without ``spread``, otherwise one per sample of felt costs."""
    if spread is None:
        yield csr if turn_graph is None else turn_graph.csr
        return
    matrix = urban_graph.adjacency_matrix
    for difference in felt_differences(urban_graph, weight, *spread, seed):
        if turn_graph is not None:
            yield turn_graph.changed(difference)
        else:
            yield _rust.CsrGraph(
                np.asarray(matrix.indptr, dtype=np.int32),
                np.asarray(matrix.indices, dtype=np.int32),
                np.maximum(matrix.data + difference, 0.0).astype(np.float32),
            )
