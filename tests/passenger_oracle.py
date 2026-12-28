"""Slow, plain passenger assignment written from the rules alone: a check of the kernel on small networks."""

from collections import defaultdict
from functools import lru_cache

import networkx as nx
import numpy as np

INF = float("inf")


class Oracle:
    def __init__(
        self,
        graph,
        *,
        wait=1.0,
        walk=1.0,
        price=0.0,
        buffer=0.0,
        tolerance=0.0,
        max_walk=INF,
        feel=None,
        share=None,
        hope=None,
    ):
        self.wait, self.walk, self.price, self.buffer, self.tolerance = wait, walk, price, buffer, tolerance
        edges = graph.edges_gdf
        self.feet = nx.DiGraph()
        self.feet.add_nodes_from(graph.nodes_gdf.index)
        self.boards = {}  # route-stop node -> its stop
        ride = {}
        for e in edges.itertuples():
            if e.type in ("walk", "alighting"):
                old = self.feet.get_edge_data(e.u, e.v, {"w": INF})["w"]
                self.feet.add_edge(e.u, e.v, w=min(old, e.time_min))
            elif e.type == "boarding":
                self.boards[e.v] = e.u
            else:
                ride[e.pattern_id, e.stop_position] = (e.u, e.v)
        self.legs, self.next = [], {}  # (departure, arrival, position, pattern, trip, u, v)
        for (pattern, trip), t in graph.timetable.sort_values("stop_position").groupby(["pattern_id", "trip_id"]):
            t = t.reset_index(drop=True)
            for i in range(len(t) - 1):
                u, v = ride[pattern, t.stop_position[i]]
                self.legs.append((t.departure_min[i], t.arrival_min[i + 1], i, pattern, trip, u, v))
        self.legs.sort()
        number = {(l[3], l[4], l[2]): i for i, l in enumerate(self.legs)}
        self.next = {i: number.get((l[3], l[4], l[2] + 1)) for i, l in enumerate(self.legs)}
        self.feel = defaultdict(lambda: 1.0, feel or {})
        self.share = defaultdict(lambda: 1.0, share or {})  # the part of the people that gets in
        self.hope = defaultdict(lambda: 1.0, hope or {})  # the part they expect to get in
        self.of_line = defaultdict(list)
        for i, l in enumerate(self.legs):
            self.of_line[l[5]].append(i)
        self.lines = defaultdict(list)
        for r, q in self.boards.items():
            self.lines[q].append(r)
        self.reach = lru_cache(None)(
            lambda n: nx.single_source_dijkstra_path_length(
                self.feet, n, cutoff=None if max_walk == INF else max_walk, weight="w"
            )
        )
        self.max_walk = max_walk

    def to(self, target):
        """Values of the best continuation, memoised, for one destination."""

        @lru_cache(None)
        def ride(i):
            dep, arr, *_, v = self.legs[i]
            return self.feel[i] * (arr - dep) + min(stay(i), min((o[0] for o in off(i)), default=INF))

        def stay(i):
            n = self.next[i]
            return INF if n is None else self.feel[n] * (self.legs[n][0] - self.legs[i][1]) + ride(n)

        def onto(r, t, after, price):
            """Best vehicle of the line r from the time t on: (value at time 0 of waiting there, leg)."""
            best = (INF, None)
            for i in reversed(self.of_line[r]):
                if self.legs[i][0] >= t and i > after:
                    value = board(i) + self.wait * self.legs[i][0] + price
                    # Of two equally good vehicles the first one, unless nobody gets in there.
                    if value < best[0] - 1e-9 or (value < best[0] + 1e-9 and self.hope[i] > 0):
                        best = (value, i)
            return best

        @lru_cache(None)
        def again(i):
            q, t = self.boards[self.legs[i][5]], self.legs[i][0]
            found = []
            if target in self.reach(q):
                found.append((self.walk * self.reach(q)[target], None, None, self.reach(q)[target]))
            for r in self.lines[q]:
                value, leg = onto(r, t, i, 0.0)
                if leg is not None:
                    found.append((value - self.wait * t, self.legs[leg][3], leg, 0.0))
            return found

        @lru_cache(None)
        def board(i):
            p, inside = self.hope[i], ride(i)
            if p == 1.0:
                return inside
            refused = min(min((o[0] for o in again(i)), default=INF), inside + 120)
            return refused if p == 0.0 else p * inside + (1 - p) * refused

        def options(node, t, after, price, buffer):
            found, reach = [], self.reach(node)
            if target in reach:
                found.append((self.walk * reach[target], None, None, reach[target]))
            for q, minutes in reach.items():
                for r in self.lines.get(q, ()):
                    value, leg = onto(r, t + minutes + buffer, after, price)
                    if leg is not None:
                        found.append(
                            (value - self.wait * (t + minutes) + self.walk * minutes, self.legs[leg][3], leg, minutes)
                        )
            return found

        @lru_cache(None)
        def off(i):
            _, arr, _, _, _, _, v = self.legs[i]
            return options(v, arr, i, self.price, self.buffer)

        return ride, stay, off, again, options

    def split(self, found):
        """Shares of the options: one option per pattern, weights falling to zero at best + tolerance."""
        best_of = {}
        for o in found:
            if np.isfinite(o[0]) and (o[1] not in best_of or o[0] < best_of[o[1]][0]):
                best_of[o[1]] = o
        if not best_of:
            return []
        kept = list(best_of.values())
        best = min(o[0] for o in kept)
        if self.tolerance == 0:
            return [(1.0, min(kept, key=lambda o: o[0]))]
        weight = [max(0.0, best + self.tolerance - o[0]) for o in kept]
        return [(w / sum(weight), o) for w, o in zip(weight, kept) if w > 0]

    def run(self, rows):
        """rows: (origin, destination, departure, people) -> riders, boarded, refused per leg and rows' outcome."""
        riders, boarded, refused = (np.zeros(len(self.legs)) for _ in range(3))
        outcome = []
        for origin, target, t0, people in rows:
            ride, stay, off, again, options = self.to(target)
            want, aboard, count = defaultdict(float), defaultdict(float), defaultdict(float)
            done = [0.0, 0.0]
            trips_made = [0.0]
            for w, (_, _, leg, minutes) in self.split(options(origin, t0, -1, 0.0, 0.0)):
                if leg is None:
                    done[0] += people * w
                    done[1] += people * w * minutes
                else:
                    want[leg] += people * w
            for i, l in enumerate(self.legs):
                if not (want[i] or aboard[i]):
                    continue
                enter = self.share[i] * want[i]
                back = want[i] - enter
                boarded[i] += enter
                refused[i] += back
                trips_made[0] += enter
                inside = aboard[i] + enter
                riders[i] += inside
                if back > 0:
                    for w, (_, _, leg, minutes) in self.split(again(i)):
                        if leg is None:
                            done[0] += back * w
                            done[1] += back * w * (l[0] + minutes - t0)
                        else:
                            want[leg] += back * w
                if inside > 0:
                    found = [(stay(i), "stay", -1, 0.0)] if np.isfinite(stay(i)) else []
                    others = [o for o in off(i) if o[1] != l[3]]
                    if not found and not any(np.isfinite(o[0]) for o in others):
                        others = off(i)
                    for w, (_, _, leg, minutes) in self.split(found + others):
                        if leg == -1:
                            aboard[self.next[i]] += inside * w
                        elif leg is None:
                            done[0] += inside * w
                            done[1] += inside * w * (l[1] + minutes - t0)
                        else:
                            want[leg] += inside * w
            outcome.append((done[0] / people, done[1] / max(done[0], 1e-300), trips_made[0]))
        return riders, boarded, refused, outcome
