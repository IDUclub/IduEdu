"""People in vehicles: trips assigned to a timetable with route choice, crowding and full vehicles.

One pass over the timetable backwards in time gives, for one destination, the best way on from every stop at every
moment of the day. A pass forwards then carries the people of all origins there and splits them over the options that
are almost as good. Crowding and full vehicles change the costs, so the two passes repeat until the loads settle.
"""

import numpy as np
import pandas as pd

from iduedu.config import config
from iduedu.graph.routing import _prepare_graph
from iduedu.graph.timetable_routing import bind_legs, timetable_legs

#: Shares of the passengers: people stop learning when fewer change vehicles between two loadings, the loading stops
#: when fewer change or do not fit, and more than this above the places at the end is worth a warning.
LEARNED, SETTLED, VISIBLE = 0.01, 0.001, 0.005
#: The part of the loadings in which people may learn; the rest only bring the boarding to the places.
LEARNING = 0.6


def _next_legs(legs):
    """Row of the same vehicle's next leg (-1: the last one)."""
    number = legs.groupby(["pattern_id", "trip_id"], sort=False).ngroup().to_numpy()
    order = np.lexsort((legs["stop_position"], number))
    here, after = order[:-1], order[1:]
    joined = (number[here] == number[after]) & (
        legs["next_position"].to_numpy()[here] == legs["stop_position"].to_numpy()[after]
    )
    following = np.full(len(legs), -1, dtype=np.int32)
    following[here[joined]] = after[joined]
    return following


def vehicle_table(urban_graph, legs):
    """The legs of all vehicles with the routes they belong to."""
    edges = urban_graph.edges_gdf.iloc[legs["edge"].to_numpy()]
    return pd.DataFrame(
        {
            "route_key": edges["route_key"].to_numpy() if "route_key" in edges else legs["pattern_id"].to_numpy(),
            "mode": edges["type"].to_numpy(),
            "pattern_id": legs["pattern_id"].to_numpy(),
            "trip_id": legs["trip_id"].to_numpy(),
            "stop_position": legs["stop_position"].to_numpy(),
            "edge": edges.index.to_numpy(),
            "departure_min": legs["departure"].to_numpy(dtype=np.float64),
            "arrival_min": legs["arrival"].to_numpy(dtype=np.float64),
        }
    )


class VehicleLoads:
    """The compiled timetable with the rows of trips, loaded again and again under changing costs."""

    def __init__(self, urban_graph, table, departures, options):
        """``departures``: minutes, one row per row of ``table`` and one column per sampled departure."""
        csr = _prepare_graph(urban_graph, weight="time_min", cutoff=options["cutoff"], reverse=False)
        self.legs, segment_edges = timetable_legs(urban_graph)
        self.vehicles = vehicle_table(urban_graph, self.legs)
        self.workers = options["max_workers"]
        compiled, _ = bind_legs(urban_graph, csr, self.legs, segment_edges)
        following = _next_legs(self.legs)
        starts, ends = (self.legs[name].to_numpy(dtype=np.float32) for name in ("departure", "arrival"))
        # Edited travel times can bring a vehicle to a stop after its own departure from there.
        ends = np.where(following >= 0, np.minimum(ends, np.maximum(starts[following], starts)), ends)
        origins, origin = np.unique(table.origins, return_inverse=True)
        destinations, destination = np.unique(table.destinations, return_inverse=True)
        samples = departures.shape[1]
        self.kernel = compiled.passengers(
            starts,
            np.ascontiguousarray(ends, dtype=np.float32),
            following,
            np.ascontiguousarray(pd.factorize(self.legs["pattern_id"])[0], dtype=np.int32),
            np.ascontiguousarray(origins, dtype=np.int32),
            np.ascontiguousarray(destinations, dtype=np.int32),
            options["max_walk_min"],
            self.workers,
        )
        self.rows = (
            np.repeat(origin.astype(np.uint32), samples),
            np.ascontiguousarray(departures.ravel(), dtype=np.float32),
            np.repeat(destination.astype(np.uint32), samples),
            np.repeat(table.count / samples, samples),
        )
        self.costs = (
            options["wait_weight"],
            options["walk_weight"],
            options["transfer_penalty"],
            options["min_transfer_min"],
            options["route_tolerance"],
            np.inf if options["cutoff"] is None else options["cutoff"],
        )

    def load(self, feel, share, hope, period, detailed):
        """Loads when a minute on every leg feels like ``feel`` minutes and ``share`` of those at the door get in.

        People choose as if the part ``hope`` got in.
        """
        return self.kernel.load(
            *self.rows,
            np.ascontiguousarray(feel, dtype=np.float32),
            np.ascontiguousarray(share, dtype=np.float32),
            np.ascontiguousarray(hope, dtype=np.float32),
            *self.costs,
            period,
            detailed,
            self.workers,
        )

    def settle(self, places, crowding, iterations, period):
        """Repeat the loading until crowding and full vehicles agree with the loads; the last one is detailed.

        First people learn: how full the vehicles are and who gets in is averaged over the loadings, so that they do
        not all change their minds at once. Then their choices stay, and only the boarding is brought to the places.
        """
        size = len(self.legs)
        feel, share, hope = np.ones(size), np.ones(size), np.ones(size)
        if places is None:
            return self.load(feel, share, hope, period, True)
        room, last, mean, learning = np.where(np.isnan(places), np.inf, places), None, None, True
        for number in range(1, iterations):
            found = self.load(feel, share, hope, period, False)
            riders = found[0]
            total = max(riders.sum(), 1e-300)
            over = np.maximum(riders - room, 0).sum() / total
            moved = np.abs(riders - last).sum() / total if last is not None else over
            config.logger.debug(f"loading {number}: {over:.3%} above the places, {moved:.3%} moved")
            learning = learning and moved > LEARNED and number < iterations * LEARNING
            if moved < SETTLED and over < SETTLED:
                break
            share = self.kernel.fit_shares(*found[:3], found[4], found[3], room, np.asarray(share, dtype=np.float32))
            if learning:
                step = 1.0 / (number + 1)
                hope = hope + step * (share - hope)
                mean = riders if mean is None else mean + step * (riders - mean)
                feel = 1.0 + (crowding - 1.0) * np.minimum(mean / room, 1.0)
            last = riders
        found = self.load(feel, share, hope, period, True)
        over = np.maximum(found[0] - room, 0).sum() / max(found[0].sum(), 1e-300)
        if over > VISIBLE:
            config.logger.warning(
                f"{over:.1%} of the passengers are above the places after {iterations} loadings; "
                "raise max_iterations, or set crowding and route_tolerance"
            )
        return found
