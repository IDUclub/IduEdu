"""Networks loaded with given trips: walks, passengers of a timetable and car traffic (no network access)."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest

import iduedu
from iduedu.graph.passengers import VehicleLoads
from iduedu.graph.trips import TripTable
from tests.factories import CRS, _edges, _nodes
from tests.passenger_oracle import Oracle
from tests.test_timetable_analysis_unit import _clock_paths, _transfer_graph
from tests.test_timetable_routing_unit import _line_edges, _trips, timetable_graph
from tests.test_turns_unit import grid

pytestmark = pytest.mark.unit


def table(*rows, columns=("origin", "destination", "departure", "trips")):
    return pd.DataFrame(rows, columns=list(columns))


# --------------------------------------------------------------------------------------------------- streets


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("options", [{}, {"turn_cost": 20.0}])
def test_walks_add_up_along_the_shortest_paths(directed, options):
    graph = grid(5, seed=4)
    graph = iduedu.to_directed(graph) if directed else graph
    nodes = list(graph.nodes_gdf.index)
    random = np.random.default_rng(1)
    rows = [
        (nodes[a], nodes[b], hour, float(random.integers(1, 9)))
        for a, b in random.integers(0, len(nodes), (40, 2))
        for hour in ("08:00", "10:00")
    ]
    trips = table(*rows).sample(frac=1, random_state=2)
    result = iduedu.assign_trips(graph, trips, weight="length_meter", **options)

    assert list(result.flow.columns) == ["08:00", "09:00", "10:00"]
    assert (result.flow["09:00"] == 0).all()
    total = Counter()
    for a, b, hour, count in rows:
        if a != b:
            cost, path = iduedu.shortest_path(graph, a, b, weight="length_meter", **options)
            row = result.trips[(trips["origin"] == a) & (trips["destination"] == b)]
            assert row["cost"].to_numpy() == pytest.approx(cost)
            for u, v in zip(path[:-1], path[1:]):
                total[(u, v, hour)] += count
    for hour in ("08:00", "10:00"):
        expected = [total[(u, v, hour)] for u, v in zip(graph.edges_gdf.u, graph.edges_gdf.v)]
        assert result.flow_uv[hour].tolist() == pytest.approx(expected)
        back = [total[(v, u, hour)] for u, v in zip(graph.edges_gdf.u, graph.edges_gdf.v)]
        assert result.flow_vu[hour].tolist() == pytest.approx(back)
    assert result.flow.to_numpy() == pytest.approx((result.flow_uv + result.flow_vu).to_numpy())
    assert (result.trips["served"] == 1).all()
    assert result.vehicles is None


def test_departures_spread_over_the_interval():
    graph = grid(3, seed=0)
    trips = table((0, 1, "08:30", 6.0), (1, 0, "08:15", 4.0))
    flow = iduedu.assign_trips(graph, trips, weight="length_meter").flow.sum()
    assert flow.tolist() == pytest.approx([3 + 3, 3 + 1])
    exact = iduedu.assign_trips(graph, trips, weight="length_meter", interval_min=0, period_min=15).flow.sum()
    assert exact.to_dict() == pytest.approx({"08:15": 4, "08:30": 6})
    whole = iduedu.assign_trips(graph, trips.drop(columns="departure"), weight="length_meter").flow.sum()
    assert whole.to_dict() == pytest.approx({"all": 10})


def test_unserved_trips_are_reported():
    graph = grid(3, seed=0)
    trips = table((0, 1, 8 * 60, 2.0), (0, 8, 8 * 60, 5.0), (4, 4, 8 * 60, 7.0))
    result = iduedu.assign_trips(graph, trips.assign(who="a"), weight="length_meter", cutoff=150)
    assert result.trips["served"].tolist() == [1, 0, 1]
    assert np.isnan(result.trips["cost"].iloc[1])
    assert result.trips["cost"].iloc[2] == 0
    assert result.trips["who"].tolist() == ["a"] * 3
    assert result.flow.to_numpy().sum() == pytest.approx(2)
    empty = iduedu.assign_trips(graph, trips.iloc[:0], weight="length_meter")
    assert empty.flow.shape == (len(graph.edges_gdf), 0)


def test_route_spread_keeps_the_trips():
    graph = grid(4, seed=3)
    trips = table((0, 15, "08:00", 10.0))
    result = iduedu.assign_trips(graph, trips, weight="length_meter", route_spread=30, route_samples=15)
    leaving = result.flow[(graph.edges_gdf.u == 0) | (graph.edges_gdf.v == 0)]
    assert leaving["08:00"].sum() == pytest.approx(10)
    assert (result.flow["08:00"] > 0).sum() > 6


@pytest.mark.parametrize(
    "change, options, message",
    [
        ({"trips": -1.0}, {}, "non-negative"),
        ({"origin": 99}, {}, "absent"),
        ({"departure": None}, {}, "missing departures"),
        ({"departure": "8h"}, {}, "HH:MM"),
        ({}, {"period_min": 0}, "period_min"),
        ({}, {"interval_min": -1}, "interval_min"),
        ({}, {"wait_weight": 2.0}, "timetable"),
    ],
)
def test_wrong_input(change, options, message):
    trips = table((0, 1, "08:00", 1.0)).assign(**change)
    with pytest.raises(ValueError, match=message):
        iduedu.assign_trips(grid(3, seed=0), trips, weight="length_meter", **options)


def test_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        iduedu.assign_trips(grid(3, seed=0), pd.DataFrame({"origin": [1]}), weight="length_meter")


# ------------------------------------------------------------------------------------------------- timetable


@pytest.mark.parametrize("options", [{}, {"min_transfer_min": 4.0}])
@pytest.mark.parametrize("cutoff", [None, 20.0])
def test_passengers_follow_the_clock_paths(options, cutoff):
    graph = _transfer_graph()
    graph.edges_gdf.loc[graph.edges_gdf["time_min"].eq(19), "time_min"] = 21.0  # no two ways take the same time
    pairs = [(0, 4), (0, 5), (1, 5), (3, 5), (3, 4), (0, 3), (5, 0)]
    clocks = [480, 482, 490, 500, 503]
    rows = [(a, b, clock, 1.0 + i + clock % 7) for clock in clocks for i, (a, b) in enumerate(pairs)]
    result = iduedu.assign_trips(graph, table(*rows), interval_min=0, period_min=5, cutoff=cutoff, **options)

    total, costs = Counter(), []
    paths = {clock: _clock_paths(graph, clock, options) for clock in clocks}
    boards = {
        (u, v) for u, v, kind in graph.edges_gdf[["u", "v", "type"]].itertuples(index=False) if kind == "boarding"
    }
    for a, b, clock, count in rows:
        cost, path = paths[clock][a].get(b, (np.inf, []))
        if cutoff is not None and cost > cutoff:
            cost, path = np.inf, []
        costs.append((cost if np.isfinite(cost) else np.nan, sum(arc in boards for arc in zip(path[:-1], path[1:]))))
        for arc in zip(path[:-1], path[1:]):
            total[arc] += count
    expected = [total[(u, v)] for u, v in zip(graph.edges_gdf.u, graph.edges_gdf.v)]
    assert result.flow_uv.sum(axis=1).tolist() == pytest.approx(expected)
    assert result.trips["cost"].to_numpy() == pytest.approx([c for c, _ in costs], nan_ok=True)
    arrived = result.trips["served"].to_numpy() > 0
    assert result.trips["boardings"].to_numpy()[arrived] == pytest.approx(np.array([b for _, b in costs])[arrived])
    # What the vehicles carry is what their edges carry.
    vehicles = result.vehicles
    by_edge = vehicles.groupby("edge")["passengers"].sum()
    assert by_edge.to_numpy() == pytest.approx(result.flow.sum(axis=1).loc[by_edge.index].to_numpy())
    boarding = graph.edges_gdf["type"].eq("boarding").to_numpy()
    assert vehicles["boarded"].sum() == pytest.approx(result.flow[boarding].to_numpy().sum())


def test_everybody_sits_in_a_vehicle():
    graph = timetable_graph()
    # Home to D: 08:02 catches the 08:12 at A, 08:12 catches the 08:22; from C at 08:15 the 08:12 passes at 08:19.
    trips = table((0, 4, "08:02", 10.0), (0, 4, "08:12", 4.0), (3, 4, "08:15", 3.0))
    result = iduedu.assign_trips(graph, trips, interval_min=0, period_min=30)
    line = result.vehicles[result.vehicles["pattern_id"] == 1]
    assert line.pivot(index="trip_id", columns="stop_position", values="passengers").to_numpy() == pytest.approx(
        np.array([[0, 0, 0], [10, 10, 13], [4, 4, 4]])
    )
    assert line.pivot(index="trip_id", columns="stop_position", values="boarded").to_numpy() == pytest.approx(
        np.array([[0, 0, 0], [10, 0, 3], [4, 0, 0]])
    )

    loads = result.route_loads(capacity=20)
    line = loads.xs(line["route_key"].iloc[0], level="route_key")
    assert line["boardings"].to_dict() == pytest.approx({"08:00": 17})
    # The last section, passed at 08:19 and 08:29 by loaded vehicles and at 08:09 by an empty one.
    assert line.loc["08:00", ["vehicles", "passengers", "fullest_vehicle"]].tolist() == [3, 17, 13]
    assert line.loc["08:00", "load"] == pytest.approx(17 / 60)
    assert "load" not in result.route_loads()
    key, mode = result.vehicles[["route_key", "mode"]].iloc[0]
    places = result.route_loads({mode: 10, key: 5})
    assert (places["places"] / places["vehicles"]).groupby(level="route_key").first()[key] == 5
    assert places["places"].notna().all()


def test_sampled_departures_fill_the_vehicles_evenly():
    graph = timetable_graph()
    result = iduedu.assign_trips(graph, table((1, 4, "08:02", 20.0)), interval_min=20, step_min=0.1)
    line = result.vehicles[(result.vehicles["pattern_id"] == 1) & (result.vehicles["stop_position"] == 0)]
    assert line["passengers"].tolist() == pytest.approx([0, 10, 10], abs=0.2)
    # Every departure of the interval waits 0 to 10 minutes and rides 12.
    assert result.trips["cost"].iloc[0] == pytest.approx(17, abs=0.1)
    again = iduedu.assign_trips(graph, table((1, 4, "08:02", 20.0)), interval_min=20, step_min=0.1, max_workers=1)
    pd.testing.assert_frame_equal(result.vehicles, again.vehicles)


def test_full_vehicles_leave_people_behind():
    graph = timetable_graph()
    trips = table((1, 4, "08:02", 30.0), (3, 4, "08:02", 6.0))
    options = {"interval_min": 15, "step_min": 0.05, "period_min": 30}
    crowded = iduedu.assign_trips(graph, trips, **options).vehicles
    limited = iduedu.assign_trips(graph, trips, vehicle_capacity=12, **options)
    assert crowded["passengers"].max() > 20
    assert limited.vehicles["passengers"].max() == pytest.approx(12, abs=0.1)
    line = limited.vehicles[limited.vehicles["pattern_id"] == 1]
    assert line.groupby("trip_id")["passengers"].max().iloc[1:].to_numpy() == pytest.approx([12, 12], abs=0.1)
    # Whoever arrives rides the last section; the others find no place in the last vehicle.
    arrived = (limited.trips["served"] * trips["trips"]).sum()
    assert line.loc[line["stop_position"] == 2, "passengers"].sum() == pytest.approx(arrived)
    assert limited.trips["served"].iloc[0] < 0.95
    assert limited.route_loads()["load"].notna().all()
    wide = iduedu.assign_trips(graph, trips, vehicle_capacity=1e6, **options).vehicles
    assert wide["passengers"].to_numpy() == pytest.approx(crowded["passengers"].to_numpy())
    for wrong in ({"vehicle_capacity": 0}, {"vehicle_capacity": 5, "max_iterations": 0}):
        with pytest.raises(ValueError, match="positive"):
            iduedu.assign_trips(graph, trips, **wrong)
    for wrong in (-1.0, float("nan"), float("inf"), "8"):
        with pytest.raises(ValueError, match="transfer_penalty must be"):
            iduedu.assign_trips(graph, trips, transfer_penalty=wrong)
    with pytest.raises(ValueError, match="need a graph with a timetable"):
        iduedu.assign_trips(grid(3), table((0, 4, "08:00", 1.0)), transfer_penalty=5)


def random_lines(seed):
    """Ten stops, half of them joined by footpaths, and seven lines of four stops with irregular vehicles."""
    random = np.random.default_rng(seed)
    coords = {node: tuple(random.uniform(0, 100, 2)) for node in range(10)}
    rows = [
        {"u": int(u), "v": int(v), "type": "walk", "time_min": float(random.integers(3, 12))}
        for u in range(10)
        for v in random.choice(10, 2, replace=False)
        if u != v
    ]
    trips = []
    for line in range(7):
        stops, own = random.choice(10, 4, replace=False).tolist(), list(range(100 + 10 * line, 104 + 10 * line))
        coords |= {node: coords[stop] for node, stop in zip(own, stops)}
        runs = random.integers(1, 9, 3).tolist()
        rows += _line_edges(stops, own, line, runs, 5.0)
        trips += _trips(line, (480 + random.uniform(0, 90, 6)).tolist(), runs, f"{line}-")
    edges = _edges(coords, rows).drop_duplicates(["u", "v"], ignore_index=True)
    nodes = _nodes(coords)
    nodes["stop_position"] = [node % 10 if node >= 100 else np.nan for node in nodes.index]
    return iduedu.UrbanGraph(
        nodes,
        edges,
        is_multigraph=False,
        is_directed=True,
        crs=CRS,
        graph_type="public_transport",
        timetable=pd.DataFrame(trips),
    )


@pytest.mark.parametrize("buffer", [None, 2.0])
@pytest.mark.parametrize("penalty", [0.0, 4.0, 15.0])
def test_transfer_penalty_weighs_time_against_transfers(penalty, buffer):
    saved = 0
    for seed in range(12):
        graph = random_lines(seed)
        stops = list(range(10))
        options = {"departure_time": "08:05", "min_transfer_min": buffer, "dtype": "float64"}
        arrivals = [
            iduedu.od_matrix(graph, origin_nodes=stops, destination_nodes=stops, max_transfers=k, **options).to_numpy()
            + penalty * k
            for k in range(6)
        ]
        best = np.min(arrivals, axis=0)
        pairs = [(o, d) for o in stops for d in stops if o != d and np.isfinite(best[o, d])]
        result = iduedu.assign_trips(
            graph,
            table(*((o, d, "08:05", 1.0) for o, d in pairs)),
            interval_min=0,
            min_transfer_min=buffer,
            transfer_penalty=penalty,
            max_walk_min=1000,
        )
        transfers = (result.trips["boardings"] - 1).clip(lower=0)
        felt = result.trips["cost"] + penalty * transfers
        assert felt.to_numpy() == pytest.approx([best[pair] for pair in pairs], abs=1e-3)
        saved += (
            result.trips["cost"].to_numpy() > np.array([arrivals[5][p] - 5 * penalty for p in pairs]) + 0.01
        ).sum()
        # The people counted in the vehicles are those of the chosen trips.
        assert result.vehicles["boarded"].sum() == pytest.approx(result.trips["boardings"].sum())
    assert (saved > 0) == (penalty > 0)


def test_people_avoid_crowded_vehicles():
    """Full vehicles keep to their places on a network with a choice, and crowding evens the loads out."""
    evener = 0
    for seed in range(6):
        graph, random = random_lines(seed), np.random.default_rng(seed)
        rows = [(int(o), int(d), 480 + int(t), 12.0) for o, d, t in random.integers(0, 60, (60, 3)) % [10, 10, 60]]
        trips = pd.DataFrame(
            [row for row in rows if row[0] != row[1]], columns=["origin", "destination", "departure", "trips"]
        )
        options = {"wait_weight": 1.5, "walk_weight": 2.0, "transfer_penalty": 5.0, "step_min": 2.0}
        free, limited, wary = (
            iduedu.assign_trips(graph, trips, route_tolerance=5, max_iterations=60, **options, **more)
            for more in ({}, {"vehicle_capacity": 10}, {"vehicle_capacity": 10, "crowding": 1.8})
        )
        for result in (limited, wary):
            assert result.vehicles["passengers"].max() <= 10 * 1.05
        crowds = [(result.vehicles["passengers"] ** 2).sum() for result in (free, limited, wary)]
        evener += crowds[2] < crowds[0]
        assert free.vehicles["passengers"].max() > 10
    assert evener == 6
    with pytest.raises(ValueError, match="crowding needs"):
        iduedu.assign_trips(graph, trips, crowding=1.8)
    with pytest.raises(ValueError, match="not below 1"):
        iduedu.assign_trips(graph, trips, wait_weight=0.5)


def test_trips_after_the_last_vehicle_are_not_served():
    result = iduedu.assign_trips(timetable_graph(), table((1, 4, "08:12", 20.0)), interval_min=20, step_min=1)
    assert result.trips["served"].iloc[0] == pytest.approx(0.5, abs=0.06)


@pytest.mark.parametrize("tolerance", [0.0, 6.0])
@pytest.mark.parametrize("limits", [False, True])
def test_route_choice_follows_its_rules(tolerance, limits):
    """The kernel against a plain and slow calculation written from the rules alone."""
    split = refused_people = 0
    for seed in range(8):
        graph, random = random_lines(seed), np.random.default_rng(seed)
        rows = [
            (int(o), int(d), 480 + int(t), float(n)) for o, d, t, n in random.integers(1, 60, (40, 4)) % [10, 10, 60, 9]
        ]
        rows = [(o, d, t, n + 1) for o, d, t, n in rows if o != d]
        trips = pd.DataFrame(rows, columns=["origin", "destination", "departure", "trips"])
        checked = TripTable(graph, trips, 60, 0)
        options = {"wait_weight": 1.5, "walk_weight": 2.0, "transfer_penalty": 3.0, "min_transfer_min": 1.0}
        options |= {"route_tolerance": tolerance, "cutoff": None, "max_walk_min": 25.0, "max_workers": 1}
        loads = VehicleLoads(graph, checked, checked.departures[:, None], options)
        size = len(loads.legs)
        feel = random.uniform(1, 2, size).astype(np.float32)  # so that no two ways feel the same
        share = random.choice([0.0, 0.3, 0.8, 1.0], size) if limits else np.ones(size)
        hope = random.choice([0.2, 0.5, 1.0], size) if limits else np.ones(size)
        found = loads.load(feel, share, hope, (480.0, 60.0, 4), True)
        riders, boarded, refused, *_, (served, cost, boardings, _) = found

        keys = list(zip(loads.legs["pattern_id"], loads.legs["trip_id"], loads.legs["stop_position"]))
        plain = Oracle(graph, wait=1.5, walk=2.0, price=3.0, buffer=1.0, tolerance=tolerance, max_walk=25.0)
        place = {(leg[3], leg[4], leg[2]): i for i, leg in enumerate(plain.legs)}
        order = [place[key] for key in keys]
        plain.feel |= dict(zip(order, feel.tolist()))
        plain.share |= dict(zip(order, share.tolist()))
        plain.hope |= dict(zip(order, hope.tolist()))
        people = plain.run(rows)
        for ours, expected in zip((riders, boarded, refused), people):
            assert ours == pytest.approx(expected[order], abs=1e-3)
        outcome = np.array(people[3])
        assert served == pytest.approx(outcome[:, 0], abs=1e-4)
        arrived = outcome[:, 0] > 1e-3
        assert cost[arrived] == pytest.approx(outcome[arrived, 1], abs=1e-2)
        assert ((boardings * served)[arrived] <= outcome[arrived, 2] + 1e-3).all()
        split += (np.abs(riders - np.rint(riders)) > 1e-3).sum()
        refused_people += refused.sum()
    assert (split > 0) == (tolerance > 0 or limits)
    assert (refused_people > 0) == limits


def test_timetable_needs_minutes():
    with pytest.raises(ValueError, match="time_min"):
        iduedu.assign_trips(timetable_graph(), table((1, 4, "08:12", 1.0)), weight="length_meter")
    with pytest.raises(ValueError, match="timetable"):
        iduedu.assign_trips(grid(3, seed=0), table((0, 1, "08:12", 1.0)), weight="length_meter").route_loads()


# --------------------------------------------------------------------------------------------------- traffic


def roads(rows, count=4):
    """Directed roads ``(u, v, minutes, capacity)``."""
    xy = {i: (100.0 * i, 50.0 * (i % 2)) for i in range(count)}
    frame = [
        {"u": u, "v": v, "time_min": t, "capacity": c, "length_meter": 100.0, "k": k}
        for k, (u, v, t, c) in enumerate(rows)
    ]
    return iduedu.UrbanGraph(_nodes(xy), _edges(xy, frame), is_multigraph=True, is_directed=True, crs=CRS)


def test_two_routes_take_the_same_time_at_equilibrium():
    # Quick narrow road against a slow wide one, as two parallel edges.
    graph = roads([(0, 1, 10.0, 500.0), (0, 1, 15.0, 2000.0)], 2)
    result = iduedu.assign_traffic(graph, table((0, 1, "08:00", 1500.0)), gap=1e-7)
    quick, slow = result.flow["08:00"]
    assert quick + slow == pytest.approx(1500)
    minutes = 10 * (1 + 0.15 * (quick / 500) ** 4), 15 * (1 + 0.15 * (slow / 2000) ** 4)
    assert minutes[0] == pytest.approx(minutes[1], rel=1e-4)
    assert result.time_uv["08:00"].tolist() == pytest.approx(minutes)
    assert result.trips["cost"].iloc[0] == pytest.approx(minutes[0], rel=1e-4)
    assert result.saturation["08:00"].tolist() == pytest.approx([quick / 500, slow / 2000])
    assert result.convergence["gap"].iloc[0] <= 1e-7
    # Few cars stay on the quick road; half an hour with half the cars is as busy as the full hour.
    calm = iduedu.assign_traffic(graph, table((0, 1, "08:00", 100.0)))
    assert calm.flow["08:00"].tolist() == pytest.approx([100, 0])
    half = iduedu.assign_traffic(graph, table((0, 1, "08:00", 750.0)), period_min=30, gap=1e-7)
    assert half.time_uv["08:00"].to_numpy() == pytest.approx(result.time_uv["08:00"].to_numpy(), rel=1e-3)


def test_equilibrium_leaves_no_quicker_route():
    graph = grid(6, seed=5)
    random = np.random.default_rng(0)
    edges = graph.edges_gdf
    edges["time_min"], edges["capacity"] = edges["length_meter"] / 500, random.choice(
        [300.0, 600.0, np.nan], len(edges)
    )
    nodes = graph.nodes_gdf.index
    rows = [(nodes[a], nodes[b], "17:00", 120.0) for a, b in random.integers(0, len(nodes), (60, 2)) if a != b]
    result = iduedu.assign_traffic(graph, table(*rows), gap=1e-5)
    assert result.convergence["gap"].iloc[0] <= 1e-5
    # Flow is kept at every node: what comes in and starts equals what goes out and ends.
    balance = pd.Series(0.0, index=nodes)
    net = result.flow_uv["17:00"] - result.flow_vu["17:00"]
    balance = balance.add(net.groupby(edges["v"]).sum(), fill_value=0).sub(net.groupby(edges["u"]).sum(), fill_value=0)
    trips = table(*rows)
    wanted = trips.groupby("destination")["trips"].sum().sub(trips.groupby("origin")["trips"].sum(), fill_value=0)
    assert balance.to_numpy() == pytest.approx(wanted.reindex(nodes).fillna(0).to_numpy(), abs=1e-6)
    # The time of the trips is the time of the quickest routes in this traffic, and all drivers spend no more.
    frame = edges[["u", "v", "length_meter", "geometry"]]
    back = frame.rename(columns={"u": "v", "v": "u"}).assign(time_min=result.time_vu["17:00"])
    frame = pd.concat([frame.assign(time_min=result.time_uv["17:00"]), back], ignore_index=True)
    loaded = iduedu.UrbanGraph(graph.nodes_gdf, frame, is_multigraph=False, is_directed=True, crs=graph.crs)
    for (a, b, _, _), cost in zip(rows[:15], result.trips["cost"]):
        assert iduedu.shortest_path(loaded, a, b)[0] == pytest.approx(cost, rel=1e-5)
    spent = (result.flow_uv * result.time_uv + result.flow_vu * result.time_vu)["17:00"].sum()
    assert spent == pytest.approx((result.trips["cost"] * 120).sum(), rel=1e-4)


def test_two_way_roads_load_each_direction():
    xy = {0: (0.0, 0.0), 1: (100.0, 0.0)}
    frame = [{"u": 0, "v": 1, "time_min": 1.0, "length_meter": 100.0, "oneway": False, "highway": "residential"}]
    graph = iduedu.UrbanGraph(
        _nodes(xy), _edges(xy, frame), is_multigraph=False, is_directed=True, edge_direction_column="oneway", crs=CRS
    )
    graph = iduedu.add_road_capacity(graph)
    result = iduedu.assign_traffic(graph, table((0, 1, "08:00", 600.0), (1, 0, "08:00", 60.0)))
    assert (result.flow_uv.iloc[0, 0], result.flow_vu.iloc[0, 0]) == pytest.approx((600, 60))
    assert (result.time_uv.iloc[0, 0], result.time_vu.iloc[0, 0]) == pytest.approx((1.15, 1 + 0.15 * 0.1**4))
    assert result.saturation.iloc[0, 0] == pytest.approx(1)


def test_road_capacity():
    graph = roads([(0, 1, 1.0, 1.0)] * 6, 2)
    graph.edges_gdf["highway"] = ["primary", "primary", "motorway", "residential", "service", "living_street"]
    graph.edges_gdf["lanes"] = ["3", None, None, "2", "1", "x"]
    result = iduedu.add_road_capacity(graph, {"living_street": 100})
    assert result.edges_gdf["capacity"].to_numpy() == pytest.approx([4500, 1500, 4000, 1200, np.nan, 100], nan_ok=True)
    assert graph.edges_gdf["capacity"].tolist() == [1.0] * 6
    graph.edges_gdf["oneway"], graph.edge_direction_column = [True, False, False, False, True, False], "oneway"
    assert iduedu.add_road_capacity(graph).edges_gdf["capacity"].iloc[3] == 600
    with pytest.raises(ValueError, match="positive"):
        iduedu.add_road_capacity(graph, {"primary": 0})
    with pytest.raises(ValueError, match="highway"):
        iduedu.add_road_capacity(roads([(0, 1, 1.0, 1.0)], 2))


def test_traffic_errors():
    graph, trips = roads([(0, 1, 1.0, 1.0)], 2), table((0, 1, "08:00", 1.0))
    for options, message in (
        ({"capacity": "nothing"}, "add_road_capacity"),
        ({"capacity": [1.0, 2.0]}, "one value per edge"),
        ({"capacity": [0.0]}, "positive"),
        ({"beta": 0.5}, "beta"),
        ({"max_iterations": 0}, "max_iterations"),
    ):
        with pytest.raises(ValueError, match=message):
            iduedu.assign_traffic(graph, trips, **options)


@pytest.mark.parametrize("form", ["column", "series", "array"])
def test_traffic_per_edge_bpr_parameters(form):
    graph = roads([(0, 1, 1.0, 50.0), (1, 2, 2.0, 50.0), (2, 3, 3.0, 50.0)])
    edges = graph.edges_gdf
    edges.index = [30, 10, 20]
    edges["alpha"], edges["beta"] = [0.5, 0.25, 0.0], [1.0, 3.0, 0.0]
    arguments = {
        "column": ("alpha", "beta"),
        "series": (edges["alpha"].sort_index(), edges["beta"].sort_index()),
        "array": (edges["alpha"].to_numpy(), edges["beta"].to_numpy()),
    }
    alpha, beta = arguments[form]
    result = iduedu.assign_traffic(graph, table((0, 3, "08:00", 100.0)), alpha=alpha, beta=beta)
    assert result.flow["08:00"].tolist() == pytest.approx([100.0, 100.0, 100.0])
    assert result.time_uv["08:00"].tolist() == pytest.approx([2.0, 6.0, 3.0])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"alpha": [0.1]}, "alpha must hold one value per edge"),
        ({"beta": np.array([4.0])}, "beta must hold one value per edge"),
        ({"alpha": [0.1, -0.1]}, "alpha must be non-negative"),
        ({"beta": [4.0, -1.0]}, "beta at least 1"),
        ({"beta": [4.0, 0.5]}, "beta at least 1"),
        ({"alpha": [0.0, 0.1], "beta": [0.0, 0.0]}, "beta at least 1"),
    ],
)
def test_invalid_traffic_per_edge_bpr_parameters(options, message):
    graph = roads([(0, 1, 1.0, 50.0), (1, 2, 2.0, 50.0)], 3)
    with pytest.raises(ValueError, match=message):
        iduedu.assign_traffic(graph, table((0, 2, "08:00", 100.0)), **options)


def test_constant_traffic_costs_with_large_flow_capacity_ratio():
    graph = roads([(0, 1, 0.0, 1e-100), (1, 2, 1.0, np.inf), (2, 3, 1.0, 1e-100), (0, 3, 1.0, 50.0)])
    result = iduedu.assign_traffic(
        graph, table((0, 3, "08:00", 100.0)), alpha=[0.15, 0.15, 0.0, 0.15], beta=[4.0, 4.0, 4.0, 4.0], gap=1e-6
    )
    assert result.convergence["gap"].iloc[0] <= 1e-6
    assert result.time_uv["08:00"].tolist() == pytest.approx([0.0, 1.0, 1.0, 2.0])
    assert (result.flow["08:00"].iloc[0] + result.flow["08:00"].iloc[3]) == pytest.approx(100.0)
