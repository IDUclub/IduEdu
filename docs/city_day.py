"""A working day in central Saint Petersburg: walks, cars and passengers from one made-up table of trips.

    python docs/city_day.py                # pictures of docs/analysis/trips.rst into docs/home/, about three minutes
    python docs/city_day.py cars           # only the roads; "riders" is transport, "walks" prints the walks

The demand is an imitation: zones of 500 m with residents, jobs and shops guessed from the buildings, two kinds of
trips with their daily rhythm, a gravity model and a choice between walking, transport and the car. It shows how a
table of trips can be made and what comes out of it, not how the city really travels. The data are those of
``docs/home_maps.py``.
"""

import sys

import geopandas as gpd
import home_maps as maps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from scipy.spatial import cKDTree

import iduedu

ZONE = 500  # metres
HOURS = np.arange(6, 24)
PLACES = {"bus": 90, "trolleybus": 90, "tram": 170, "subway": 1200}
# What a transfer, waiting and walking feel like: values that fit the published loads of London.
FEEL = {"transfer_penalty": 5, "wait_weight": 1.5, "walk_weight": 2, "route_tolerance": 5}


def networks():
    """Walking, driving with road capacities, and transport with a timetable."""
    walk = iduedu.keep_largest_connected_component(maps.walk_graph())
    drive = iduedu.keep_largest_connected_component(maps.graph("drive", iduedu.get_drive_graph))
    transit = iduedu.generate_timetable(maps.graph("intermodal", iduedu.get_intermodal_graph), seed=1)
    return walk, iduedu.add_road_capacity(drive), transit


def nearest(nodes, points):
    tree = cKDTree(np.c_[nodes.geometry.x, nodes.geometry.y])
    return nodes.index.to_numpy()[tree.query(np.c_[points.x, points.y])[1]]


def make_zones(walk, drive, transit):
    """Squares with residents, jobs and shops, and their node in every network."""
    houses = maps.cached("homes", maps.read_homes, gpd.read_parquet, ".parquet")
    houses = houses[houses.geom_type.isin(["Polygon", "MultiPolygon"])]
    kind, middle = houses["building"], houses.representative_point()
    floors = pd.to_numeric(houses["levels"], errors="coerce").fillna(3).clip(1, 30)
    living = np.select([kind.isin(["apartments", "residential", "dormitory"]), kind.eq("yes")], [0.7, 0.35], 0.0)
    offices = ["office", "commercial", "retail", "industrial", "public", "hospital", "university", "school"]
    working = np.select([kind.isin(offices), kind.eq("yes")], [0.7, 0.2], 0.03)
    table = pd.DataFrame({"x": middle.x, "y": middle.y, "column": middle.x // ZONE, "row": middle.y // ZONE})
    table["residents"], table["jobs"] = houses.area * floors * living / 45, houses.area * floors * working / 45
    total = {"x": "median", "y": "median", "residents": "sum", "jobs": "sum"}
    zones = table.groupby(["column", "row"]).agg(total)
    shops = maps.features("shops", shop=True).representative_point()
    shops = pd.DataFrame({"column": shops.x // ZONE, "row": shops.y // ZONE}).value_counts()
    zones["shops"] = shops.reindex(zones.index).fillna(0)
    zones = zones[zones["residents"] + zones["jobs"] > 150].reset_index(drop=True)
    zones["walk"] = nearest(walk.nodes_gdf, zones)
    zones["drive"] = nearest(drive.nodes_gdf, zones)
    streets = transit.edges_gdf[transit.edges_gdf["type"].eq("walk")]
    zones["transit"] = nearest(transit.nodes_gdf.loc[np.unique(streets[["u", "v"]])], zones)
    return zones


def make_trips(zones, walk, drive, transit):
    """Tables ``origin, destination, departure, trips`` for walking, cars and transport."""

    def minutes(graph, name, **options):
        nodes = zones[name]
        return iduedu.od_matrix(graph, origin_nodes=nodes, destination_nodes=nodes, **options).to_numpy(float)

    on_foot = minutes(walk, "walk", weight="length_meter") / 75
    by_car = minutes(drive, "drive", weight="time_min") * 1.4 + 8
    by_transit = minutes(transit, "transit", weight="time_min", departure_time="08:30")
    best = np.minimum(np.minimum(on_foot, by_transit), by_car + 5)

    def gravity(leaving, attraction, beta):
        pull = attraction.to_numpy() * np.exp(-beta * best)
        return leaving.to_numpy()[:, None] * pull / pull.sum(axis=1, keepdims=True)

    def around(hour, spread):
        share = np.exp(-0.5 * ((HOURS + 0.5 - hour) / spread) ** 2)
        return share / share.sum()

    to_work = gravity(zones["residents"] * 0.42, zones["jobs"], 0.05)
    to_shop = gravity(zones["residents"] * 0.6, zones["shops"] + 1, 0.12)
    rhythm = [(to_work, around(8.4, 0.9)), (to_work.T, around(18.3, 1.3))]
    rhythm += [(to_shop, around(14, 3.5)), (to_shop.T, around(16, 3.5))]

    # The quicker a way of travelling, the more people choose it.
    appeal = np.stack([1.0 - 0.13 * on_foot, -0.07 * by_car - 1.1, -0.07 * by_transit])
    appeal = np.where(np.isfinite(appeal), appeal, -99.0)
    chosen = np.exp(appeal - appeal.max(axis=0))
    chosen /= chosen.sum(axis=0)
    tables = {}
    for name, share, people in zip(("walk", "drive", "transit"), chosen, (1, 1.2, 1)):
        nodes, parts = zones[name].to_numpy(), []
        for position, hour in enumerate(HOURS):
            trips = sum(matrix * part[position] for matrix, part in rhythm) * share / people
            origin, destination = np.nonzero((trips > 0.02) & ~np.eye(len(zones), dtype=bool))
            parts.append(
                pd.DataFrame(
                    {
                        "origin": nodes[origin],
                        "destination": nodes[destination],
                        "departure": f"{hour:02d}:00",
                        "trips": trips[origin, destination],
                    }
                )
            )
        tables[name] = pd.concat(parts, ignore_index=True)
    return tables


def save(name):
    path = maps.FOLDER / f"{name}.webp"
    plt.savefig(path, facecolor=maps.LAND, pil_kwargs={"quality": 80, "method": 6})
    plt.close()
    print(path)


def map_of_load(edges, column, width):
    """Streets or lines from free (green) to full (red); the fullest on top."""
    ax = maps.base_map((347900, 6647900), 8800)
    maps.draw(ax, maps.walk_graph().edges_gdf, color=maps.STREET, linewidth=0.3, zorder=2)
    edges = edges.sort_values(column)
    maps.draw(ax, edges, color="white", linewidth=width + 1.4, zorder=3)
    maps.draw(ax, edges, column=column, cmap="RdYlGn_r", norm=Normalize(0, 1), linewidth=width, zorder=4)


def day_of_routes(transit, loads, count=14):
    """The fullest routes, hour by hour: the share of places taken on the busiest section."""
    names = transit.routes["mode"].astype(str) + " " + transit.routes["ref"].astype(str)
    loads = loads.reset_index()
    loads["route"] = loads["route_key"].map(names)
    table = loads.groupby(["route", "period"])["load"].max().unstack()[[f"{hour:02d}:00" for hour in HOURS]]
    table = table.loc[table.sum(axis=1).nlargest(count).index]
    figure, ax = plt.subplots(figsize=(14, 7.4), dpi=100, facecolor=maps.LAND)
    ax.imshow(table, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    for row, column in np.argwhere(table.notna().to_numpy()):
        value = table.iat[row, column]
        ink = "white" if value > 0.85 or value < 0.12 else maps.INK
        ax.text(column, row, f"{value:.0%}", ha="center", va="center", color=ink, fontsize=11)
    ax.set_xticks(range(len(HOURS)), HOURS, fontsize=13)
    ax.set_yticks(range(len(table)), table.index, fontsize=13)
    ax.set_xticks(np.arange(len(HOURS)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(table)) - 0.5, minor=True)
    ax.grid(which="minor", color=maps.LAND, linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    figure.tight_layout()


def main(parts):
    walk, drive, transit = networks()
    zones = make_zones(walk, drive, transit)
    trips = make_trips(zones, walk, drive, transit)
    print({name: round(table["trips"].sum()) for name, table in trips.items()}, "trips,", len(zones), "zones,", end=" ")
    print(round(zones["residents"].sum()), "residents")

    if "cars" in parts:
        cars = iduedu.assign_traffic(drive, trips["drive"])
        print(cars.convergence.T)
        busy = drive.edges_gdf.assign(load=cars.saturation["08:00"])
        map_of_load(busy[busy["load"].notna()], "load", 2.4)
        save("cars")

    if "riders" in parts:
        riders = iduedu.assign_trips(transit, trips["transit"], **FEEL, vehicle_capacity=PLACES, crowding=1.8)
        for hour in (8, 13):
            legs = riders.vehicles[riders.vehicles["departure_min"] // 60 == hour]
            now = legs.groupby("edge")[["passengers", "places"]].sum()
            lines = transit.edges_gdf.loc[now.index].assign(load=now["passengers"] / now["places"])
            map_of_load(lines, "load", 2.8)
            save(f"riders_{hour:02d}")
        loads = riders.route_loads()
        day_of_routes(transit, loads)
        save("riders_day")
        loads = loads.groupby(["mode", "period"])[["passengers", "places"]].sum()
        print((loads["passengers"] / loads["places"]).unstack(0).round(2))

    if "walks" in parts:
        walks = iduedu.assign_trips(walk, trips["walk"], weight="length_meter", turn_cost=10)
        print(walks.flow.sum().round())


if __name__ == "__main__":
    main(sys.argv[1:] or ["cars", "riders", "walks"])
