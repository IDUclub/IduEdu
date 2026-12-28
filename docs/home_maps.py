"""Maps of the main page: the islands of central Saint Petersburg measured by six functions.

    python docs/home_maps.py                 # all maps into docs/home/, about a minute after the first run
    python docs/home_maps.py bridge travel   # only these

The first run downloads the Geofabrik extract of the Northwestern Federal District (about 650 MB); the graphs and the
background are cached in ``.iduedu_cache/home``. The colour scales and their limits are repeated under the maps: see
``docs/index.rst`` and ``docs/_static/home.css``.
"""

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import ListedColormap, Normalize, PowerNorm

import iduedu
from iduedu import GraphEdits, apply_urban_graph_changes, resolve_graph_edits

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "docs" / "home"
CACHE = ROOT / ".iduedu_cache" / "home"
CRS = 32636
AREA = (342500, 6643800, 353500, 6652800)  # metres; wider than any map, so that routes may leave the frame
LAND, WATER, ROOF, STREET, INK = "#f7f6f3", "#cfdfe8", "#e6e3dd", "#d3cfc7", "#1c1c1c"

config = iduedu.config
config.set_enable_tqdm(False)
territory = gpd.GeoSeries([shapely.box(*AREA)], crs=CRS)


def cached(name, build, read, suffix):
    path = CACHE / f"{name}{suffix}"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with iduedu.use_pbf(iduedu.download_geofabrik_region("northwestern-fed-district")):
            result = build()
        result.write(path) if suffix == ".urbangraph" else result.to_parquet(path)
    return read(path)


def graph(name, builder, **kwargs):
    return cached(name, lambda: builder(territory=territory, **kwargs), iduedu.read_urban_graph, ".urbangraph")


def features(name, **tags):
    def build():
        found = iduedu.get_osm_features(territory=territory, tags=tags)
        return found[["geometry"]].to_crs(CRS)

    return cached(name, build, gpd.read_parquet, ".parquet")


def walk_graph():
    return graph("walk", iduedu.get_walk_graph)


def transit_graph():
    return graph("transit", iduedu.get_public_transport_graph)


def read_homes():
    found = iduedu.get_osm_features(territory=territory, tags={"building": True}).to_crs(CRS)
    table = found[["geometry", "building", "building:levels"]].rename(columns={"building:levels": "levels"})
    return table.astype({"building": str, "levels": str})


def sea():
    """The parts of the area to the right of the coastline, which OSM draws with the land on its left."""
    coast = features("coastline", natural="coastline")
    frame = shapely.box(*AREA)
    lines = shapely.line_merge(shapely.union_all(coast.geometry.values))
    parts = shapely.get_parts(shapely.polygonize([shapely.union_all([lines.intersection(frame), frame.boundary])]))
    right, left = (
        shapely.union_all(shapely.buffer(coast.geometry.values, side, single_sided=True)) for side in (-5, 5)
    )
    wet = [part for part in parts if part.intersection(right).area > part.intersection(left).area]
    return gpd.GeoSeries(wet, crs=CRS)


def base_map(center, width, roofs=False):
    """A frame of `width` metres around `center`, water and, on close maps, buildings."""
    height = width / 1.6
    x, y = center
    figure = plt.figure(figsize=(14, 8.75), dpi=100, facecolor=LAND)
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set(xlim=(x - width / 2, x + width / 2), ylim=(y - height / 2, y + height / 2), aspect="equal")
    ax.set_axis_off()
    water = features("water", natural="water")
    water[water.geom_type.isin(["Polygon", "MultiPolygon"])].plot(ax=ax, color=WATER, zorder=1, aspect=None)
    sea().plot(ax=ax, color=WATER, zorder=1, aspect=None)
    if roofs:
        buildings = features("buildings", building=True)
        buildings.cx[x - width / 2 : x + width / 2, y - height / 2 : y + height / 2].plot(
            ax=ax, color=ROOF, linewidth=0, zorder=2, aspect=None
        )
    return ax


def draw(ax, edges, **style):
    edges = edges[~edges.geometry.is_empty & (edges.geom_type != "Point")]
    edges.plot(ax=ax, capstyle="round", aspect=None, **style)


def draw_point(ax, x, y):
    ax.scatter([x], [y], color=INK, edgecolor="white", linewidth=2, s=170, zorder=9)


def node_at(network, x, y):
    return iduedu.nearest_nodes(network, gpd.GeoDataFrame(geometry=[shapely.Point(x, y)], crs=CRS)).iloc[0]


def edge_values(network, by_node):
    """Mean of the values at the two ends of every edge."""
    edges = network.edges_gdf
    return (edges["u"].map(by_node).to_numpy(float) + edges["v"].map(by_node).to_numpy(float)) / 2


def travel():
    network = graph("intermodal", iduedu.get_intermodal_graph)
    start = (346640, 6647420)
    minutes = iduedu.single_source_dijkstra(network, node_at(network, *start), output="distances")
    edges = network.edges_gdf.assign(value=edge_values(network, minutes))
    streets = edges[edges["type"].eq("walk") & np.isfinite(edges["value"])].sort_values("value", ascending=False)
    ax = base_map((346500, 6647150), 7600)
    draw(ax, streets, column="value", cmap="viridis", norm=Normalize(0, 45), linewidth=1.1, zorder=3)
    draw_point(ax, *start)


def routes():
    network = graph("transit", iduedu.get_public_transport_graph)
    ax = base_map((347900, 6647900), 8800)
    draw(ax, walk_graph().edges_gdf, color=STREET, linewidth=0.35, zorder=2)
    colors = {"bus": "#2a78d6", "trolleybus": "#1baf7a", "tram": "#e40035", "subway": "#4a3aa7"}
    for order, (mode, color) in enumerate(colors.items()):
        lines = network.edges_gdf[network.edges_gdf["type"].eq(mode)]
        draw(ax, lines, color="white", linewidth=3.6 + order * 0.5, zorder=3 + order)
        draw(ax, lines, color=color, linewidth=1.8 + order * 0.5, zorder=3.5 + order)


def flows():
    """Walks from homes to shops and stops, with turns and courtyards that people avoid."""
    network, drive, transit = walk_graph(), graph("drive", iduedu.get_drive_graph), transit_graph()
    buildings = cached("homes", read_homes, gpd.read_parquet, ".parquet")
    buildings = buildings[buildings.geom_type.isin(["Polygon", "MultiPolygon"])]

    def at_nodes(points, amount):
        found = iduedu.nearest_nodes(network, gpd.GeoDataFrame(geometry=points.values, crs=CRS))
        total = pd.Series(np.asarray(amount, dtype=float)).groupby(np.asarray(found)).sum()
        return total.reindex(network.nodes_gdf.index).fillna(0)

    homes = buildings[buildings["building"].isin(["apartments", "residential", "house", "dormitory", "yes"])]
    levels = pd.to_numeric(homes["levels"], errors="coerce").fillna(3).clip(1, 30)
    people = at_nodes(homes.representative_point(), homes.area * levels)
    people = people[people > 0]
    shop = features("shops", shop=True).representative_point()
    stop = transit.nodes_gdf
    stop = stop[stop["type"].isin(["platform", "subway_entry_exit", "subway_entry"])].geometry
    goals = at_nodes(shop, np.ones(len(shop))) + 5 * at_nodes(stop, np.ones(len(stop)))

    felt = iduedu.add_felt_cost(network, courtyards=iduedu.find_courtyards(network, buildings, streets=drive))
    load = iduedu.assign_flows(
        felt,
        source_nodes=people.index,
        source_flows=people,
        node_weights=goals,
        decay="exp",
        beta=1 / 400,
        cutoff=1500,
        weight="felt_cost",
        turn_cost=10,
        route_spread=3,
        max_workers=4,
    )
    edges = network.edges_gdf.assign(value=load["flow"].to_numpy()).sort_values("value")
    ax = base_map((347100, 6648000), 3800, roofs=True)
    norm = PowerNorm(0.5, 0, edges.cx[345200:349000, 6646800:6649200]["value"].quantile(0.995))
    draw(
        ax,
        edges,
        column="value",
        cmap="inferno_r",
        norm=norm,
        linewidth=0.5 + 5.5 * np.asarray(norm(edges["value"].clip(upper=norm.vmax))),
        zorder=3,
    )


def shops():
    network = walk_graph()
    places = features("shops", shop=True)
    places = places.set_geometry(places.representative_point())
    nodes = network.nodes_gdf[["geometry"]]
    count = iduedu.aggregate_objects(network, 10, gdf_origins=nodes, gdf_objects=places, weight="time_min").iloc[:, 0]
    edges = network.edges_gdf.assign(value=edge_values(network, count)).sort_values("value")
    ax = base_map((347350, 6648300), 5600)
    draw(ax, edges, column="value", cmap="RdYlGn", norm=Normalize(0, 400), linewidth=1.6, zorder=3)


BRIDGE = [(346616, 6649897), (346673, 6650092)]
HOME = (346673, 6650092)


def bridge():
    network = walk_graph()
    line = gpd.GeoDataFrame({"bridge": ["yes"]}, geometry=[shapely.LineString(BRIDGE)], crs=CRS)
    changes, _report = resolve_graph_edits(network, GraphEdits(add=line), tolerance=5, speed_kmh=5)
    after = apply_urban_graph_changes(network, changes)
    start = node_at(network, *HOME)
    edges = network.edges_gdf
    was, now = (iduedu.single_source_dijkstra(g, start, output="distances", cutoff=20).index for g in (network, after))
    reached = edges["u"].isin(was) & edges["v"].isin(was)
    added = edges["u"].isin(now) & edges["v"].isin(now) & ~reached
    print("km reached and added:", *(round(edges.length[part].sum() / 1000) for part in (reached, added)))
    ax = base_map((346523, 6649592), 5000)
    draw(ax, edges[~reached & ~added], color=STREET, linewidth=0.8, zorder=2)
    draw(ax, edges[reached], color="#137aa3", linewidth=1.8, zorder=3)
    draw(ax, edges[added], color="#e07b00", linewidth=1.8, zorder=3)
    draw(ax, line, color="white", linewidth=11, zorder=7)
    draw(ax, line, color="#e40035", linewidth=6, zorder=8)
    draw_point(ax, *HOME)


def cycling():
    network = graph("bike", iduedu.get_bike_graph)
    ax = base_map((347600, 6647700), 5000)
    edges = network.edges_gdf.sort_values("lts")
    colors = ListedColormap(["#1a9850", "#91c65a", "#f59d56", "#c0252c"])
    width = edges["lts"].map({1: 2.6, 2: 0.9, 3: 1.9, 4: 1.9})
    draw(ax, edges, column="lts", cmap=colors, norm=Normalize(0.5, 4.5), linewidth=width, zorder=3)


MAPS = {"travel": travel, "routes": routes, "bridge": bridge, "flows": flows, "shops": shops, "cycling": cycling}

if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    for name in sys.argv[1:] or MAPS:
        MAPS[name]()
        plt.savefig(FOLDER / f"{name}.webp", facecolor=LAND, pil_kwargs={"quality": 80, "method": 6})
        plt.close()
        print(FOLDER / f"{name}.webp")
