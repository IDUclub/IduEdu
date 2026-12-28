# IduEdu

[README на русском](https://github.com/IDUclub/IduEdu/blob/main/README_RU.md)

[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![PyPI version](https://img.shields.io/pypi/v/iduedu.svg)](https://pypi.org/project/iduedu/)
[![Tests and Coverage](https://github.com/IDUclub/IduEdu/actions/workflows/quality.yml/badge.svg)](https://github.com/IDUclub/IduEdu/actions/workflows/quality.yml)
[![Coverage](https://raw.githubusercontent.com/IDUclub/IduEdu/python-coverage-comment-action-data/badge.svg)](https://github.com/IDUclub/IduEdu/tree/python-coverage-comment-action-data)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![Docs](https://img.shields.io/badge/docs-latest-4aa0d5?logo=readthedocs)](https://iduclub.github.io/IduEdu/)
[![GitHub](https://img.shields.io/badge/GitHub-IDUclub%2FIduEdu-181717?logo=github)](https://github.com/IDUclub/IduEdu)

<p align="center">
<img src="https://raw.githubusercontent.com/IDUclub/IduEdu/main/docs/_static/iduedu_header.svg" alt="IduEdu logo banner" width="100%">
</p>

**IduEdu** is an open-source Python library for building and analysing multimodal city networks. It reads
OpenStreetMap from the Overpass API or a local `.osm.pbf` file and GTFS Schedule feeds, builds walk, drive, bike,
public-transport and intermodal graphs, and keeps them as `UrbanGraph` objects: GeoDataFrame tables of nodes and
edges with their geometry, CRS and travel times. Routing, matrices, accessibility and centralities run in a compiled
Rust core.

Start with the [first steps](https://iduclub.github.io/IduEdu/start.html) or the [documentation](https://iduclub.github.io/IduEdu/).
AI assistants can read [llms.txt](https://iduclub.github.io/IduEdu/llms.txt).

<p align="center">
<a href="https://iduclub.github.io/IduEdu/"><img src="https://raw.githubusercontent.com/IDUclub/IduEdu/main/docs/home/travel.webp" alt="Streets coloured by the time to reach them on foot and by public transport" width="49%"></a>
<a href="https://iduclub.github.io/IduEdu/"><img src="https://raw.githubusercontent.com/IDUclub/IduEdu/main/docs/home/bridge.webp" alt="Streets within a 20-minute walk before and after a footbridge is added" width="49%"></a>
</p>
<p align="center">Left: time from the black point on foot and by public transport. Right: a 20-minute walk (blue) and what a new footbridge adds to it (orange).</p>

## What it does

| Task | Functions | Guide |
| --- | --- | --- |
| OSM data from Overpass or a Geofabrik `.osm.pbf` cut to the territory | `use_pbf`, `download_osm_pbf`, `split_by_polygons` | [Data sources](https://iduclub.github.io/IduEdu/building/sources.html) |
| Points of interest, buildings, land use by OSM tags | `get_osm_features` | [OSM features](https://iduclub.github.io/IduEdu/building/features.html) |
| Walk, drive and bike graphs; cycling stress levels, kept OSM tags | `get_walk_graph`, `get_drive_graph`, `get_bike_graph` | [Street graphs](https://iduclub.github.io/IduEdu/building/streets.html) |
| Public transport from OSM routes, timed by a speed model per mode | `get_public_transport_graph`, `TransportRegistry` | [Public transport](https://iduclub.github.io/IduEdu/building/public_transport.html) |
| Public transport from GTFS feeds, waits from the timetable, several feeds merged | `get_gtfs_public_transport_graph`, `merge_gtfs_feeds` | [GTFS](https://iduclub.github.io/IduEdu/building/gtfs.html) |
| Walking and driving in one graph, with the time to reach and to park the car | `get_walk_drive_graph`, `join_walk_drive_graph` | [Street graphs](https://iduclub.github.io/IduEdu/building/streets.html) |
| Walking and public transport in one graph | `get_intermodal_graph`, `join_pt_walk_graph` | [Intermodal graphs](https://iduclub.github.io/IduEdu/building/intermodal.html) |
| Graph tables, validation, `.urbangraph` archives, NetworkX conversion | `UrbanGraph`, `read_urban_graph` | [UrbanGraph model](https://iduclub.github.io/IduEdu/graph/urban_graph.html) |
| Clipping, joins, components, scenario edits with bridges and junctions, gaps in footpaths, objects projected onto edges | `clip_urban_graph`, `resolve_graph_edits`, `find_network_gaps` | [Graph operations](https://iduclub.github.io/IduEdu/graph/operations.html) |
| Costs and routes from many sources, origin-destination matrices | `od_matrix`, `single_source_dijkstra` | [Shortest paths](https://iduclub.github.io/IduEdu/routing/shortest_paths.html) |
| One route by bidirectional search, A* or ALT; alternatives; k shortest routes | `shortest_path`, `k_shortest_paths` | [Point to point](https://iduclub.github.io/IduEdu/routing/point_to_point.html) |
| Routing by timetable on GTFS or OSM; depart at a time, arrive by a deadline, or average over a window | `generate_timetable`, `departure_time` / `arrival_time` in routing functions | [Timetable routing](https://iduclub.github.io/IduEdu/routing/timetable.html) |
| Length, density, junctions and directness by area or zone | `graph_stats`, `local_stats` | [Statistics](https://iduclub.github.io/IduEdu/analysis/statistics.html) |
| Nearest objects, sums and diversity of objects within a travel cost | `aggregate_objects`, `nearest_objects` | [Objects](https://iduclub.github.io/IduEdu/analysis/objects.html) |
| Reach, closeness, gravity and betweenness | `centrality`, `edge_betweenness` | [Centrality](https://iduclub.github.io/IduEdu/analysis/centrality.html) |
| Trips spread over destinations and summed on the edges | `assign_flows` | [Flows](https://iduclub.github.io/IduEdu/analysis/flows.html) |
| Realistic walks: a price for turns and courtyards, several routes per trip | `turn_cost`, `find_courtyards`, `route_spread` | [Realistic walks](https://iduclub.github.io/IduEdu/analysis/realistic_walks.html) |
| Walks, car traffic with jams and passengers in every vehicle by hour, from a table of trips | `assign_trips`, `assign_traffic` | [Trips by time of day](https://iduclub.github.io/IduEdu/analysis/trips.html) |
| Heights, grades and travel times that depend on the slope | `add_elevation`, `apply_grade_speed` | [Elevation](https://iduclub.github.io/IduEdu/analysis/elevation.html) |

Every topic has a notebook among the [examples](https://iduclub.github.io/IduEdu/examples/index.html) that opens in
Google Colab; all functions are listed in the [API reference](https://iduclub.github.io/IduEdu/api.html).

## Performance

IduEdu was compared with the Python tools commonly used for the same tasks on the same input data.
Street graphs are built **5–16 times faster than with OSMnx** and **2–19 times faster than with Pyrosm**, and take
**7–24 times less memory**. Origin-destination matrices are computed **3–25 times faster than with NetworKit** and
far faster than with igraph or rustworkx. Public-transport graphs from GTFS are built **3.5–7 times faster than
with peartree** with 1.6–2.7 times less memory.

![IduEdu against common Python tools](https://raw.githubusercontent.com/IDUclub/IduEdu/assets/performance_summary.png)

The protocol, the tables per city and the figures for every comparison are on the
[performance page](https://iduclub.github.io/IduEdu/performance.html).

## Installation

```bash
pip install iduedu
```

Python 3.11–3.14 on Linux, macOS and Windows. Wheels contain the compiled Rust core; building from source needs a
stable Rust toolchain (1.82 or newer). Extras: `iduedu[io]` for `.urbangraph` archives, `iduedu[elevation]` for
elevation rasters, `iduedu[examples]` for the example notebooks. NetworkX is optional and needed only by the
conversion helpers. Coming from 2.x: see [Upgrading to 3.0](https://iduclub.github.io/IduEdu/upgrading.html).

## Quickstart

A ready graph of one district, walking and public transport, without Overpass:

```python
import iduedu

graph = iduedu.load_example("graph")
nodes = graph.nodes_gdf.index
minutes, route = graph.shortest_path(nodes[0], nodes[-1])
```

For your own territory, build a graph from a Geofabrik extract. In the matrix call `buildings` and `schools` are your
own GeoDataFrames.

```python
import iduedu
from iduedu import get_4326_boundary, get_intermodal_graph

# Vasilyevsky Island district, Saint Petersburg (OSM relation 1114252), read from the Geofabrik extract
with iduedu.use_pbf(osm_id=1114252, region="northwestern-fed-district"):
    boundary = get_4326_boundary(osm_id=1114252)
    graph = get_intermodal_graph(territory=boundary, clip_by_territory=True)

graph.nodes_gdf, graph.edges_gdf  # GeoDataFrames; edges have u, v, geometry, length_meter, time_min

nodes = graph.nodes_gdf.index
cost, route = graph.shortest_path(nodes[0], nodes[-1], weight="time_min")  # minutes, node ids
edges = graph.path_to_edges(route)  # the edges of the route with their geometry

matrix = graph.od_matrix(gdf_origins=buildings, gdf_destinations=schools, cutoff=30)  # objects snap to nodes
```

Without the `with` block the same calls query the Overpass API. GTFS feeds go to
`get_gtfs_public_transport_graph("feed.zip", service_date=..., start_time=..., end_time=...)`. The Overpass
endpoint, response cache, historical OSM date and kept tags are set on the global `config` object, see the
[configuration guide](https://iduclub.github.io/IduEdu/configuration.html).

### What would a new footbridge change?

```python
import geopandas as gpd
import iduedu
from shapely.geometry import LineString

walk = iduedu.load_example("walk")
ends = [(345009, 6647144), (344970, 6647131)]  # metres, across the water
bridge = gpd.GeoDataFrame({"bridge": ["yes"]}, geometry=[LineString(ends)], crs=walk.crs)

changes, report = iduedu.resolve_graph_edits(walk, iduedu.GraphEdits(add=bridge), speed_kmh=5)
after = iduedu.apply_urban_graph_changes(walk, changes)

banks = gpd.GeoDataFrame(geometry=gpd.points_from_xy(*zip(*ends)), crs=walk.crs)
for graph in (walk, after):
    start, end = iduedu.nearest_nodes(graph, banks)
    print(graph.shortest_path(start, end)[0])  # 19.5 minutes before, 0.5 after
```

`report` lists the places to check on a map: a line that stops short of a street, crosses a motorway or repeats a
street. The levels, junctions and warnings are described in
[Graph operations](https://iduclub.github.io/IduEdu/graph/operations.html).

## Development

```bash
uv sync --all-groups   # builds the Rust extension
make test              # unit tests, no network
make lint
make docs
```

[CONTRIBUTING.md](https://github.com/IDUclub/IduEdu/blob/main/CONTRIBUTING.md) describes testing, Conventional Commits,
and releases.

## Contacts

- [NCCR](https://actcognitive.org/) - National Center for Cognitive Research
- [IDU](https://idu.itmo.ru/) - Institute of Design and Urban Studies
- [Natalya Chichkova](https://t.me/nancy_nat) - project manager
- [Danila Oleynikov (Donny)](https://t.me/ddonny_dd) - lead software engineer

## Acknowledgments

Реализовано при финансовой поддержке Фонда поддержки проектов Национальной технологической инициативы
в рамках реализации "дорожной карты" развития высокотехнологичного направления "Искусственный интеллект"
на период до 2030 года (Договор № 70-2021-00187)

This research is financially supported by the Foundation for National Technology Initiative's Projects
Support as a part of the roadmap implementation for the development of the high-tech field of Artificial
Intelligence for the period up to 2030 (agreement 70-2021-00187)

## License

IduEdu is distributed under the BSD 3-Clause License. See [LICENSE.txt](https://github.com/IDUclub/IduEdu/blob/main/LICENSE.txt) for details.

## Citing IduEdu

If you use IduEdu in research, please cite it. Citation metadata is kept in [`CITATION.cff`](https://github.com/IDUclub/IduEdu/blob/main/CITATION.cff); on
GitHub, **Cite this repository** in the repository sidebar copies it as APA or BibTeX. Publications describing
IduEdu will be listed below.

## Publications

_Coming soon..._
