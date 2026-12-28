# IduEdu

> IduEdu is an open-source Python library that builds street, cycling, public transport and intermodal networks of a city from OpenStreetMap and GTFS, routes on them and measures them: travel-time (OD) matrices, shortest paths, routing by timetable, accessibility, centrality, flows. Graphs are GeoDataFrames; the algorithms run in a compiled Rust extension.

Current version: {version}. Install: `pip install iduedu` (Python 3.11–3.14; Linux, macOS, Windows; wheels need no compiler). License: BSD-3-Clause.

Notes for writing code:

- Import every function from the top level: `from iduedu import get_walk_graph`.
- A graph is an `iduedu.UrbanGraph`, not a NetworkX graph: `graph.nodes_gdf` and `graph.edges_gdf` are GeoDataFrames in a local metric CRS. Convert with `urban_graph2nx_graph` and `nx_graph2urban_graph` (NetworkX is an optional dependency).
- Edge costs are `length_meter` (metres) and `time_min` (minutes, the default weight).
- Builders take keyword arguments: `osm_id` (an OSM relation id) or `territory` (a shapely polygon in EPSG:4326 or a GeoDataFrame with a CRS).
- Speeds are metres per minute: 5 km/h is `5 * 1000 / 60`.
- `od_matrix` returns a pandas DataFrame with sparse columns; unreachable pairs are `inf`. Use `.sparse.to_dense()` for a dense table.
- Names from versions before 3.0, such as `single_source_dijkstra_path_length`, no longer exist. See [Upgrading to 3.0](https://iduclub.github.io/IduEdu/upgrading.html).
- Parameters renamed in 3.10: `origins_nodes` is `origin_nodes`, `objects_gdf` is `gdf_objects`, `graph_gdf` is `graph`.
- Isochrones, service provision, visibility, noise and insolation are in [ObjectNat](https://iduclub.github.io/ObjectNat/llms.txt), which works on IduEdu graphs.

## Tasks and functions

| Task | Function |
|---|---|
| Walking network of a city from OpenStreetMap | `get_walk_graph` |
| Driving network with speed limits and one-way streets | `get_drive_graph` |
| Cycling network with level of traffic stress | `get_bike_graph` |
| One street network for all modes, and the graph of one mode from it | `get_street_graph`, `mode_graph` |
| Trips that combine walking and driving, with the time to park | `get_walk_drive_graph`, `join_walk_drive_graph` |
| Bus, tram, subway and train network from OpenStreetMap routes | `get_public_transport_graph` |
| Speeds and waiting times of transport modes | `TransportRegistry`, `TransportSpec` |
| Public transport network from a GTFS feed | `get_gtfs_public_transport_graph` |
| Merge GTFS feeds and drop routes repeated across feeds | `merge_gtfs_feeds`, `deduplicate_across_feeds` |
| Walking and public transport in one graph, door to door | `get_intermodal_graph`, `join_pt_walk_graph` |
| Timetable for a network without GTFS | `generate_timetable` |
| Edges and stops of a transit route, routes in an area | `route_edges`, `route_stops`, `routes_in_area` |
| Shops, schools, buildings or land use from OSM as a GeoDataFrame | `get_osm_features` |
| Ready example data without downloads from Overpass | `load_example` |
| Boundary polygon of a territory | `get_4326_boundary` |
| Read OSM from a local file instead of Overpass | `use_pbf`, `PbfSource`, `snapshot_time` |
| Download an .osm.pbf extract from Geofabrik | `download_osm_pbf`, `download_geofabrik_region`, `find_geofabrik_region`, `geofabrik_regions` |
| Cut a regional .osm.pbf into cities | `split_by_polygons` |
| Travel time or distance matrix between origins and destinations | `od_matrix`, `iter_od_matrix` |
| Travel times and paths from one source | `single_source_dijkstra`, `single_source_dijkstra_path`, `ShortestPathResult` |
| Travel times from many sources, or to the nearest of them | `dijkstra_parallel`, `multi_source_dijkstra`, `multi_source_dijkstra_nearest_source` |
| Fastest route between two points, alternatives, k shortest routes | `shortest_path`, `alternative_paths`, `k_shortest_paths` |
| Edges of a route for a map | `path_to_edges` |
| Nearest school, stop or shop along the network | `nearest_objects` |
| Number or sum of services within a travel time (accessibility) | `aggregate_objects` |
| Diversity of land use or services around places | `diversity` |
| Closeness, reach, gravity and betweenness centrality | `centrality`, `edge_betweenness` |
| Pedestrian or car flows on streets | `assign_flows` |
| Realistic walks: courtyards, unpleasant streets, turns, several routes per trip | `find_courtyards`, `add_felt_cost`, `assign_flows` |
| Walks, car traffic with congestion and passengers in vehicles by hour, from an origin-destination table | `assign_trips`, `assign_traffic`, `add_road_capacity`, `TripFlows` |
| Connect groups of nodes at a low total cost (group Steiner tree) | `steiner_tree`, `steiner_tree_csr`, `SteinerTree`, `group_distances_csr` |
| Length, density and junctions of a network, by zone too | `graph_stats`, `edge_stats`, `transport_stats`, `local_stats`, `streets_per_node`, `unique_segments` |
| Route distance against straight-line distance | `route_directness` |
| Heights, street grades and travel times on slopes | `add_elevation`, `apply_grade_speed` |
| Graph object: node and edge tables, checks | `UrbanGraph`, `validate_graph` |
| Save and load a graph | `write_urban_graph`, `read_urban_graph` |
| Graph node or edge nearest to buildings or services | `nearest_nodes`, `nearest_edges` |
| Insert buildings or services into a graph | `project_objects2urban_graph`, `apply_urban_graph_changes`, `UrbanGraphChanges` |
| Scenario or graph editor: new, closed or changed streets, junctions and bridges, places to check | `GraphEdits`, `resolve_graph_edits` |
| Footpaths that stop short of a nearby street | `find_network_gaps`, `close_network_gaps` |
| Clip, subset and join graphs | `clip_urban_graph`, `subgraph_by_nodes`, `join_urban_graphs` |
| Stable node ids from coordinates | `relabel_urban_graph`, `coordinate_node_ids` |
| Simplify a graph and merge complex junctions | `simplify_graph`, `simplify_multiedges`, `consolidate_intersections` |
| Directed and undirected versions of a graph | `to_directed`, `to_undirected` |
| Connected components | `connected_components`, `strongly_connected_components`, `weakly_connected_components`, `number_connected_components`, `number_strongly_connected_components`, `number_weakly_connected_components`, `largest_component`, `largest_connected_component`, `largest_strongly_connected_component`, `largest_weakly_connected_component`, `keep_largest_connected_component` |
| Convert to and from NetworkX | `urban_graph2nx_graph`, `nx_graph2urban_graph` |
| Helpers for NetworkX graphs | `clip_nx_graph`, `gdf2graph`, `graph2gdf`, `keep_largest_nx_component`, `reproject_graph`, `read_gml`, `write_gml` |
| Classes of OSM highways | `HighwayType` |

## Building graphs

{building}

## Graph model, routing and analysis

{graph}

## Example notebooks

{examples}

## More

- [All pages, signatures and docstrings in one file](https://iduclub.github.io/IduEdu/llms-full.txt)
- [Function index](https://iduclub.github.io/IduEdu/api.html)
- [Configuration](https://iduclub.github.io/IduEdu/configuration.html): OSM source, cache, Overpass server, logging
- [Performance](https://iduclub.github.io/IduEdu/performance.html): comparison with other libraries
- [Upgrading to 3.0](https://iduclub.github.io/IduEdu/upgrading.html): removed functions and their replacements
- [Source code](https://github.com/IDUclub/IduEdu)
- [PyPI](https://pypi.org/project/iduedu/)
- [ObjectNat](https://iduclub.github.io/ObjectNat/): isochrones, service provision, visibility, noise and insolation on IduEdu graphs
