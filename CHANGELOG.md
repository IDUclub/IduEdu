# CHANGELOG

<!-- version list -->

## v3.12.0 (2027-01-02)

### Features

- Turn costs in graph methods, examples for every function, independent object projection
  ([#58](https://github.com/IDUclub/IduEdu/pull/58),
  [`ffb6f50`](https://github.com/IDUclub/IduEdu/commit/ffb6f5099aefc0dcc8a51873ba110ddbb9e63378))

Runnable examples for every public function, a fix of object projection, and turn costs in the
  methods of `UrbanGraph`.

**Fix: an added object no longer moves its neighbours.** When objects are projected onto a graph,
  those on one street edge shared a node if they were within a 10 m step of each other, so the route
  of a building could change after another building was added (61.0 m alone, 73.4 m with a neighbour
  in the reported case). Objects now share a node only when their projections coincide to 1 mm.
  Distances and times from objects change slightly. For the 168,886 buildings of Saint Petersburg,
  the graph gets 1.8% more nodes, and the projection takes as long as before.

**Turn costs in graph methods.** `UrbanGraph.shortest_path`, `alternative_paths`, and `od_matrix`
  accept `turn_cost` and `turn_angle`. `UrbanGraph.edge_betweenness` also accepts `route_spread` and
  `route_samples`. Until now only the functions of the same names had them. A test compares the
  options of every method with its function.

**Examples.** Every public function and every method of the main classes has an example in its
  description, and a test runs them all. Seven new notebooks cover trips by hour, pedestrian flows,
  Steiner trees, transit routes, OSM features, street networks, and network clean-up. The Russian
  translation is complete.


## v3.11.0 (2026-12-28)

### Features

- Trips by hour for walks, cars and transit, realistic walks, new documentation site
  ([#57](https://github.com/IDUclub/IduEdu/pull/57),
  [`6abf450`](https://github.com/IDUclub/IduEdu/commit/6abf450b16643f468156d01ff91f7a482d8d1a48))

Trips of people and cars on the network, walks closer to how people walk, and a new documentation
  site.

**Trips by the hour (experimental).** `assign_trips` puts a table of trips (origin, destination,
  departure, number) on a walk or transit network and returns the flows per period. With a timetable
  it returns the load of every vehicle, with felt waiting and walking minutes, near-equal routes,
  crowding, and full vehicles. `assign_traffic` finds the user equilibrium of car trips with
  congestion, and `add_road_capacity` gives roads a capacity by class. The kernels are written in
  Rust.

**Checked against published data.** Car flows match the published equilibria of test networks. Rail
  loads were compared with London (NUMBAT 2019), and trams, buses, cars, and pedestrians with Zurich
  counts of 2017. The results and their limits are on the page "Trips by time of day".

**Realistic walks.** Routes, matrices, betweenness, and flows accept a price for turns (`turn_cost`,
  `turn_angle`). `route_spread` spreads people over near-equal routes, `find_courtyards` finds ways
  through courtyards, and `add_felt_cost` adds factors for street classes. All of them are off by
  default.

**Fixes.** Roads for buses only (`highway=busway`) no longer enter the drive graphs. Reading a GTFS
  calendar no longer raises a deprecation warning with NumPy 2.6.

**Documentation.** The site has a new home page with maps, a page of first steps, a language switch
  in the header, new method pages for trips and realistic walks, and a footbridge example. The
  README is available in Russian. All pages, function descriptions, and notebooks were edited for
  clarity, several outdated statements were corrected, and the Russian translation follows the new
  text.


## v3.10.0 (2026-12-26)

### Continuous Integration

- Stop running the tests on macOS ([#55](https://github.com/IDUclub/IduEdu/pull/55),
  [`111da9b`](https://github.com/IDUclub/IduEdu/commit/111da9b9f83ccbe13b07fbb57f8f62d61fdaf349))

Hosted macOS arm64 runners are often unavailable and held up pull requests. The macOS wheels are
  still built on Linux and published.

- **release**: Build the macOS wheels on Linux with Zig
  ([#53](https://github.com/IDUclub/IduEdu/pull/53),
  [`05630f5`](https://github.com/IDUclub/IduEdu/commit/05630f5f3388aeaf695f858b18ebf808dcf58bb8))

Hosted macOS runners are often unavailable and stopped releases; both macOS wheels are
  cross-compiled on Linux.

### Documentation

- Sitemap, llms.txt and page descriptions; bundled OSM extract for network tests
  ([#54](https://github.com/IDUclub/IduEdu/pull/54),
  [`4449499`](https://github.com/IDUclub/IduEdu/commit/44494990e86bba8b9c489bdb34ef46a1804dd12a))

Page descriptions, sitemap.xml and llms.txt for search engines and AI assistants. Network tests read
  the OSM extract in tests/data when Overpass does not answer.

### Features

- Graph editor core, network gaps, example data, Colab notebooks and consistent parameter names
  ([#56](https://github.com/IDUclub/IduEdu/pull/56),
  [`7796410`](https://github.com/IDUclub/IduEdu/commit/77964107487cbe0cdc0cdcb2b1458d8a36c1e95b))

Scenario edits split crossings by level and return a report of places to check; find_network_gaps
  and close_network_gaps; load_example; old parameter names still work with a FutureWarning until
  4.0.


## v3.9.0 (2026-12-22)

### Continuous Integration

- Skip tests on main that the pull request already ran on the same files
  ([#51](https://github.com/IDUclub/IduEdu/pull/51),
  [`f7fd977`](https://github.com/IDUclub/IduEdu/commit/f7fd97716216955d741cc925fd10e0144789b493))

A push to main skips the Rust job and the compatibility matrix when the merged pull request's last
  run succeeded on the same tree; the coverage job always runs.

### Features

- Walk-drive graphs for trips that combine walking and driving
  ([#52](https://github.com/IDUclub/IduEdu/pull/52),
  [`c89340c`](https://github.com/IDUclub/IduEdu/commit/c89340c8b21a0ea3db5d456f0f751db631e366dc))

get_walk_drive_graph and join_walk_drive_graph keep walking and driving as two layers joined by
  car_access and parking edges with their own times. Objects are matched to the walking layer only.


## v3.8.0 (2026-12-17)

### Continuous Integration

- **release**: Manual run can publish without PyPI attestations while Sigstore is down
  ([#49](https://github.com/IDUclub/IduEdu/pull/49),
  [`68dd3d5`](https://github.com/IDUclub/IduEdu/commit/68dd3d5199879a7c4e9ad22f063e52240c36fa47))

The manual run gets an attestations input, on by default; automatic runs always sign.

### Features

- Group Steiner forests and group-to-group costs; faster OD tables with repeated nodes
  ([#50](https://github.com/IDUclub/IduEdu/pull/50),
  [`1f2b197`](https://github.com/IDUclub/IduEdu/commit/1f2b19731bcf0cc49b9b0144d1129aaf8885bbf0))

steiner_tree, steiner_tree_csr and UrbanGraph.steiner_tree connect groups of nodes with Mehlhorn's
  2-approximation in one multi-source search; group_distances_csr gives bounded costs and routes
  between groups on any directed sparse matrix. od_matrix assembles tables with repeated origins or
  destinations on the unique nodes and copies them, with the same result.


## v3.7.0 (2026-12-11)

### Features

- Faster multi-source searches: shared window searches, batched neighbouring sources, contraction
  hierarchy for OD tables ([#48](https://github.com/IDUclub/IduEdu/pull/48),
  [`aa46f8f`](https://github.com/IDUclub/IduEdu/commit/aa46f8fc4f589c8e9d2dc77d1a1a7ee00d4f7bc8))

Window searches share one kernel run per window, neighbouring sources are searched in batches of 4
  or 8, the Dijkstra state is packed into one word per node, and od_matrix/iter_od_matrix take
  method="ch" (contraction hierarchy). The docs site is deployed right after a push to main that
  changes docs or code.


## v3.6.2 (2026-12-09)

### Bug Fixes

- One summary line instead of a warning per clipped OSM route; configure_logging keeps out of
  application sinks ([#47](https://github.com/IDUclub/IduEdu/pull/47),
  [`61c9289`](https://github.com/IDUclub/IduEdu/commit/61c92890daeaa9dcd46e20a0abc88ba1a3d3d1a4))

generate_timetable warned once per OSM route with no travel edges or with several pieces. On a graph
  clipped by territory both are ordinary: a route with one stop inside keeps only its boarding
  edges, a route that leaves and re-enters keeps separate pieces (Vasilyevsky Island: nine warnings
  for bus 10 and 191, trolleybus 7, subway line 4 and the tourist tram). Per-route messages are now
  DEBUG with one INFO summary.

configure_logging re-added a sink for other packages after the application had removed every sink
  (ObjectNat does on import), printing their messages twice. The docstring explains that an
  application sink without a filter also prints IduEdu messages, and how to filter them.


## v3.6.1 (2026-12-09)

### Bug Fixes

- Window mean and percentiles with a cutoff keep targets with one slow departure
  ([#46](https://github.com/IDUclub/IduEdu/pull/46),
  [`09031b7`](https://github.com/IDUclub/IduEdu/commit/09031b736a1272487fb7d808c71f74791080f994))

The mean and the percentiles of a departure or arrival window run their searches without the cutoff
  and apply it to the statistic; min and max keep cutting each search.


## v3.6.0 (2026-12-09)

### Documentation

- Performance of 3.x with figures, README rewritten
  ([#44](https://github.com/IDUclub/IduEdu/pull/44),
  [`f422d3b`](https://github.com/IDUclub/IduEdu/commit/f422d3bd2139d5d8c84885c846185717a6b62b8a))

The performance page compares IduEdu 3.4.0 with OSMnx and Pyrosm (street graphs), NetworKit, igraph
  and rustworkx (OD matrices) and peartree (GTFS): setup, tables per city and four figures drawn
  from the median tables in docs/figures/benchmarks. The README is condensed: a table of tasks
  linking the guides, the performance summary with one overview figure, installation and a short
  quickstart.

### Features

- Routing on timetables, OSM headway model ([#45](https://github.com/IDUclub/IduEdu/pull/45),
  [`a8ef149`](https://github.com/IDUclub/IduEdu/commit/a8ef149bfe10cfc64ca32d3d2a4f7cdaa67276b0))

* feat: routing on timetables, OSM headway model; get_osm_features repairs broken areas

- Timetable routing: earliest arrival and travel-time windows over trips in the Rust core
  (rust/src/timetable.rs, timetable_paths.rs; iduedu/graph/timetable.py, timetable_routing.py). -
  generate_timetable(): regular trips for OSM routes; headway from headway_min, the interval tag,
  the headway model (default) or the registry constant; graph.routes records the value and its
  source. - Headway model fitted on OSM routes with GTFS headways. For buses it uses the route
  number, its rank among bus routes within 10 km and the share of stops tagged shelter=yes; it
  estimates the 0.4 quantile. Held-out cities, bus: 1.72x (registry constant 2.00x), 1.48x (1.73x)
  on routes every 20 min or more often. - OSM routes tables get shelter_share, computed from the
  route relation members. - get_osm_features: invalid areas are repaired with make_valid; elements
  that still fail are skipped with one warning instead of failing the whole request. - Docs page
  routing/timetable with the Russian translation.

* docs: timetable routing notebook and figure, README and AGENTS.md for 3.6.0


## v3.5.0 (2026-12-01)

### Features

- Get_osm_features, OSM features from Overpass or pbf; GTFS default window fix
  ([#43](https://github.com/IDUclub/IduEdu/pull/43),
  [`4e12336`](https://github.com/IDUclub/IduEdu/commit/4e123367d10b313434dc640e7fcb46a8fa23473c))

get_osm_features loads arbitrary OSM objects (points of interest, buildings, land use, ...) by their
  tags from Overpass or a local .pbf file, with the same result from both. Tags follow the OSMnx
  convention or Overpass filters; the Rust pbf reader gains tagged_nodes and clause groups (any_of)
  for ways and relations. A MultiPolygon territory is searched part by part, and reading features
  from a file cut by split_by_polygons or download_osm_pbf logs a warning. Docs page
  building/features.

fix: the GTFS default service window is centred on the busiest week by trips instead of starting at
  the oldest calendar date, warns when it keeps less than half of the trips, and calendar rows that
  end before they start no longer stretch the calendar. On the Moscow feed the default graph grows
  from 346 to 55 705 nodes.

Co-authored-by: DDonnyy <63115678+DDonnyy@users.noreply.github.com>


## v3.4.0 (2026-11-24)

### Features

- Assign_flows, flow assignment along shortest-path forests in Rust
  ([#42](https://github.com/IDUclub/IduEdu/pull/42),
  [`7e4ad18`](https://github.com/IDUclub/IduEdu/commit/7e4ad18b5e659fd9d624278f8d1880151aad4f4a))


## v3.3.3 (2026-11-20)

### Bug Fixes

- Split edges keep their cost; distance arrays without pandas; faster point placement
  ([#41](https://github.com/IDUclub/IduEdu/pull/41),
  [`0b744ed`](https://github.com/IDUclub/IduEdu/commit/0b744edd243ba1b0cc857a59f881857c161ee629))

* perf: distance arrays without pandas; faster point placement

Routing: od_matrix, iter_od_matrix, dijkstra_parallel, single_source_dijkstra and
  multi_source_dijkstra take distance_format="frame" (default, unchanged), "dense" (NumPy array, inf
  where unreachable) or "sparse" (SciPy CSR array of the reachable pairs, explicit zeros kept), with
  output="distances" or "both". On St Petersburg (422k nodes, 3 sources to every node, cutoff 60
  min) od_matrix takes 0.15 s instead of 4.1 s and dijkstra_parallel 0.03 s instead of 3.8 s; values
  equal the pandas tables.

Point placement (relabel, project_objects2urban_graph, apply_urban_graph_changes): 1.0 s -> 0.23 s
  for 3 points on the same graph, identical results. - validate_graph checks geometry types
  vectorised. - relabel_urban_graph, subgraph_by_nodes and apply_urban_graph_changes do not
  re-validate tables derived from a valid graph; applied changes are checked where they touch the
  graph. - project_objects2urban_graph works in the graph CRS when it is projected in metres (no UTM
  estimate) and reuses the cached spatial index of the edge table.

* fix: split edge pieces keep the cost of the original edge

project_objects2urban_graph gave the pieces of a split edge the connector (walking) speed and their
  geometric length, while the other attributes came from the original edge: a drive, subway or train
  edge hit by a point became as slow as walking, a length_meter that differs from geometry
  (escalators, transfers, boarding) was lost, and rounded piece times did not sum to the edge. Each
  piece now gets the original length_meter and time_min times its share of the edge's geometric
  length, without rounding; connectors keep the walking speed.


## v3.3.2 (2026-11-19)

### Bug Fixes

- High-speed train speeds; join_pt_walk_graph six times faster
  ([#40](https://github.com/IDUclub/IduEdu/pull/40),
  [`4efc757`](https://github.com/IDUclub/IduEdu/commit/4efc757bb4e4589c8e87d5b25fbd3f04b27f3e3a))

* fix(transport): high-speed trains get their own speed model

Train routes tagged service=high_speed in OSM (Sapsan, Nevsky Express) used the commuter-fitted
  train spec and took twice their scheduled time. A registry key "<mode>:<service>" now overrides
  the mode spec for travel edges of routes with that service tag; DEFAULT_REGISTRY_W_TRAIN gets
  train:high_speed, calibrated to Sapsan timetables (645 km: 221 min non-stop, 247 min over five
  segments). Edge types, route modes and boarding waits stay with the plain mode.
  TransportRegistry.list_modes() lists the requestable modes; the routes table keeps the service tag
  by default.

Closes #38

* perf: join_pt_walk_graph six times faster, edges split at projections in Rust

On St Petersburg (639k walk edges, 6.5k platforms) the join took 12 s; now 2 s with the same nodes,
  edges, attributes and geometry. - Platform attributes collapse onto walk nodes without a Python
  call per node. - project_objects2urban_graph splits edges in a new Rust kernel (split_edges, same
  pieces as shapely.ops.substring) and builds nodes and connectors vectorised. - The join builds no
  intermediate graphs and validates the result once.

Closes #39


## v3.3.1 (2026-11-19)

### Bug Fixes

- Public-transport nodes keep the names and ids of their stops; crs of the PT graph
  ([#37](https://github.com/IDUclub/IduEdu/pull/37),
  [`2948c00`](https://github.com/IDUclub/IduEdu/commit/2948c007acfad9f7d5982f168f174e94d5f33918))

- OSM stop, platform, station and entrance nodes keep name, ref, local_ref and wheelchair of their
  OSM object and osm_id (node/<id>, way/<id>, relation/<id>); a platform made up from its stop takes
  the stop's tags but no osm_id. The route query also prints the tags of the member nodes of ground
  routes (Overpass and PBF). - GTFS nodes keep name, stop_code, platform_code and
  wheelchair_boarding; route stops the name of their stop. - get_public_transport_graph(crs=...): a
  projected CRS for the graph, by default the UTM zone of the territory as before; one CRS for
  graphs built in parts, or a conformal CRS of a large area for long routes. - nx_graph2urban_graph
  keeps the node attributes as columns of the node table. - Docs: which edges have a length_meter
  other than the length of their geometry.


## v3.3.0 (2026-11-19)

### Continuous Integration

- **release**: Manual run that publishes an existing release tag
  ([#35](https://github.com/IDUclub/IduEdu/pull/35),
  [`e9e0507`](https://github.com/IDUclub/IduEdu/commit/e9e0507533801fefb2d06575b3dd656670a57f38))

### Features

- Routes table of public-transport graphs, one Rust kernel for OSM routes
  ([#36](https://github.com/IDUclub/IduEdu/pull/36),
  [`93dc7c5`](https://github.com/IDUclub/IduEdu/commit/93dc7c5e91222987a6db760e7fa7b84ea16cf8c1))

* feat: routes table of public-transport graphs, one Rust kernel for OSM routes

- Edges and stop nodes carry route_key; UrbanGraph.routes holds one row per route variant (OSM
  osm:r<id>, GTFS gtfs:<feed>:<route_id>:<direction>:<hash>) with its line (route_master or GTFS
  route_id). route_edges, route_stops and routes_in_area query it; editors, simplify, joins and
  .urbangraph keep it. - OSM route relations of every mode, the subway included, are parsed by one
  Rust kernel (pt_routes.rs) in parallel. Its geometry repeats GEOS operation for operation, so the
  graphs equal the Python ones. A route that cannot be drawn is left out with a warning instead of
  failing the build. - The PBF reader keeps way coordinates as arrays and hands the ways of ground
  routes over as shared read-only lon/lat arrays instead of per-point dicts. - The subway stitches
  its ways in member order like the ground modes; the Python stitching, pairing and line cutting
  helpers are removed. - Route masters are read from Overpass and PBF; download_osm_pbf and
  split_by_polygons can cut routes-only files (way_keys=()).

* fix: findings of the graph-api test of 3.3

- Subway stop areas: a member role the parser does not read is taken from the tags of the member
  (Mezhdunarodnaya, Devyatkino are stations with entrances again, none left typed platform) -
  simplify_graph keeps the nodes a walk graph joins public transport at (platforms, subway entrances
  and exits) - OSM routes with a single stop in the territory are left out: they have boarding edges
  only - .urbangraph: object columns read back with None instead of NaN - nx_graph2urban_graph:
  endpoints swapped in a copy, not in a read-only array of copy-on-write pandas -
  urban_graph2nx_graph: opposite edges of a directed multigraph get their own key in the undirected
  MultiGraph instead of overwriting each other; a simple graph with such edges raises a clear error
  - No inplace drop/set_index in the subway parser and nx_utils - Docs and Russian catalogues:
  merged-feed route keys, single-stop routes, simplify_graph access nodes

* fix: public-transport edges end on their merged nodes

Nodes in one metre cell are merged into the first of them, while the edges of the others kept their
  own ends: 0.5% of the edges of the north-west cut ended up to 0.82 m from their node (median 7
  mm), and nx_graph2urban_graph rejected the graph on its endpoint check. The first and last points
  of every edge are now moved onto its nodes, and an edge between stops merged into one node (a stop
  listed twice in a row, a terminus passed on the way in and out; 65 in the cut) is left out. The
  merge rule stays as it was.


## v3.2.0 (2026-11-17)

### Features

- One chain kernel for the builders and simplify_graph
  ([#34](https://github.com/IDUclub/IduEdu/pull/34),
  [`6cbeaa9`](https://github.com/IDUclub/IduEdu/commit/6cbeaa9f3700ddca12ed7859d5607b190854fbc5))

- One street graph for walk, drive and bike; simplify_graph
  ([#33](https://github.com/IDUclub/IduEdu/pull/33),
  [`e5167e4`](https://github.com/IDUclub/IduEdu/commit/e5167e4c17981bc7cde073b23af94c8bea4f345b))

* feat: one street graph for walk, drive and bike; simplify_graph

- get_street_graph(): one OSM pass with the filters of all modes, every street stored once, mode
  flags and per-mode travel times on each edge - mode_graph(): the walk, drive or bike graph taken
  from it, routing like its builder - simplify_graph(): chains through nodes of degree two merged in
  any graph, two-way edges turned (Rust merge_oriented_chains) - get_network_by_filters() accepts
  several filters in one Overpass query

* fix(rust): iterate arcs by slice in reverse arcs (clippy 1.100 needless_range_loop)


## v3.1.1 (2026-11-12)

### Bug Fixes

- Large node ids, loguru sinks and PT links found by graph-api
  ([#32](https://github.com/IDUclub/IduEdu/pull/32),
  [`6790930`](https://github.com/IDUclub/IduEdu/commit/67909302450356af06f0182d3c48715ab7da0e7f))

- project_objects2urban_graph, relabel_urban_graph and join_pt_walk_graph keep node ids above 2**53
  exact: the nearest-edge join is inner and endpoints are remapped by position, so ids never pass
  through floats. join_pt_walk_graph keeps PT ids the walk graph does not use. - Importing iduedu no
  longer removes the loguru sinks of the application; only the bare default sink of a fresh
  interpreter is replaced, and configure_logging replaces only its own sinks. -
  relabel_urban_graph(on_duplicate="hash") gives nodes that share a point stable negative ids, so PT
  graphs can use coordinate ids; coordinate_node_ids is exported. - A route-less station link to a
  platform shared by two lines joins the nodes of both lines instead of being dropped. - Quieter
  logs (OD matrix note at DEBUG, removed nodes at INFO), progress bars only in a terminal or
  Jupyter, text dtype for PT edge types; get_4326_boundary explains why multipolygons become a hull.


## v3.1.0 (2026-11-11)

### Features

- **graph**: Scenario edits bound to the graph by geometry
  ([#31](https://github.com/IDUclub/IduEdu/pull/31),
  [`8f6281d`](https://github.com/IDUclub/IduEdu/commit/8f6281d01e57456ab8c6e419f20b2841170e7267))

GraphEdits holds the edits of a scenario as lines: add (new edges with their attributes), remove and
  update (anchor lines and new values). resolve_graph_edits binds them to the current graph as an
  UrbanGraphChanges and reports the edits it could not bind, so a stored scenario still applies
  after the graph is rebuilt from newer data. Anchors select the edges running along them within the
  tolerance and split partly covered edges at their ends; direction="along" edits one direction of a
  directed graph; speed_kmh sets time_min from the length; edge_types keeps the edits on one layer
  of an intermodal graph.

UrbanGraphChanges gets edges_to_update (new values by edge key, NaN keeps the old one);
  apply_urban_graph_changes deletes, then updates, then adds. relabel_urban_graph(by="coordinates")
  packs the coordinates of every node into a stable int64 id, for street graphs.


## v3.0.0 (2026-11-11)

### Continuous Integration

- **history**: Preserve release references after history cleanup
  ([`d2986d3`](https://github.com/IDUclub/IduEdu/commit/d2986d3d7a8d00650e962d8715b783c2dec8a555))

### Features

- Rust core, point-to-point routing and network analysis
  ([#30](https://github.com/IDUclub/IduEdu/pull/30),
  [`e400472`](https://github.com/IDUclub/IduEdu/commit/e400472a5294bbb5efff6ae0ec00f981b94fd7ac))

feat!: Rust core, point-to-point routing and network analysis

The Numba kernels are replaced by a compiled Rust core (iduedu._rust, PyO3 abi3, rayon): CSR
  builder, Dijkstra (one or many sources, cutoff, early exit, predecessors, nearest source, OD
  rows), path rebuild and connected components. No JIT warm-up, numba and llvmlite are no longer
  dependencies; wheels for Linux, Windows and macOS.

OSM files are read and written by the Rust core instead of pyosmium: ways, nodes and relations with
  a block index, per-city extracts for split_by_polygons. Street simplification merges segments only
  across equal tags, so every edge keeps the tags of its ways; bridges and tunnels are separate
  edges and kept as columns.

New: - shortest_path (bidirectional, A*, ALT, Dijkstra), k_shortest_paths (Yen), alternative_paths
  (penalty method), od_matrix(mode="pairwise"); - graph_stats, edge_stats, transport_stats,
  local_stats, streets_per_node, route_directness; - nearest_objects, aggregate_objects, diversity;
  - centrality (reach, harmonic, gravity, betweenness), edge_betweenness; - add_elevation,
  apply_grade_speed (elevation extra: rasterio); - get_bike_graph with cycle infrastructure and
  level of traffic stress; - nearest_edges, unique_segments, consolidate_intersections; - the cached
  adjacency matrix is rebuilt when edge weights, directions or ends change.

Docs are rewritten by topic (building, graph, routing, analysis) with figures, new example
  notebooks, a function index, an upgrade guide and the full Russian translation.

BREAKING CHANGE: single_source_dijkstra_path_length, multi_source_dijkstra_path_length,
  dijkstra_path_length_parallel and multi_source_dijkstra_path are removed (functions and UrbanGraph
  methods). Only .osm.pbf files are read; location_storage and the pbf extra are removed. Simplified
  drive and walk graphs have an edge per run of equal tags (more nodes and edges, same geometry and
  length). clip_urban_graph, UrbanGraph.clip and clip_nx_graph read a bare shapely polygon in
  EPSG:4326. Parallel edges of opposite orientation in undirected graphs are no longer summed, so
  walking times can be shorter. See docs/upgrading.rst.

### Breaking Changes

- Single_source_dijkstra_path_length, multi_source_dijkstra_path_length,
  dijkstra_path_length_parallel and multi_source_dijkstra_path are removed (functions and UrbanGraph
  methods). Only .osm.pbf files are read; location_storage and the pbf extra are removed. Simplified
  drive and walk graphs have an edge per run of equal tags (more nodes and edges, same geometry and
  length). clip_urban_graph, UrbanGraph.clip and clip_nx_graph read a bare shapely polygon in
  EPSG:4326. Parallel edges of opposite orientation in undirected graphs are no longer summed, so
  walking times can be shorter. See docs/upgrading.rst.


## v2.4.2 (2026-11-06)

### Bug Fixes

- **config**: Use_pbf downloads the territory itself, PBF fallback for network tests, Russian docs
  ([#29](https://github.com/IDUclub/IduEdu/pull/29),
  [`470bbee`](https://github.com/IDUclub/IduEdu/commit/470bbee50ea4dc93ad50ff1e69cea7f908dec463))

* fix(config): use_pbf downloads the territory itself and is exported as iduedu.use_pbf

use_pbf takes either a path, as before, or the arguments of download_osm_pbf (osm_id, territory,
  region, update, ...) and downloads and cuts the territory before switching to it. Passing both, or
  neither, raises ValueError. iduedu.use_pbf is a shortcut for config.use_pbf on the global config.

Closes #28

* fix(nx_utils): use quad_segs instead of the deprecated buffer resolution argument

* test: run network tests on the Geofabrik extract when Overpass does not answer

The session fixture osm_source probes the configured Overpass instance with one tiny query. When it
  does not answer, the test territory is cut out of the northwestern-fed-district extract (cached
  under .iduedu_cache/geofabrik) and every network test reads it through use_pbf.
  --osm-source=overpass|pbf|auto forces a source; IDUEDU_OSM_SOURCE=pbf is respected. Without
  pyosmium, or when Geofabrik is unreachable as well, the network tests are skipped.

* test: keep only real-data checks in the network tests

Drop network tests that repeat unit tests with mocked responses (road category, clipping, walk
  speed, registry wait times, unknown transport type), fold the boundary test into the builder tests
  with real assertions, parametrize the OD-matrix shapes and stop forcing DEBUG logging on import.

* test: switch to the PBF fallback only around network tests

The session fixture kept config.osm_source at "pbf" until the end of the run, so unit tests
  collected after the network modules (osm_pbf download, Overpass downloaders) read the file instead
  of their mocked Overpass responses and failed in CI, where Overpass did not answer. A
  pytest_runtest_protocol hook now decides the source once and wraps only network tests, with their
  fixture setup and teardown, in use_pbf.

* docs: build the documentation in English and Russian

Sphinx gettext with one catalogue per page in docs/locale/ru/LC_MESSAGES. docs/i18n.py update
  extracts the text and merges it into the catalogues (new messages empty, changed ones fuzzy with
  the old translation); check fails while anything is missing, untranslated or fuzzy, and keeps
  containers of nested parameter lists unchanged. The Russian site is built into html/ru, a sidebar
  switch links each page to the other language, the docs workflow runs the check on pull requests
  and builds and publishes both sites. CONTRIBUTING, AGENTS and the new pull request template
  require translating every change of English text.

* docs: translate the documentation into Russian

Pages, notebook text and the docstrings shown by autodoc. Roles in the translations of MyST pages
  use MyST syntax, as Sphinx parses them as Markdown.

### Documentation

- **paper**: Move the study pipeline to paper2026/pipeline and the timing benchmarks to timing/
  ([`e79d352`](https://github.com/IDUclub/IduEdu/commit/e79d352509cb6313c2f041e6d505ec517b7c8a4b))


## v2.4.1 (2026-11-05)

### Bug Fixes

- **routing**: Faster sparse tables and path_to_edges, deprecate legacy wrappers
  ([#27](https://github.com/IDUclub/IduEdu/pull/27),
  [`bbf8dc2`](https://github.com/IDUclub/IduEdu/commit/bbf8dc2b1db86ae46fca292d9cf6d08dd57bf231))


## v2.4.0 (2026-11-03)

### Features

- **osm_pbf**: Download territories from Geofabrik extracts
  ([#26](https://github.com/IDUclub/IduEdu/pull/26),
  [`e276b7f`](https://github.com/IDUclub/IduEdu/commit/e276b7fb27a6c090fad5ca37d3bb8979e07032d9))

download_osm_pbf(osm_id=... | territory=...) picks the smallest Geofabrik extract covering the
  territory (or the given region), downloads it once into the cache with resume and an md5 check,
  cuts the territory out with split_by_polygons and returns the small file for config.use_pbf. With
  region given the osm_id boundary is read from the extract, so no Overpass request is made; an
  existing cut file is returned without any download.

Also adds geofabrik_regions, find_geofabrik_region and download_geofabrik_region, with offline tests
  against a local server that mimics download.geofabrik.de.


## v2.3.0 (2026-10-22)

### Features

- Local PBF source, joint distance and path routing, and average-day GTFS waits
  ([#24](https://github.com/IDUclub/IduEdu/pull/24),
  [`2c22d76`](https://github.com/IDUclub/IduEdu/commit/2c22d765bc0fd580121c7a091a96be881d076307))

* test: regroup unit tests by behavior and run real Numba kernels outside coverage

Tests follow the package layout: graph data, adjacency and UrbanGraph methods live in
  test_urban_graph_unit.py, NetworkX adapters in test_nx_utils_unit.py, and the former
  test_graph_builders_unit.py is split into drive/walk, public-transport and intermodal builder
  modules.

An early pytest plugin in tests/__init__.py preloads NumPy, SciPy, GeoPandas and Numba before
  pytest-cov starts tracing, which avoids the double-load crash on Windows; only coverage runs
  disable JIT, so ordinary runs execute the compiled kernels.

The Numba cache is keyed by interpreter and Numba version instead of a per-process directory, so it
  survives between runs. Small synthetic graphs run on two Numba threads unless NUMBA_NUM_THREADS is
  set.

Branch coverage is enabled in the pytest options so subprocess tests are measured the same way.

* fix(overpass): read subway stop-area members with the route query

The subway query now returns every member of the stop areas after a `make section` marker, so
  entrances, exits and platforms get their roles and coordinates from the same response. Only
  members missing from it are fetched with a second request, and responses cached before the marker
  existed are handled as before.

Subway nodes and edges built from stop areas are merged on keys compared as Python objects. When one
  side held only synthetic string ids, pandas inferred a string dtype and refused to merge it with
  the integer OSM ids (seen on Turin's subway).

Overpass /status is no longer probed before every request: the slot wait is asked for only after a
  429 response, so an ordinary request is a single HTTP call.

The Overpass cache tests move into test_overpass_downloaders_unit.py.

* feat(transport): grow free speed with segment length and refit the default registry

TransportSpec gains optional long_speed_kmh and speed_half_length_m. When they are set, the free
  speed grows with the segment length L from base_speed_kmh towards long_speed_kmh and is halfway
  there at L = speed_half_length_m. free_speed_kmh(L) exposes it and travel_time_min uses it; both
  fields default to None, which keeps one free speed for every segment.

The default registry is refitted on every published GTFS segment that has its own shape geometry
  (about 859,000 segments in 239 cities), every city weighing the same and cross-validated on
  held-out cities. Tram and train use the growing free speed; bus, trolleybus and subway keep one.
  Waiting times are medians across cities of the average-day timetable wait over regular daytime
  services. Monorail and share taxi still borrow the subway and bus profiles.

The transport registry guide and notebook show the new parameters and defaults.

* feat(graph): compute distances and paths together in one Dijkstra search

single_source_dijkstra, multi_source_dijkstra (nearest source) and dijkstra_parallel (independent
  source rows) take output="distances", "paths" or "both", and od_matrix gains the same option.
  "both" returns a ShortestPathResult whose distances and paths come from the same searches.

path_storage="lazy" keeps compact predecessor trees instead of route lists: get_path() rebuilds one
  route without another search, and .paths materializes the whole table on first access.

od_matrix supports mode="pairwise" and cutoff (inclusive), with threshold kept as an alias.
  iter_od_matrix yields origin-row blocks to bound memory, and batch_size limits the searches in
  flight. Searches stop once every requested target settles, are shared by inputs on the same graph
  node and run from the smaller unique OD side.

The routing code moves to iduedu/graph/routing.py and routing_result.py; iduedu.graph.shortest_paths
  re-exports it, so the specialised *_path and *_path_length helpers keep their signatures and
  return types. Every helper is also an UrbanGraph method.

benchmarks/bench_routing.py compares separate and joint calculations offline. The matrices guide,
  README and the shortest-path notebook cover the new outputs.

* feat(gtfs): average boarding waits over service days and deduplicate overlapping feeds

Without service_date, boarding waits are now those of the average day: the waits of each service day
  of the feed's calendar (at most 366 days from its start) or of service_period are computed on that
  day's trips alone, then averaged with every calendar day weighing the same. Before, all trips
  shared one clock, so departures of different days interleaved into gaps no passenger saw and waits
  came out at about half of a real day's.

service_dates lists the days explicitly, for example a reference week plus the own weeks of merged
  sources of other years. Trips running on none of the days are left out; a feed without
  calendar.txt or calendar_dates.txt is taken as one day.

Scheduled waits are computed per line instead of per pattern: all patterns of a route leaving a stop
  for the same next stop share one headway, so branches, short workings and expresses no longer
  inflate the wait. The next stop, not direction_id, decides the direction.

merge_gtfs_feeds(deduplicate=True) and deduplicate_across_feeds() count overlapping sources once:
  platforms of different sources within 0.5 m are fused and trips another source already runs
  identically are dropped. Platforms of one source are never fused.

Trip-level columns repeated in stop_times.txt (route_id and direction_id, as in Kuala Lumpur's
  feeds) no longer shadow the values from trips.txt.

* feat(osm): build OSM graphs from local .osm.pbf files

config.set_osm_source("pbf", path=...) or `with config.use_pbf(path):` makes every OSM-based builder
  read a local OpenStreetMap file through the optional pyosmium dependency (pip install
  "iduedu[pbf]") instead of the Overpass API. The same queries are answered with the same filters
  and poly: rules: street ways, public-transport routes, subway stop areas and boundaries.
  IDUEDU_OSM_SOURCE and IDUEDU_PBF_PATH select the source at import time.

split_by_polygons() cuts complete per-city files out of a regional extract in one pass, and
  snapshot_time() reads the moment a file reflects. PbfSource, parse_way_filter and WayFilter are
  available for direct use; Overpass syntax beyond tag filters raises UnsupportedFilterError.

iduedu imports and works without pyosmium; only the pbf source requires it.

* docs: bring the agent and contributor guides in line with the new modules

AGENTS.md describes the routing, GTFS service-day and osm_pbf modules, the PBF data flow and the
  supported Python versions; CONTRIBUTING.md states Python 3.11 through 3.14.


## v2.2.0 (2026-09-30)

### Chores

- Hide notebooks from language stats and point links to IDUclub
  ([`10c251b`](https://github.com/IDUclub/IduEdu/commit/10c251b0989c314cac822ecb672303a2bf4e0868))

### Documentation

- Bring documentation in line with 2.1.0 and add GTFS, configuration and graph type guides
  ([`0153bcf`](https://github.com/IDUclub/IduEdu/commit/0153bcf82da1c086aa9f1350fdbee1ee44beaa3e))

- fix stale examples, transport defaults, benchmark numbers and API references

- add a GTFS example notebook, a configuration page and node and edge type tables

- document class methods through an autosummary template and add a citing section

- keep the changelog editable and bump CITATION.cff with each release

### Features

- Support Python 3.13 and 3.14
  ([`39404a5`](https://github.com/IDUclub/IduEdu/commit/39404a581a6806c0a31f57102ab4ef51305b5c88))

- expand the supported Python range to 3.11-3.14 - preserve compatibility with the preinstalled
  Google Colab stack - use Python-specific dependency floors for 3.14 wheel availability - update
  PyArrow constraints for Python 3.14 - declare NetworkX explicitly as a test dependency - add
  Linux, Windows, and macOS compatibility CI jobs - make the Numba coverage test compatible with
  Numba 0.60 - update installation documentation


## v2.1.0 (2026-09-14)

IduEdu 2.1.0 builds public transport graphs from GTFS Schedule feeds, reconstructs shortest paths as actual routes, and fixes how public transport routes are assembled from OpenStreetMap. The public transport travel-time model is recalibrated against published timetables, so travel times and waits differ from 2.0; see **Upgrading from 2.0** below.

### Highlights

- **Public transport from GTFS.** `get_gtfs_public_transport_graph` builds a static graph from a GTFS directory, a ZIP archive or several feeds at once, with waiting times taken from the timetable.
- **Routes, not only distances.** `single_source_dijkstra_path`, `multi_source_dijkstra_path` and `path_to_edges` return the nodes and edges a shortest path actually follows.
- **OSM routes without teleports.** Route relations are stitched in the right order and direction and cut at holes, instead of being bridged by straight lines across the city.
- **Recalibrated travel times.** Per-mode free-flow speed, dwell and waiting time in `TransportSpec`, fitted against published timetables.

### Upgrading from 2.0

- `TransportSpec` no longer has `traffic_coef`, and `base_speed_kmh` is required. A call such as `TransportSpec("bus", ..., traffic_coef=0.7)` now raises `TypeError`. A road speed limit still caps the speed where it is lower than the mode's own.
- `get_public_transport_graph` no longer takes `avg_boarding_time_min`. The wait is set per mode through `TransportSpec.avg_wait_time_min`. To keep the flat one-minute wait of 2.0:

```python
from dataclasses import replace

from iduedu import DEFAULT_REGISTRY, TransportRegistry, get_public_transport_graph

one_minute_wait = TransportRegistry(
    {name: replace(DEFAULT_REGISTRY.get(name), avg_wait_time_min=1.0) for name in DEFAULT_REGISTRY.list_types()}
)
graph = get_public_transport_graph(osm_id=1114252, transport_registry=one_minute_wait)
```

- Travel times change with default settings too: OSM boarding edges now cost 3-8.2 minutes depending on the mode instead of 1 minute, and in-vehicle times follow the new speed model. Rebuild matrices and accessibility results computed with 2.0.
- With `transport_types=None` the OSM builder also fetches `monorail` and share taxi (`taxi`) routes, and `tram` includes OSM `light_rail` routes. Pass `transport_types` explicitly to limit the modes.
- OSM route relations with a gap over 1 km are split into parts, and routes without stops or platforms are left out, so node and edge counts differ from 2.0.
- In intermodal graphs `subway_platform` nodes are no longer attached to the walk network directly; they are reached through stations and entrances.

### Features

#### GTFS Schedule graphs

- `get_gtfs_public_transport_graph(feed, *, service_date, start_time, end_time, crs, single_departure_wait_min, walk_speed_m_per_min)` accepts a GTFS directory, a ZIP archive, a `GTFSFeed` or a list of them.
- `service_date` applies `calendar.txt` and `calendar_dates.txt`; `start_time` and `end_time` select a time window, overnight windows included.
- Trips with the same route, direction, shape and stop order form a route pattern; a segment's time is the median scheduled time.
- Boarding waits come from the timetable: half the mean gap between departures, or `headway_secs / 120` for `frequencies.txt`. A stop with a single departure gets no boarding edge unless `single_departure_wait_min` is set.
- Segment geometry is cut from `shapes.txt`; without shapes it is a straight line whose length is multiplied by `sqrt(2)`.
- `pathways.txt` becomes `pathway` edges inside stations, and `parent_station` becomes zero-cost `station_link` edges, so a metro is not dropped as a separate component.
- GTFS route types 0-7, 11 and 12 and Google's extended route types are mapped by explicit ranges (for example 200-209 -> `coach`, 405 -> `monorail`); unknown codes stay `public_transport`.
- New `iduedu.gtfs` module with `read_gtfs_feed`, `GTFSFeed`, `validate_gtfs_feed`, `GTFSValidationError` and `merge_gtfs_feeds`.
- `merge_gtfs_feeds` combines several feeds of one city (New York publishes nine) and qualifies identifiers by source, so routes, trips and stops of different feeds do not collide. `merge_stops_within` optionally fuses stops across feeds within a radius.
- A GTFS graph joins an OSM walk graph through `join_pt_walk_graph` when both use the same CRS. See the [GTFS guide](https://iduclub.github.io/IduEdu/api/gtfs.html).
- Not supported yet: `transfers.txt` and time-dependent routing.

#### Shortest path reconstruction

- `single_source_dijkstra_path(graph, source_node, target_node, *, weight, cutoff, reverse)` returns one shortest path as a list of node ids.
- `multi_source_dijkstra_path` takes node ids or GeoDataFrames of origins and destinations, `mode="all_to_all"` or `mode="pairwise"`, a `threshold` and `max_workers`, and reconstructs paths in parallel Numba kernels.
- `path_to_edges` turns a node path into an ordered GeoDataFrame of graph edges, taking the lightest of parallel edges, ready for mapping.
- All three are also available as `UrbanGraph` methods.

#### Transport modes and travel time

- `TransportSpec` gains `base_speed_kmh` (free-flow speed of the mode), `dwell_min` (time standing at a stop, added per segment) and `avg_wait_time_min` (wait on OSM boarding edges).
- On segments too short to reach full speed, the peak speed scales as `sqrt(L / span)`, so short hops no longer all take the same time.
- Default specs are fitted against GTFS timetables matched to OSM. Default waits are medians across cities of timetable waits over regular services (bus 8.2 min over 115 cities, tram 4.95, subway 3.02, train 7.71). Monorail and share taxi borrow the subway and bus profiles, because no calibration city publishes a timetable for them.

| Mode | Base speed, km/h | Wait, min | Dwell, min |
|---|---|---|---|
| bus | 41.0 | 8.2 | 0.475 |
| trolleybus | 20.0 | 5.92 | 0.325 |
| tram | 41.5 | 4.95 | 1.2 |
| subway | 49.0 | 3.02 | 0.35 |
| monorail | 49.0 | 3.0 | 0.35 |
| taxi (share taxi) | 41.0 | 8.0 | 0.475 |
| train (`DEFAULT_REGISTRY_W_TRAIN`) | 50.5 | 7.71 | 0.375 |

- `OSM_ROUTE_ALIASES` in `iduedu.constants.transport_specs` maps OSM route tags to registry modes: `light_rail` -> `tram`, `share_taxi` -> `taxi`, while `monorail` keeps its own mode.
- Every mode except the subway is parsed from OSM the same way, so any mode in the registry reaches the graph.

### Bug fixes

#### OSM public transport routes

- Route pieces are ordered by cheapest insertion with local search. The old chain growing from both ends could glue a mid-route detour onto the far end and draw a straight line across the city (14.4 km in Delhi); this dated back to v1.1.0.
- A route is cut into parts at gaps over 1 km instead of bridging a hole in the relation with a straight line.
- Direction follows the stop order when at least three stops near the path agree by a clear majority, otherwise the ways. A first way drawn backwards no longer reverses the whole route. Share of one-way streets driven the legal way: Delhi 91.2% -> 97.5%, Saint Petersburg 84.1% -> 99.8%, Moscow 80.3% -> 99.3%.
- Speeds stay aligned with segments when pieces are reversed or joined.
- Across the 124 study cities with a public transport graph all graphs build, road edges with a straight segment over 1.5 km fall from 1,866 to 558 (the rest is OSM way geometry), and 1,037 routes lose their teleports.
- Subway routes parse in territories without stop area data.
- Route relations with no members, or with members lacking a ref, no longer abort the city's graph.

#### Graph editing and intermodal graphs

- An object that coincides with the graph is mapped onto the existing node instead of getting an isolated node with a zero-length connector, and connector edges are returned when every object snaps to an existing node.
- Equally distant nearest edges are resolved deterministically (an endpoint wins, then the lower node id) instead of raising `ValueError`.
- Intermodal graphs are composed with `join_urban_graphs`, and edge keys `(u, v, k)` stay unique across walk and public transport edges.
- Platforms out of reach of the walk network are logged, and a warning names the public transport node types dropped by the largest-component filter.
- `write_urban_graph` writes tables whose object columns mix numbers and strings, as OSM tags often do, instead of failing with `ArrowInvalid`.

### Documentation

- New [GTFS guide](https://iduclub.github.io/IduEdu/api/gtfs.html) and API reference for shortest path reconstruction; the shortest path notebook maps intermodal routes by transport type.
- README, high-level API and transport registry pages describe GTFS graphs and the new speed model.
- Documentation is published at https://iduclub.github.io/IduEdu/.

### Project

- The repository moved to [IDUclub/IduEdu](https://github.com/IDUclub/IduEdu); old GitHub links redirect.
- Releases run only in the official repository after Tests and Coverage pass on `main`, and the documentation is rebuilt after each release.
- Coverage is reported in pull request comments with an in-repo badge instead of Codecov.
- Added `CITATION.cff`.
- `paper2026/` holds the reproducibility pipeline, benchmarks and figures of the accompanying paper; it is not shipped in the wheel or sdist.
- No new runtime dependencies; Python 3.11-3.12 as before.

---

**Full diff**: [v2.0.0...v2.1.0](https://github.com/IDUclub/IduEdu/compare/v2.0.0...v2.1.0)


## v2.0.0 (2026-07-07)

### Features

- **graph**: Migrate IduEdu to UrbanGraph ([#21](https://github.com/IDUclub/IduEdu/pull/21),
  [`1f6781e`](https://github.com/IDUclub/IduEdu/commit/1f6781e405d2fd576410c5b3cd420ffd2eecc262))

* chore(todos): - added todos for feature release

* more TODOS

* refactor(od_matrix) wip: - some todos - perf upgrade in matrix_builder.py

* refactor: - Graph types refactor WIP

* fix(config): OVERPASS_USER_AGENT naming changed

* feat(urban_graph) WIP: - oneway attribute in directed graph

* feat(graph)!: introduce UrbanGraph core and flatten package layout Move iduedu out of the src
  layout and add the UrbanGraph graph core under iduedu.graph.

This starts the migration away from NetworkX as the primary internal graph contract while keeping
  compatibility work separate.

BREAKING CHANGE: internal package paths and repository layout changed from src/iduedu to iduedu.

* feat(graph)!: migrate OSM builders to UrbanGraph - return UrbanGraph from OSM graph builders
  without compatibility wrappers - add UrbanGraph crs/type metadata, empty graph support and
  clip/relabel helpers - move NetworkX adapters out of graph_transformers - update Overpass parsers
  to emit GeoDataFrame nodes/edges with geometry - propagate oneway flags from parsers and remove
  duplicate bidirectional PT edges - drop NetworkX from the package dependency surface

* feat(graph)!: migrate intermodal routing to UrbanGraph - migrate intermodal graph composition from
  NetworkX to UrbanGraph - add UrbanGraph join, projection and direction-transform helpers - expose
  routing, graph editor and transformer APIs through public package API - move OD/search exports to
  the routing module and drop old matrix API surface - keep legacy NetworkX utilities behind
  optional compatibility imports - switch package metadata from Poetry config to PEP 621/uv with
  hatchling backend

* feat(graph): amend commit

* feat(graph)!: add UrbanGraph components and reorganize graph modules - add connected, weakly
  connected and strongly connected component algorithms for UrbanGraph - add numba-backed CSR
  utilities for component traversal and shortest-path search - move UrbanGraph validation and
  adjacency construction out of the core class - expose component, editor, transformer and
  shortest-path APIs through graph and package API - move routing search internals into
  graph.shortest_paths and _numba - rename graph and overpass modules to shorter public paths -
  restore largest-component filtering in drive, walk and intermodal builders - move UrbanGraph
  validation and weighted/boolean adjacency construction out of the core class

* test(graph): expand UrbanGraph coverage and CI test workflow

- split tests into unit and network layers with explicit pytest markers - add synthetic graph
  factories and unit coverage for adjacency, components, adapters, editors, shortest paths, nx utils
  and UrbanGraph methods - add direct Numba kernel tests and enable coverage reporting without
  pragma exclusions - update intermodal builder regressions for PT attribute collapsing and walk
  graph component defaults - split default transport registries into base and train-enabled variants
  - update Makefile and CI to use uv, format checks, coverage XML and Codecov OIDC upload

* feat(graph)!: migrate public API to UrbanGraph - refresh README and API docs for the
  UrbanGraph-based API - document uv-based development, network coverage and automated releases -
  expand graph, Overpass and builder test coverage - update CI, docs and release workflows for
  semantic-release

* feat(graph): add UrbanGraph archive IO and helper methods

- add .urbangraph read/write support with parquet tables and metadata - expose
  read_urban_graph/write_urban_graph and UrbanGraph.read/write APIs - move nearest node lookup into
  graph input utilities and expose it publicly - add public graph validation helper and
  UrbanGraph.validate - document UrbanGraph migration, archive IO and uv-based contribution notes -
  cover nearest-node, validation and .urbangraph roundtrip workflows with tests

* fix(graph): preserve float weights and refresh API docs

- keep numba shortest-path weights as float32 in original graph units - JSON-encode non-scalar
  object columns in .urbangraph parquet archives - translate graph, builder, Overpass and config
  docstrings to English - add missing docstrings for public helpers and numba CSR wrappers - enforce
  LF line endings with gitattributes and editorconfig - update tests for float32 shortest-path
  outputs and UrbanGraph IO roundtrips

* fix(graph): preserve route-specific PT nodes and nearest-node order

- remap public-transport parser node ids before grouping to avoid merging shared OSM stop ids across
  routes - split PT access links into directed alighting and boarding edges with zero-cost alighting
  - filter leaked unrequested ground PT route types before parsing - preserve input order when
  snapping objects with nearest_nodes via spatial index - cover PT node remapping, boarding
  direction and nearest-node ordering with unit tests

* docs: add benchmark paper materials and examples - add the paper2026 benchmark suite, result
  tables and generated figures for build, intermodal and OD workloads - add README and documentation
  benchmark summaries with pedestrian graph comparisons and representation-size wording - expand
  runnable documentation notebooks for graph construction, operations, connectivity, object
  projection, shortest paths and transport registry - refresh API docs and docstrings with links
  from methods to notebook examples - add repository agent guidance and quiet default logging for
  documentation workflows

### Breaking Changes

- **graph**: Internal package paths and repository layout changed from src/iduedu to iduedu.


## v1.2.2 (2026-05-14)

### Bug Fixes

- **config**: (#20)
  ([`7809972`](https://github.com/IDUclub/IduEdu/commit/780997245211ee84710a6622a4d258a41b71585d))

OVERPASS_USER_AGENT naming changed

### Chores

- Version bumped
  ([`3e51b7d`](https://github.com/IDUclub/IduEdu/commit/3e51b7d8e5c7ffc732857a406e80dbc5cdb0efe8))


## v1.2.1 (2026-02-12)

### Bug Fixes

- **dependencies**: - added requests to required dep (lost earlier)
  ([`e51214b`](https://github.com/IDUclub/IduEdu/commit/e51214b1bce2b534201c23d017ce54d766aeef02))


## v1.2.0 (2026-01-13)

### Features

- **pt speed**: Wip
  ([`db42c30`](https://github.com/IDUclub/IduEdu/commit/db42c302c2a1dcb89051fdfbefd662be6b02fc6b))

- **pt speed**: Wip
  ([`dc0b059`](https://github.com/IDUclub/IduEdu/commit/dc0b059550fc7eb9f736a0071e93fa4f751eb501))

- **pt_routes**: - ways speed in overpass response data
  ([`fa4a826`](https://github.com/IDUclub/IduEdu/commit/fa4a82683c201d417043de711b2e2ba2bc59f9e7))

### Refactoring

- **pt_parser**: - new interface for public transport graph, get_all_public_transport_graph and
  get_single_public_transport_graph will be deprecated
  ([`266b065`](https://github.com/IDUclub/IduEdu/commit/266b065109ab7e0d585f1915928e4734bfd07e13))

- **pt_parser**: Wip
  ([`848dbc8`](https://github.com/IDUclub/IduEdu/commit/848dbc80a0966f668ba854681bcadce7efd16f95))

- **pt_routes**: - ground public transport parser to edgenode refactor
  ([`07acc47`](https://github.com/IDUclub/IduEdu/commit/07acc47d0066b276582d470ec808cf0f717c38a7))


## v1.1.0 (2025-12-05)

### Bug Fixes

- Overpass_backoff_base default set to 2 sec
  ([`bfbdfb1`](https://github.com/IDUclub/IduEdu/commit/bfbdfb1a2541d649c76301b3987707520e4134b2))

- **0.5.1**: Removed duplicated nodes
  ([`d7d582e`](https://github.com/IDUclub/IduEdu/commit/d7d582ea697cfc2f2b1cfd4a46bbd6786226e210))

- **0.5.2**: Fix KeyError
  ([`95e9cec`](https://github.com/IDUclub/IduEdu/commit/95e9cec3ded787feed9d37e801cdbf788c2e8031))

- **0.5.4**: Fixed platform projections
  ([`21a749b`](https://github.com/IDUclub/IduEdu/commit/21a749b6abed76355c45232fc7b8390422452f5e))

- **intermodal_walk_builders**: - order in concating edges with their reverse copy for correct uvk
  in graph
  ([`e982494`](https://github.com/IDUclub/IduEdu/commit/e9824944c1213f7b75e4be012d0e776b8cf760f9))

- **matrix_builder**: - version 0.5.8
  ([`e36b9d0`](https://github.com/IDUclub/IduEdu/commit/e36b9d073822fe624aba2aeabf3339dbf888018f))

- **matrix_builder**: Added force node relabeling on matrix validation
  ([`ca6e38a`](https://github.com/IDUclub/IduEdu/commit/ca6e38a2961c2b467f54d7fe863de2dbf8f2a83c))

- **reg_status**: Replaced deprecated code
  ([`9691f42`](https://github.com/IDUclub/IduEdu/commit/9691f4231a3b0e436f206290d65c870dc7ac1999))

### Code Style

- Added line
  ([`094841d`](https://github.com/IDUclub/IduEdu/commit/094841d24ead13d2a7acb1078b6b7ef2df3bbe9f))

- Black fix
  ([`b50c2e7`](https://github.com/IDUclub/IduEdu/commit/b50c2e77faf031160dd0fc3346b7a7f06160e896))

- Blacked
  ([`7db7b6c`](https://github.com/IDUclub/IduEdu/commit/7db7b6c4f75fae02249b80d18bd73153c513af88))

### Continuous Integration

- Fixing deploy-docs step
  ([`8de4677`](https://github.com/IDUclub/IduEdu/commit/8de4677e4d81a1d92f861c739e425dc41c9a5d99))

- Fixing deploy-docs step
  ([`7c00608`](https://github.com/IDUclub/IduEdu/commit/7c006087384f1091e48d304985a1b054b7c41bed))

- Fixing deploy-docs step
  ([`e3aa296`](https://github.com/IDUclub/IduEdu/commit/e3aa2965e2517adac2359a53ae9a9ca36faeea22))

- Removed pyarrow install
  ([`7ecf66b`](https://github.com/IDUclub/IduEdu/commit/7ecf66b04285d72854d6ac512b31d3ebe559bb92))

- Removed pyarrow install
  ([`e45f33d`](https://github.com/IDUclub/IduEdu/commit/e45f33d1e05e937e5302c05056e7a31aecfb083e))

- Removed wrong dependency group
  ([`3eb44d5`](https://github.com/IDUclub/IduEdu/commit/3eb44d50e7cc64ef21d447c2b59e4f84320e7a0a))

### Documentation

- - README.md update
  ([`0972371`](https://github.com/IDUclub/IduEdu/commit/09723715359c69f01d4c47ee604456a93749a035))

- Added info about caching
  ([`bccc69e`](https://github.com/IDUclub/IduEdu/commit/bccc69e645ae7c342efb144b150cdbf5902539df))

### Features

- **0.4.0**: Tests & train enum
  ([`bd7b500`](https://github.com/IDUclub/IduEdu/commit/bd7b50021becdbebad5a4b94a0e76c69bc2e4a22))

- **graph_transformer**: Added module for converting graph to GeoDataFrame
  ([`253fbdb`](https://github.com/IDUclub/IduEdu/commit/253fbdb8ea19a2b0b6cf3c54a6f5f4f354bc8cc4))

- **matrix_builder**: New Numba accelerated matrix computation instead networkit spsp
  ([`24cb5ec`](https://github.com/IDUclub/IduEdu/commit/24cb5ec5ce32204c7f227cadc778453a621fa9df))

- **overpass_cache**: - caching overpass requests
  ([`e64d746`](https://github.com/IDUclub/IduEdu/commit/e64d7468feee6ace0e40f2a8a5e3c323650c0f3a))

### Refactoring

- **0.5.3**: Added coordinate rounds in any graph geometry
  ([`7c8971a`](https://github.com/IDUclub/IduEdu/commit/7c8971a4396f00008ebca158527a0acc57f25d71))

- **get_any_graph**: Added crs as optional and exception
  ([`8b1c371`](https://github.com/IDUclub/IduEdu/commit/8b1c3719a9b14a7d64fbfc27fee986e8c60e07a7))

- **get_any_graph**: Updated example
  ([`7808f0a`](https://github.com/IDUclub/IduEdu/commit/7808f0a36e51a444ab971ae1c1e65090e31807ef))

- **graph_transformer**: Edges and nodes to gdf made shorter
  ([`7f1b969`](https://github.com/IDUclub/IduEdu/commit/7f1b969cd113607e720b96a49db78639525cab0a))

### Testing

- - added conftest.py
  ([`20f3720`](https://github.com/IDUclub/IduEdu/commit/20f372001bfb5067cf48774c5f6767b78ef9c8c9))

- - added some tests
  ([`560aa82`](https://github.com/IDUclub/IduEdu/commit/560aa8246da4b674e79275e6922de126ec9dce96))
