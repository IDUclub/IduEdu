# AGENTS.md

Guidance for any coding agent (Claude Code, Cursor, Copilot, Codex, Aider, Windsurf, etc.) working in this
repository. All commands below are plain shell/CLI and assume no specific agent or IDE.

## graphify

graphify builds a knowledge graph of the codebase in `graphify-out/` with god nodes, community structure, and
cross-file relationships. Prefer it over blind grep/file-walking when answering questions about the codebase.

`graphify-out/` is git-ignored and is not shipped with the repository. Generate it manually when you start working
with an agent: use the `/graphify .` command or skill if your runtime has one, or run
`uv tool run --from graphifyy graphify update .` (AST-only, no API cost). The rules below apply once it exists.

If your runtime exposes a `/graphify` command or a graphify skill, use it first. Otherwise run the CLI through
uv tool as `uv tool run --from graphifyy graphify <command>` (the PyPI package is `graphifyy`, while the executable
is `graphify`). If uv cannot run the tool, fall back to reading `graphify-out/graph.json` or
`graphify-out/GRAPH_REPORT.md` directly.

Rules:

- For codebase questions, first run `uv tool run --from graphifyy graphify query "<question>"` when
  graphify-out/graph.json exists. Use `uv tool run --from graphifyy graphify path "<A>" "<B>"` for relationships and
  `uv tool run --from graphifyy graphify explain "<concept>"` for focused concepts. These return a scoped subgraph,
  usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip
  graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to
  use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough
  context.
- After modifying code, run `uv tool run --from graphifyy graphify update .` to keep the graph current
  (AST-only, no API cost).

# Project guide

## Project Overview

**IduEdu** is a Python library for building and analyzing multi-modal city transport networks from OpenStreetMap and
GTFS Schedule data. It downloads OSM data via Overpass API (or reads local `.osm.pbf` files with its Rust
reader), reads local GTFS feeds, constructs `drive`, `walk`, and `public transport` graphs, joins them into intermodal
networks, and computes OD-matrices and routes with Dijkstra kernels written in Rust.

Python 3.11–3.14. Package manager: **uv** (`uv.lock` is generated locally and not committed). Build
backend: maturin; the graph kernels are a Rust crate in `rust/` compiled into the extension `iduedu._rust` (PyO3, abi3),
so a stable Rust toolchain (1.82+) is needed to build from source.

## Commands

```bash
# Install dev dependencies (builds the Rust extension; rerun after editing rust/)
uv sync --all-groups

# Rust core: format, lint, unit tests (or: make rust-check)
cd rust && cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release

# Run all unit tests (fast, no network)
uv run pytest

# Run a single test file
uv run pytest tests/test_urban_graph_unit.py -v

# Run a single test by name
uv run pytest tests/test_urban_graph_unit.py -k "test_name" -v

# Run network tests (calls Overpass API — requires internet)
uv run pytest --run-network

# Network tests on tests/data/osm_1114252.osm.pbf instead of Overpass (auto, the default, falls back to it)
uv run pytest --run-network --osm-source=pbf

# Run with coverage
uv run pytest --cov=iduedu --cov-report=term-missing

# Format code
uv run isort iduedu
uv run black iduedu

# Lint
uv run pylint iduedu
uv run isort --check-only iduedu
uv run black --check iduedu

# Build docs (English, then Russian into html/ru)
uv run sphinx-build -b html docs docs/_build/html
uv run sphinx-build -b html -D language=ru -d docs/_build/doctrees-ru docs docs/_build/html/ru

# Russian translation of the docs: add new/changed text to the catalogues, then check nothing is untranslated
uv run python docs/i18n.py update                   # or: make docs-i18n
uv run python docs/i18n.py check                    # or: make docs-i18n-check (CI fails on untranslated text)
```

**Rust note:** `uv sync` rebuilds the extension when `rust/Cargo.toml` or `rust/src/**/*.rs` change (`[tool.uv]
cache-keys`); `uv run maturin develop --release` rebuilds it by hand. Coverage measures the Python layer only; the Rust
kernels have their own `cargo test` and the Python-level checks in `tests/test_rust_unit.py`.

## Architecture

### Core data structure: `UrbanGraph`

`iduedu/graph/urban_graph.py` — The central class. Unlike NetworkX, it stores the graph as two GeoDataFrames:

- `nodes_gdf` — point geometries, unique index = node ID
- `edges_gdf` — required columns: `u`, `v`, `geometry`, `length_meter`, `time_min`; multigraph adds `k`

The adjacency matrix (`scipy.sparse.csr_matrix`) is built lazily via `update_adjacency_matrix()` and stored on the
object. `routing._prepare_graph` rebuilds it when the node order, the weight name, the weight or direction values
(also edited in place) or the `u`/`v` columns change: copies of those columns are kept in the `_SOURCE` slot of
`_csr_cache`. Only in-place edits of `u`/`v` values go unnoticed.

Default weight for routing: `time_min`. Alternative: `length_meter`.

### Module layout

```
iduedu/
  __init__.py        — re-exports everything from _api.py (public surface)
  _api.py            — single import hub; all public symbols come from here
  example_data.py    — load_example(): ready data of one district (files of the repository, downloaded once)
  _renamed.py        — renamed_parameters(): old keyword names accepted with a FutureWarning until 4.0
  config.py          — global config (OSM source, Overpass URL, cache, rate limits, logging)
  graph/
    urban_graph.py   — UrbanGraph class (data + adjacency matrix + method dispatch)
    adjacency.py     — build_adjacency_matrix() from edges_gdf → CSR
    components.py    — connected/weakly/strongly connected component algorithms
    editors.py       — subgraph_by_nodes, clip, join, relabel (also by coordinates), project_objects2urban_graph,
                       UrbanGraphChanges and apply_urban_graph_changes (delete, update, add)
    edits.py         — GraphEdits, resolve_graph_edits(): scenario edits stored as lines, bound to the graph
    edit_crossings.py — ends, levels, crossings and given nodes of added lines, warnings of the editor report
    gaps.py          — find_network_gaps(), close_network_gaps(): footpaths that stop short of a nearby street
    transformers.py  — keep_largest_component, simplify_multiedges, to_directed/undirected
    simplify.py      — simplify_graph(): chains through nodes of degree two merged, two-way edges turned
    routes.py        — UrbanGraph.routes (route_key index, pruned to keys edges use); route_edges, route_stops,
                       routes_in_area
    routing.py       — Dijkstra wrappers (single/multi-source, parallel, OD matrix; distances, paths or both) and
                       the point-to-point kernels behind them (bidirectional, A*, ALT landmarks cached per matrix)
    timetable.py     — normalize, prune and combine trip times by pattern, trip and stop position
    timetable_routing.py — compile trips onto CSR arcs for departure and arrive-by searches; reduce time windows
                       (plain windows share one kernel run per window: WindowClockSearch)
    point_to_point.py — shortest_path (bidirectional, A*, ALT, Dijkstra), alternative_paths (penalty method),
                       k_shortest_paths (Yen)
    routing_result.py — ShortestPathResult: distances with eager or lazy (predecessor-tree) paths
    shortest_paths.py — public re-exports of the routing API, path_to_edges()
    adapters.py      — UrbanGraph ↔ NetworkX conversion
    nx_utils.py      — legacy NetworkX helpers (optional dep, soft-imported)
    validation.py    — node/edge schema validation, CRS sync
    graph_inputs.py  — nearest_nodes(), resolve_graph_nodes_input() helpers
    layers.py        — the driving layer of a walk-drive graph (nodes of type "drive"), left out of object matching
    segments.py      — unique_segments(): every physical segment of the geometry once
    within.py        — sums of node values within a travel cost (shared by stats, aggregations, centralities)
    stats.py         — graph_stats(), edge_stats(), transport_stats(), local_stats(), route_directness()
    aggregations.py  — nearest_objects(), aggregate_objects(), diversity(): objects around origins along the network
    centrality.py    — centrality() (reach, harmonic, gravity, betweenness) and edge_betweenness()
    flows.py         — assign_flows(): trips from clusters of sources spread over destinations and summed
                       on the edges along shortest-path forests
    trips.py         — assign_trips(): a table of trips (origin, destination, departure, trips) on the network by
                       period, in vehicles with a timetable (TripFlows, route_loads)
    passengers.py    — VehicleLoads: people in vehicles with felt minutes, near-equal ways, crowding and full
                       vehicles; settle() repeats the loading until the loads agree with the places
    traffic.py       — assign_traffic(): car trips at user equilibrium (BPR, bi-conjugate Frank–Wolfe),
                       add_road_capacity()
    turns.py         — TurnGraph: turn_cost of routes, matrices, betweenness and flows (states are the arcs);
                       route_spread: runs with randomly felt street costs
    street_appeal.py — find_courtyards() from buildings and streets, add_felt_cost(): factors of street classes
    steiner.py       — steiner_tree(), steiner_tree_csr(): connect terminal groups at low total cost
    elevation.py     — add_elevation() (raster, points or contours; grades, bridges and tunnels), apply_grade_speed()
    io.py            — .urbangraph archive read/write
  _rust.pyi        — type stubs of the compiled extension built from rust/
  graph_builders/
    drive_walk_builders.py      — get_drive_graph(), get_walk_graph()
    bike_builders.py            — get_bike_graph(): cycle infrastructure and level of traffic stress
    street_builders.py          — get_street_graph(): one network with walk/drive/bike flags; mode_graph()
    walk_drive_builders.py      — get_walk_drive_graph(), join_walk_drive_graph(): walking and driving layers with
                                  car_access and parking edges between them
    public_transport_builders.py — get_public_transport_graph()
    gtfs_builders.py            — get_gtfs_public_transport_graph()
    intermodal_builders.py      — get_intermodal_graph(), join_pt_walk_graph()
    osm_timetable.py            — generate_timetable(): regular trips from OSM run times and route headways
    headway_model.py            — estimate route headways from OSM route, stop and neighbourhood features
  gtfs/
    reader.py        — local GTFS directory/ZIP loading
    validation.py    — GTFS table and reference validation
    merge.py         — merge_gtfs_feeds(), deduplicate_across_feeds(): several feeds into one
    service_days.py  — calendar/calendar_dates → service days for average-day boarding waits
  osm_pbf/           — local .osm.pbf files instead of Overpass (read and written by the Rust core)
    reader.py        — PbfSource: answers the Overpass queries of the builders from a file; snapshot_time()
    filters.py       — Overpass tag-filter parser (parse_way_filter, WayFilter)
    extract.py       — split_by_polygons(): per-city files from a regional extract in one pass
    download.py      — download_osm_pbf(): smallest covering Geofabrik extract, cached, cut to a territory
  overpass/
    downloaders.py   — Overpass HTTP requests with retry/rate-limit; dispatch to osm_pbf in pbf mode
    parsers.py       — JSON → GeoDataFrame (nodes/edges); routes parsed by the Rust kernel (pt_routes.rs)
    cache.py         — file-based JSON cache for Overpass responses
    features.py      — get_osm_features(): any tagged nodes/ways/relations as a GeoDataFrame (Overpass or pbf)
  constants/
    transport_specs.py — TransportSpec, TransportRegistry, DEFAULT_REGISTRY
    headway_models.json — fitted headway model parameters by transport mode
    highway_enums.py   — HighwayType enum
    network_enums.py   — network type enums
rust/                — Rust core, compiled into iduedu._rust (see rust/README.md)
  src/csr.rs         — CSR view and validation, edge list → CSR (parallel arcs merged by min/max), transpose
  src/dijkstra.rs    — Dijkstra (multi-source, cutoff, early exit, predecessors, nearest source), route rebuild
  src/timetable.rs   — timetable searches with a clock, boarding limits and minimum transfer times; windows of
                       departures searched latest first, pruned by the arrivals of later departures
  src/timetable_paths.rs — Yen and penalty routes with timetable costs
  src/bidirectional.rs — bidirectional Dijkstra for point-to-point queries (optionally avoiding nodes and arcs)
  src/astar.rs       — A* with a straight-distance estimate scaled by the graph's own cheapest cost per metre
  src/yen.rs         — Yen's k shortest loopless routes
  src/alt.rs         — ALT (A* with landmarks): landmark choice and cost tables
  src/ch.rs          — contraction hierarchy and bucket many-to-many cost tables (od_matrix method="ch")
  src/penalty.rs     — alternative routes by the penalty method
  src/components.rs  — connected and strongly connected components
  src/analysis.rs    — sums of node values within a travel cost (gather/scatter, decay; batches of neighbouring
                       sources), nearest objects, betweenness
  src/chains.rs      — one chain kernel (merge_oriented): street segments into junction-to-junction edges and the
                       edges of a finished graph (simplify_graph); only across equal tags, two-way edges turned,
                       one-way edges head to tail
  src/flows.rs       — flow assignment: one multi-source search per cluster (the shared dijkstra.rs one), flows
                       carried back along the tree, clusters in parallel
  src/trips.rs       — given trips summed on the arcs by period: one search per origin
  src/passengers.rs  — people in the vehicles of a timetable: per 8 destinations a pass back in time for the best
                       ways on and a pass forwards that carries and splits the people; boarding shares of full vehicles
  src/steiner.rs     — Mehlhorn group Steiner forest: Voronoi boundaries, Kruskal and path expansion
  src/split.rs       — split_edges(): pieces and endpoint cut positions for object projection in graph/editors.py
  src/pt_routes.rs   — public-transport routes (ground and subway), all at once: ways stitched into paths,
                       stops paired with platforms, stop/platform nodes, travel and boarding edges (geometry as
                       GEOS computes it)
  src/pbf.rs         — .pbf reading (osmpbf, parallel, block index): ways by tag filter, nodes, relations, header;
                       tagged nodes, ways and relations by groups of filter clauses (get_osm_features)
  src/pbf_write.rs   — .pbf writing: per-territory extracts (osm_pbf/extract.py) and files from element lists
  src/lib.rs         — PyO3 bindings: CsrGraph, build_csr, reconstruct_paths, *_components, PbfFile, write_pbf,
                       merge_oriented_chains, split_edges, parse_pt_routes
```

### Data flow

```
Overpass API                       Local .osm.pbf (config.set_osm_source("pbf"))
  → downloaders.py (HTTP + cache)    → osm_pbf/ (same Overpass-shaped elements)
  → parsers.py (JSON → GeoDataFrame)
  → graph_builders/ (GeoDataFrame → UrbanGraph)

Local GTFS directory/ZIP
  → gtfs/ (tables + validation)
  → gtfs_builders.py (schedule aggregation → UrbanGraph)

UrbanGraph layers
  → intermodal_builders.py (UrbanGraph + UrbanGraph → joined UrbanGraph)
  → graph/editors.py (project objects onto graph)
  → graph/routing.py → iduedu._rust (CSR Dijkstra → distances, paths, OD matrix)
```

### Public transport speed model

`TransportSpec` (frozen dataclass) encodes per-mode physics and OSM boarding waits: `vmax_tech_kmh`, `accel_dist_m`,
`brake_dist_m`, `base_speed_kmh`, `dwell_min`, `avg_wait_time_min`, and optionally `long_speed_kmh` with
`speed_half_length_m` (free speed growing with segment length; set for tram and train). `DEFAULT_REGISTRY` covers
bus/trolleybus/tram/subway/monorail/taxi; `DEFAULT_REGISTRY_W_TRAIN` adds train. `OSM_ROUTE_ALIASES` maps OSM
`light_rail` to `tram` and `share_taxi` to `taxi`. Pass a custom `TransportRegistry` to
`get_public_transport_graph()` to override speeds or waiting times. GTFS boarding waits are schedule-derived and do not use the registry.

### Test organization

Tests are split into `_unit` (no network, fast) and `_network` (real OSM data). Network test modules are listed in
`conftest.py::NETWORK_ONLY_TEST_MODULES` and are excluded from collection unless `--run-network` is passed. They read
Overpass, or the OSM file of the test territory in the repository (`tests/data/osm_1114252.osm.pbf`, 0.8 MB) when
Overpass does not answer; `--osm-source=overpass|pbf|auto` forces one.
Network tests check real data only; options and edge cases belong in the unit tests with mocked responses.

Pytest markers: `unit`, `integration`, `network`, `slow`, `rust`.

Shared fixtures in `tests/conftest.py`: `territory_osm_id` (OSM relation 1114252), `osm_source` (Overpass or the
PBF fallback; a `pytest_runtest_protocol` hook switches to the file only around network tests, so unit tests in the
same run keep their mocked Overpass), `bounds`, `intermodal_graph` (session-scoped, downloaded once per network run).

Object factories for unit tests: `tests/factories.py`.

Every public function and every public method of the main classes has a section `Examples:` in its docstring.
`tests/test_docstring_examples_unit.py` fails when one is missing, runs them all and compares the printed output. The
examples start with `iduedu.load_example(...)`; the test reads OSM from the repository file and puts `gtfs.zip` and
`tram.zip` into the working folder. Mark lines that download from the internet with `# doctest: +SKIP`.

### Documentation in two languages

English is the source; Russian lives in gettext catalogues `docs/locale/ru/LC_MESSAGES/<page>.po` (pages, notebook
markdown and the docstrings autodoc shows). `docs/conf.py` sets `locale_dirs`, one catalogue per page and the
language switch in the header of the Shibuya theme (`docs/_ext/navigation.py`: the Russian site is the `ru/`
subdirectory of the English one).
**Whenever English text changes — a page, a notebook text cell, a public docstring — run `docs/i18n.py update`,
translate every empty or `#, fuzzy` entry (keep markup, roles, literals and links; decimal commas in Russian prose)
and finish with `docs/i18n.py check`.** Containers of nested lists (`Text:  - a - b`) stay identical to the
English; the update step keeps them so. Translations on MyST pages (`.md`, including the `Config` docstrings on
`configuration.md`) are parsed as Markdown: roles there are `{func}`, not `:func:`.

### Search engines and AI assistants

`docs/_ext/discover.py` writes page descriptions, Open Graph tags, `sitemap.xml`, `llms.txt`, `llms-full.txt` and
redirects from removed pages (`REDIRECTS`). Every page starts with `.. meta::` (`:title:` worded as people search for
the task, `:description:` up to 300 characters; `html_meta` in the front matter of a `.md` page). A new public
function goes into the table of `docs/llms.md`; the English build warns when one is missing.

### Documentation pages and figures

The main page (`docs/index.rst`, layout in `docs/_static/home.css`) shows six maps from `docs/home_maps.py` (output in
`docs/home/`, committed); installation and first examples are in `docs/start.rst`. Method pages are grouped as
`docs/building/`, `docs/graph/`, `docs/routing/` and `docs/analysis/`; a method page has the
sections Overview, Inputs, Method, Outputs, Functions (autosummary with `:toctree: ../api/generated`), Figures,
Limitations, References and Example notebook. Figures come from `docs/figures/make_figures.py` (output in the
git-ignored `docs/figures/out/`) and are published on the `assets` branch, linked as
`https://raw.githubusercontent.com/IDUclub/IduEdu/assets/<name>.png`. Notebooks in `docs/examples/` are stored with
their outputs (`nb_execution_mode = "off"`).

`README_RU.md` mirrors `README.md`. Update both when changing either one.

### Coding conventions

- Line length: 120 characters (black + pylint)
- Imports sorted with isort (multi-line style 3, trailing comma)
- `isort` skips `__init__.py` files
- All public API must be reachable via `from iduedu import ...` through `_api.py`
- NetworkX is an **optional** dependency — always soft-import it inside `try/except ModuleNotFoundError` and check
  `exc.name == "networkx"` before re-raising
- Compiled kernels live in the Rust crate `rust/` (`csr.rs`, `dijkstra.rs`, `components.rs`, bindings in `lib.rs`)
  and are called only through the `graph/` layer (`adjacency.py`, `routing.py`, `timetable_routing.py`,
  `components.py`, `within.py`, `centrality.py`, `flows.py`, `trips.py`, `passengers.py`, `traffic.py`, `steiner.py`, `simplify.py`, `editors.py`), `osm_pbf/` (`reader.py`,
  `extract.py`), the edge merging of `drive_walk_builders.py` and the route parser of `overpass/parsers.py`, never
  directly from builders or the public API. Keep `iduedu/_rust.pyi` in sync with the bindings. Kernels release the GIL
  and run parallel work on rayon; `max_workers` maps to the number of rayon threads
