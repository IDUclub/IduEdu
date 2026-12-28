# iduedu-rs

Rust core of [IduEdu](https://github.com/IDUclub/IduEdu), compiled with [maturin](https://www.maturin.rs/) into the
extension module `iduedu._rust`. It is not a separate package: `pip install iduedu` ships it inside the wheels, and
building IduEdu from source builds it.

## Contents

- `src/csr.rs`: borrowed CSR view with validation, the edge-list → CSR builder (parallel arcs merged with min or max)
  and the transpose.
- `src/dijkstra.rs`: Dijkstra searches (one or many sources, cutoff, early exit on targets, predecessors, nearest
  source) with packed heap keys, one state word per node (cost and settled flag) and reusable per-search buffers;
  route reconstruction.
- `src/bidirectional.rs`: bidirectional Dijkstra for point-to-point queries (searches from both ends, stops where
  they meet), optionally avoiding nodes and arcs out of the source.
- `src/astar.rs`: A* with the straight distance between node coordinates as the estimate, scaled by the smallest
  cost per metre of the graph's own arcs; arcs of zero cost add a slack that keeps the results exact.
- `src/yen.rs`: Yen's k shortest loopless routes (Lawler's rule, spur searches in parallel).
- `src/alt.rs`: ALT, A* with landmarks: landmark choice (farthest first) and the cost tables to and from them.
- `src/ch.rs`: contraction hierarchy (edge-difference order, bounded witness searches) and many-to-many cost
  tables from upward searches joined through buckets, with stall on demand and the cutoff.
- `src/penalty.rs`: alternative routes by the penalty method (the streets of every route found get dearer).
- `src/components.rs`: connected and strongly connected components.
- `src/analysis.rs`: cut-off searches that sum node values around every source (with distance decay; dense sources in
  batches of 4 or 8 that share one label-correcting search), spread values from their own nodes, find the nearest objects, and Brandes betweenness for nodes and arcs in several cost bands.
- `src/chains.rs`: one kernel, `merge_oriented`, merges edges through nodes of degree two: street segments into the
  junction-to-junction edges of the builders, and the edges of a finished graph (`simplify_graph`). Edges are joined
  only when they carry equal tags, so bridges and tunnels stay separate; two-way edges drawn against the chain are
  turned, one-way edges join only head to tail and never with two-way ones, and nodes marked to keep stay.
- `src/flows.rs`: flow assignment along shortest-path forests. Every cluster of sources runs one multi-source
  search of `dijkstra.rs` (costs summed in float32); destinations weighted by attraction and
  a decay (gaussian, exponential, flat) share the cluster's flow, which is carried back along the tree onto
  the arcs. Clusters run in parallel.
- `src/trips.rs`: given trips summed on the arcs by period. Every origin runs one search that stops when all its
  destinations are settled. The sums are fixed-point, so they do not depend on the number of threads.
- `src/passengers.rs`: people in the vehicles of a timetable. For every 8 destinations a pass over all vehicle legs
  backwards in time finds the best way on from every stop at every moment (with weights of waiting and walking, a price
  of a transfer, crowding and the chance to get in), and a pass forwards carries the people of all origins and splits
  them over the ways within a tolerance. `fit_shares` finds how many get into every vehicle with limited places.
- `src/steiner.rs`: group Steiner forest on a weighted, undirected CSR. One multi-source search assigns nodes
  to terminal groups. Kruskal selects Voronoi boundary links, which are expanded along predecessor paths.
- `src/split.rs` splits edges at object projections. It returns flat piece coordinates, source edge positions,
  and cut positions for resolving the endpoints in the graph layer.
- `src/pt_routes.rs`: public-transport routes from their OSM relations (the ground modes and the subway), all in
  one call: the ways of each route stitched in member order into its path (pieces ordered by the shortest total
  join, cut at holes over 1 km), stops paired with platforms, a part turned round when its stops clearly run
  against it, and the stop nodes, platform nodes, travel edges with their length-weighted speed and boarding
  edges. Its geometry repeats GEOS (`project`, `interpolate`, point-to-line distance, line centroid) operation for
  operation, so it gives what shapely gave.
- `src/pbf.rs`: reading OSM `.pbf` files (`osmpbf` crate): ways by Overpass tag filter with their node locations,
  nodes and relations by id, tag or member, tagged nodes, ways and relations by groups of filter clauses (any group
  matching, for `get_osm_features`), the header. Blocks are decoded in parallel; the first pass records a
  block index (offsets and id ranges) so later queries read only the blocks they need. Backs `PbfSource`.
- `src/pbf_write.rs`: writing `.pbf` files (zlib blocks, dense nodes, no metadata): per-territory extracts of a
  larger file in one pass (`split_by_polygons`) and small files from element lists.
- `src/lib.rs`: PyO3 bindings (`CsrGraph`, `build_csr`, `reconstruct_paths`, `connected_components`,
  `strongly_connected_components`, `PbfFile`, `write_pbf`, `merge_oriented_chains`, `split_edges`, `parse_pt_routes`), abi3 for
  CPython 3.11+. Every kernel releases the GIL; parallel kernels use rayon.

The Python layer calls these only through `iduedu/graph/` (`adjacency.py`, `routing.py`, `components.py`,
`within.py`, `centrality.py`, `flows.py`, `steiner.py`, `simplify.py`, `editors.py`), `iduedu/osm_pbf/` (`reader.py`, `extract.py`), the edge merging of
`drive_walk_builders.py` and the route parser of `iduedu/overpass/parsers.py`.

## Development

```bash
uv sync --all-groups                       # builds the extension into the editable install
(cd rust && cargo fmt --check && cargo clippy --release --all-targets -- -D warnings && cargo test --release)
uv run maturin build --release             # wheel into rust/target/wheels
```

The crate version is kept in sync with `pyproject.toml` by python-semantic-release; never bump it by hand.
