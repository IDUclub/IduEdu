# pylint: disable=unused-import
from .config import use_pbf
from .constants.transport_specs import DEFAULT_REGISTRY, DEFAULT_REGISTRY_W_TRAIN, TransportRegistry, TransportSpec
from .example_data import load_example
from .graph import (
    GraphEdits,
    SteinerTree,
    TripFlows,
    UrbanGraph,
    UrbanGraphChanges,
    add_elevation,
    add_felt_cost,
    add_road_capacity,
    aggregate_objects,
    apply_grade_speed,
    apply_urban_graph_changes,
    assign_flows,
    assign_traffic,
    assign_trips,
    centrality,
    clip_urban_graph,
    close_network_gaps,
    connected_components,
    consolidate_intersections,
    coordinate_node_ids,
    diversity,
    edge_betweenness,
    edge_stats,
    find_courtyards,
    find_network_gaps,
    graph_stats,
    group_distances_csr,
    join_urban_graphs,
    keep_largest_connected_component,
    largest_component,
    largest_connected_component,
    largest_strongly_connected_component,
    largest_weakly_connected_component,
    local_stats,
    nearest_edges,
    nearest_nodes,
    nearest_objects,
    number_connected_components,
    number_strongly_connected_components,
    number_weakly_connected_components,
    nx_graph2urban_graph,
    project_objects2urban_graph,
    read_urban_graph,
    relabel_urban_graph,
    resolve_graph_edits,
    route_directness,
    route_edges,
    route_stops,
    routes_in_area,
    simplify_graph,
    simplify_multiedges,
    steiner_tree,
    steiner_tree_csr,
    streets_per_node,
    strongly_connected_components,
    subgraph_by_nodes,
    to_directed,
    to_undirected,
    transport_stats,
    unique_segments,
    urban_graph2nx_graph,
    validate_graph,
    weakly_connected_components,
    write_urban_graph,
)
from .graph.shortest_paths import (
    ShortestPathResult,
    alternative_paths,
    dijkstra_parallel,
    iter_od_matrix,
    k_shortest_paths,
    multi_source_dijkstra,
    multi_source_dijkstra_nearest_source,
    od_matrix,
    path_to_edges,
    shortest_path,
    single_source_dijkstra,
    single_source_dijkstra_path,
)
from .graph_builders.bike_builders import get_bike_graph
from .graph_builders.drive_walk_builders import get_drive_graph, get_walk_graph
from .graph_builders.gtfs_builders import get_gtfs_public_transport_graph
from .graph_builders.intermodal_builders import get_intermodal_graph, join_pt_walk_graph
from .graph_builders.osm_timetable import generate_timetable
from .graph_builders.public_transport_builders import get_public_transport_graph
from .graph_builders.street_builders import get_street_graph, mode_graph
from .graph_builders.walk_drive_builders import get_walk_drive_graph, join_walk_drive_graph
from .gtfs.merge import deduplicate_across_feeds, merge_gtfs_feeds
from .osm_pbf import (
    PbfSource,
    download_geofabrik_region,
    download_osm_pbf,
    find_geofabrik_region,
    geofabrik_regions,
    snapshot_time,
    split_by_polygons,
)
from .overpass.downloaders import get_4326_boundary
from .overpass.features import get_osm_features


def _missing_optional_function(name: str, import_error: ModuleNotFoundError):
    def _missing(*args, **kwargs):
        raise ImportError(f"{name} requires optional NetworkX support.") from import_error

    return _missing


try:
    from .graph.nx_utils import (
        clip_nx_graph,
        gdf2graph,
    )
    from .graph.nx_utils import gml2nx_graph as read_gml
    from .graph.nx_utils import (
        graph2gdf,
        keep_largest_nx_component,
    )
    from .graph.nx_utils import nx_graph2gml as write_gml
    from .graph.nx_utils import reproject_nx_graph as reproject_graph
except ModuleNotFoundError as exc:
    if exc.name != "networkx":
        raise
    clip_nx_graph = _missing_optional_function("clip_nx_graph", exc)
    gdf2graph = _missing_optional_function("gdf2graph", exc)
    graph2gdf = _missing_optional_function("graph2gdf", exc)
    keep_largest_nx_component = _missing_optional_function("keep_largest_nx_component", exc)
    read_gml = _missing_optional_function("read_gml", exc)
    reproject_graph = _missing_optional_function("reproject_graph", exc)
    write_gml = _missing_optional_function("write_gml", exc)
