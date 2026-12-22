"""The driving layer of a walk-drive graph, which objects on foot cannot be attached to."""

import geopandas as gpd

#: ``type`` of the nodes of the driving layer: a traveller there sits in a car.
DRIVE_NODE_TYPE = "drive"


def _in_car(nodes: gpd.GeoDataFrame):
    """Mask of the driving-layer nodes, or None when the graph has no such layer beside others."""
    if "type" not in nodes.columns:
        return None
    mask = nodes["type"].astype(object).eq(DRIVE_NODE_TYPE).to_numpy(dtype=bool)
    return mask if mask.any() and not mask.all() else None


def nodes_on_foot(nodes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Nodes objects may be matched to: all but the driving layer, which repeats the places of walking nodes."""
    in_car = _in_car(nodes)
    return nodes if in_car is None else nodes[~in_car]


def edges_on_foot(nodes: gpd.GeoDataFrame, edges: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Edges objects may be matched to: all but those with an end in the driving layer."""
    in_car = _in_car(nodes)
    if in_car is None:
        return edges
    driving = nodes.index[in_car]
    return edges[~(edges["u"].isin(driving) | edges["v"].isin(driving))]
