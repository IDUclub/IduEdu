"""Group Steiner forest approximation on an urban graph or a sparse matrix."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from iduedu import _rust
from iduedu.graph.adjacency import _csr
from iduedu.graph.routing import _prepare_graph, _resolve_cutoff
from iduedu.graph.urban_graph import UrbanGraph

Groups = Mapping[Any, Iterable[Any]] | Sequence[Iterable[Any]] | pd.Series


@dataclass(frozen=True)
class SteinerTree:
    """The links and distinct edges of a group Steiner forest.

    Attributes:
        links: DataFrame of ``group_a``, ``group_b``, ``cost``, and ``path`` in selection order.
            Each path lists node ids in the original graph.
        edges: Original edge rows for an urban graph, or a DataFrame of ``u``, ``v``, and ``cost`` for a sparse matrix.
        cost: Total weight of the distinct edges.
        components: Series indexed by group label with consecutive component ids, starting at zero.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> homes = walk.nearest_nodes(iduedu.load_example("buildings").nlargest(4, "resident_number"))
        >>> groups = {f"house {number}": [node] for number, node in enumerate(homes)}
        >>> tree = iduedu.steiner_tree(walk, groups, weight="length_meter")
        >>> tree.links[["group_a", "group_b", "cost"]].round(0)
           group_a  group_b    cost
        0  house 2  house 3   494.0
        1  house 0  house 2   977.0
        2  house 0  house 1  1053.0
    """

    links: pd.DataFrame
    edges: pd.DataFrame
    cost: float
    components: pd.Series


def _group_positions(groups, index, *, positions=False):
    if isinstance(groups, pd.Series):
        items = (
            (label, values.index) for label, values in groups.groupby(groups, sort=False, dropna=False, observed=True)
        )
    elif isinstance(groups, Mapping):
        items = groups.items()
    else:
        items = enumerate(groups)

    labels, nodes, offsets = [], [], [0]
    for label, members in items:
        members = list(members)
        if not members:
            raise ValueError(f"group {label!r} is empty")
        if positions:
            for node in members:
                if not isinstance(node, Integral) or isinstance(node, (bool, np.bool_)) or not 0 <= node < len(index):
                    raise ValueError(f"unknown node position {node!r} in group {label!r}")
        mapped = index.get_indexer(members)
        if (mapped < 0).any():
            missing = [members[i] for i in np.flatnonzero(mapped < 0)[:10]]
            raise ValueError(f"unknown node ids in group {label!r}: {missing!r}")
        labels.append(label)
        nodes.extend(mapped)
        offsets.append(len(nodes))
    return pd.Index(labels, tupleize_cols=False), np.asarray(nodes, dtype=np.int32), np.asarray(offsets, dtype=np.int64)


def _matrix_graph(matrix):
    if matrix.format == "csr":
        csr = matrix
    else:
        coo = matrix.tocoo()
        keep = (coo.row != coo.col) & np.isfinite(coo.data)
        with np.errstate(over="ignore"):
            csr = _csr(
                matrix.shape[0],
                coo.row[keep].astype(np.int64),
                coo.col[keep].astype(np.int64),
                coo.data[keep].astype(np.float32),
            )
    with np.errstate(over="ignore"):
        weights = np.asarray(csr.data, dtype=np.float32)
    bad = ~np.isfinite(weights)
    negative = weights < 0
    if negative.any():
        nz = np.flatnonzero(negative)
        rows = np.searchsorted(csr.indptr, nz, side="right") - 1
        bad[nz] |= rows == csr.indices[nz]
    if bad.any():
        weights = np.where(bad, np.float32(np.inf), weights)
    return _rust.CsrGraph(
        np.ascontiguousarray(csr.indptr, dtype=np.int32),
        np.ascontiguousarray(csr.indices, dtype=np.int32),
        np.ascontiguousarray(weights),
    )


def _matrix_index(matrix):
    if not sparse.issparse(matrix) or matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be a square SciPy sparse matrix or array")
    if matrix.shape[0] > np.iinfo(np.int32).max or matrix.nnz > np.iinfo(np.int32).max:
        raise ValueError("matrix exceeds the int32 CSR size limit")
    if np.issubdtype(matrix.dtype, np.complexfloating):
        raise ValueError("matrix weights must be real")
    return pd.RangeIndex(matrix.shape[0])


def _run(graph, groups, index, max_workers):
    labels, nodes, offsets = groups
    if not labels.empty:
        ends, costs, (paths, cuts), arcs, weights, components = graph.steiner_tree(nodes, offsets, max_workers)
    else:
        ends = arcs = np.empty((0, 2), dtype=np.int32)
        costs = weights = np.empty(0, dtype=np.float64)
        paths = components = np.empty(0, dtype=np.int32)
        cuts = [0]
    links = pd.DataFrame(
        {
            "group_a": labels.take(ends[:, 0]),
            "group_b": labels.take(ends[:, 1]),
            "cost": costs,
            "path": [index.take(paths[start:end]).tolist() for start, end in zip(cuts[:-1], cuts[1:])],
        }
    )
    return links, arcs, weights, pd.Series(components, index=labels, name="component")


def _edge_rows(edges, index, arcs, weight):
    if arcs.size == 0:
        return edges.iloc[:0].copy()
    u, v = index.get_indexer(edges["u"]), index.get_indexer(edges["v"])
    n = len(index)
    keys = np.minimum(u, v).astype(np.int64, copy=False) * n + np.maximum(u, v)
    tree_keys = arcs[:, 0].astype(np.int64) * n + arcs[:, 1]
    rows = np.flatnonzero(np.isin(keys, tree_keys))
    # lexsort is stable, so equal weights keep the original edge row order.
    order = np.lexsort((edges[weight].to_numpy()[rows], keys[rows]))
    rows = rows[order]
    sorted_keys = keys[rows]
    first = np.ones(len(rows), dtype=bool)
    first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    if np.count_nonzero(first) != len(tree_keys):
        raise KeyError("tree arcs must correspond to edge rows")
    return edges.iloc[rows[first][np.searchsorted(sorted_keys[first], tree_keys)]].copy()


def steiner_tree(
    urban_graph: UrbanGraph, groups: Groups, *, weight: str = "time_min", max_workers: int | None = None
) -> SteinerTree:
    """Connect groups of nodes in an urban graph with Mehlhorn's Steiner forest approximation.

    Each group is contracted at zero cost. A directed edge can be used in either direction,
    at the cheapest weight between its endpoints. Each selected edge keeps its original row and index.

    Args:
        urban_graph: Graph whose nodes and edges can be used.
        groups: Mapping from group labels to node ids, sequence of groups numbered from zero,
            or Series indexed by node id with group labels as values.
        weight: Edge cost column.
        max_workers: Number of Rust worker threads. By default, use the shared Rayon pool.

    Returns:
        The links, edge rows, total cost, and component ids.

    Examples:
        >>> import iduedu
        >>> walk = iduedu.load_example("walk")
        >>> houses = iduedu.load_example("buildings").nlargest(4, "resident_number").to_crs(walk.crs)
        >>> nodes = walk.nodes_gdf
        >>> groups = {name: nodes.index[nodes.distance(house) < 30] for name, house in zip("ABCD", houses.geometry)}
        >>> tree = iduedu.steiner_tree(walk, groups, weight="length_meter")
        >>> print(f"{tree.cost:.0f} m of streets connect the houses")
        1866 m of streets connect the houses
    """
    if not isinstance(urban_graph, UrbanGraph):
        raise TypeError(f"graph must be UrbanGraph, got {type(urban_graph).__name__}")
    index = urban_graph.nodes_gdf.index
    packed = _group_positions(groups, index)
    graph = None if packed[0].empty else _prepare_graph(urban_graph, weight=weight, cutoff=None, reverse=False)
    links, arcs, _, components = _run(graph, packed, index, max_workers)
    edges = _edge_rows(urban_graph.edges_gdf, index, arcs, weight)
    return SteinerTree(links, edges, float(edges[weight].sum()) if not edges.empty else 0.0, components)


def steiner_tree_csr(
    matrix: sparse.spmatrix | sparse.sparray, groups: Groups, *, max_workers: int | None = None
) -> SteinerTree:
    """Connect groups of node positions in a square SciPy sparse matrix.

    Stored entries are weighted arcs, including explicit zeros. The tree uses the cheaper direction
    of each arc. Self-loops and non-finite entries are ignored. Node positions start at zero.

    Args:
        matrix: Square sparse matrix or array with real, non-negative weights.
        groups: Terminal groups, in the same formats as :func:`iduedu.steiner_tree`.
        max_workers: Number of Rust worker threads. By default, use the shared Rayon pool.

    Returns:
        The links, distinct weighted arcs, total cost, and component ids.

    Examples:
        >>> import iduedu
        >>> from scipy import sparse
        >>> weights = [[0, 2, 9, 0], [2, 0, 3, 0], [9, 3, 0, 1], [0, 0, 1, 0]]  # costs between four nodes
        >>> tree = iduedu.steiner_tree_csr(sparse.csr_matrix(weights), {"a": [0], "b": [2], "c": [3]})
        >>> tree.edges
           u  v  cost
        0  2  3   1.0
        1  1  2   3.0
        2  0  1   2.0
    """
    index = _matrix_index(matrix)
    packed = _group_positions(groups, index, positions=True)
    graph = _matrix_graph(matrix) if not packed[0].empty else None
    links, arcs, weights, components = _run(graph, packed, index, max_workers)
    edges = pd.DataFrame({"u": arcs[:, 0], "v": arcs[:, 1], "cost": weights})
    return SteinerTree(links, edges, float(weights.sum(dtype=np.float64)), components)


def group_distances_csr(
    matrix: sparse.spmatrix | sparse.sparray,
    groups: Groups,
    *,
    cutoff: float | None = None,
    paths: bool = False,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Compute directed shortest-path costs between groups of node positions.

    Each search starts from all members of one group. The cheapest reached member of each other group
    determines its cost, with ties going to the smallest node position. A pair of overlapping groups
    has zero cost and uses the smallest shared position as its one-node path.

    Args:
        matrix: Square SciPy sparse matrix or array of non-negative arc weights, as in :func:`iduedu.steiner_tree_csr`.
        groups: Terminal groups, in the same formats as :func:`iduedu.steiner_tree_csr`.
        cutoff: Maximum cost, inclusive. By default the search has no cost limit.
        paths: Include a list of node positions along the shortest path for each pair.
        max_workers: Number of Rust worker threads. By default, use the shared Rayon pool.

    Returns:
        DataFrame of reachable ordered pairs of distinct groups, in input group order, with columns
        ``group_a``, ``group_b``, and ``cost``, plus ``path`` when requested.

    Examples:
        >>> import iduedu
        >>> from scipy import sparse
        >>> weights = [[0, 2, 9, 0], [2, 0, 3, 0], [9, 3, 0, 1], [0, 0, 1, 0]]  # costs between four nodes
        >>> groups = {"a": [0, 1], "b": [3]}
        >>> iduedu.group_distances_csr(sparse.csr_matrix(weights), groups, paths=True)
          group_a group_b  cost       path
        0       a       b   4.0  [1, 2, 3]
        1       b       a   4.0  [3, 2, 1]
    """
    index = _matrix_index(matrix)
    labels, nodes, offsets = _group_positions(groups, index, positions=True)
    cutoff = _resolve_cutoff(cutoff)
    if len(labels) < 2:
        ends, costs, flat, cuts = np.empty((0, 2), dtype=np.int32), np.empty(0), (), (0,)
    else:
        ends, costs, (flat, cuts) = _matrix_graph(matrix).group_distances(nodes, offsets, cutoff, paths, max_workers)
    result = pd.DataFrame({"group_a": labels.take(ends[:, 0]), "group_b": labels.take(ends[:, 1]), "cost": costs})
    if paths:
        result["path"] = [flat[start:end].tolist() for start, end in zip(cuts[:-1], cuts[1:])]
    return result


__all__ = ["SteinerTree", "group_distances_csr", "steiner_tree", "steiner_tree_csr"]
