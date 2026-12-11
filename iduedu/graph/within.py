"""Sums of node values within a travel cost of each source.

The shared core of local network statistics, object aggregations and reach-type centralities: cut-off Dijkstra
searches in the Rust kernel that add up the values of the nodes they settle, one per source or, for dense
sources, one per batch of neighbouring sources.
"""

import os
from typing import Iterable

import numpy as np
from scipy import sparse

from iduedu import _rust
from iduedu.graph.routing import _node_coordinates, _search_graph
from iduedu.graph.urban_graph import UrbanGraph

DECAYS = ("flat", "linear", "exp", "inverse")


def ratio(a, b) -> np.ndarray:
    """``a / b`` where ``b`` is positive, NaN elsewhere."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def cost_bands(cutoffs: float | Iterable[float] | None, name: str = "cutoffs") -> np.ndarray:
    """Ascending unique float32 cutoffs; ``None`` is one unlimited band."""
    if cutoffs is None:
        return np.array([np.inf], dtype=np.float32)
    values = np.atleast_1d(np.asarray(cutoffs, dtype=float))
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a number or a non-empty list of numbers")
    if np.isnan(values).any() or (values < 0).any():
        raise ValueError(f"{name} must be non-negative and must not be NaN")
    return np.unique(values).astype(np.float32)


def band_label(value: float) -> str:
    """Column suffix of a cutoff: ``400``, ``7.5``, ``inf``."""
    if np.isinf(value):
        return "inf"
    return f"{float(value):g}"


def value_rows(n_rows: int, rows, cols, data, n_cols: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sparse rows ``(indptr, cols, data)`` from ``(row, col, value)`` triples; duplicates are summed."""
    matrix = sparse.coo_matrix(
        (np.asarray(data, dtype=np.float64), (np.asarray(rows), np.asarray(cols))), shape=(n_rows, n_cols)
    ).tocsr()
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return (
        np.ascontiguousarray(matrix.indptr, dtype=np.int64),
        np.ascontiguousarray(matrix.indices, dtype=np.int32),
        np.ascontiguousarray(matrix.data, dtype=np.float32),
    )


def column_decays(decay: str | Iterable[str], n_cols: int) -> list[str]:
    """One decay name per value column; a single name applies to every column."""
    decays = [decay] * n_cols if isinstance(decay, str) else list(decay)
    if len(decays) != n_cols or any(d not in DECAYS for d in decays):
        raise ValueError(f"decay must be one of {DECAYS} (one per value column), got {decay!r}")
    return decays


def band_betas(bands: np.ndarray, decay: str | Iterable[str], beta: float | Iterable[float] | None) -> np.ndarray:
    """One ``beta`` per band for exponential decay: given, or ``4 / cutoff`` (weight 0.018 at the cutoff)."""
    decays = [decay] if isinstance(decay, str) else list(decay)
    unknown = [d for d in decays if d not in DECAYS]
    if unknown:
        raise ValueError(f"decay must be one of {DECAYS}, got {unknown[0]!r}")
    if "exp" not in decays:
        return np.zeros(len(bands), dtype=np.float32)
    if beta is None:
        if np.isinf(bands).any():
            raise ValueError("exponential decay without a finite cutoff needs beta")
        if (bands == 0).any():
            raise ValueError("exponential decay needs positive cutoffs or beta")
        return (4.0 / bands).astype(np.float32)
    betas = np.broadcast_to(np.asarray(beta, dtype=float), bands.shape)
    if np.isnan(betas).any() or (betas < 0).any():
        raise ValueError("beta must be non-negative")
    return np.ascontiguousarray(betas, dtype=np.float32)


def sum_within(
    urban_graph: UrbanGraph,
    sources: np.ndarray,
    values: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_cols: int,
    bands: np.ndarray,
    *,
    weight: str,
    decay: str | Iterable[str] = "flat",
    betas: np.ndarray | None = None,
    reverse: bool = False,
    skip_source: bool = False,
    max_workers: int | None = None,
    clock: dict | None = None,
) -> np.ndarray:
    """``out[i, band, col]``: decayed sum of the node values of column ``col`` within ``bands[band]`` of source ``i``.

    ``sources`` are node positions in the adjacency matrix, ``values`` sparse rows per node from
    :func:`value_rows`. With ``reverse`` costs are measured towards the source (directed graphs). ``clock``
    holds the time and transfer options of a timetable search.
    """
    csr = _search_graph(urban_graph, weight=weight, cutoff=None, reverse=reverse, **(clock or {}))
    if betas is None:
        betas = band_betas(bands, decay, None)
    sources = np.ascontiguousarray(sources, dtype=np.int32)
    bands = np.ascontiguousarray(bands, dtype=np.float32)
    args = (*values, n_cols, bands, column_decays(decay, n_cols), betas, skip_source)
    lanes = _batch_lanes(csr, sources, bands, max_workers) if isinstance(csr, _rust.CsrGraph) else 1
    if lanes == 1:
        return csr.aggregate(sources, *args, max_workers)
    order = _spatial_order(urban_graph, sources)
    out = np.empty((len(sources), len(bands), n_cols), dtype=np.float64)
    out[order] = csr.aggregate_batched(np.ascontiguousarray(sources[order]), *args, lanes, max_workers)
    return out


#: Searches from this many sources at once share the work around them (``CsrGraph.aggregate_batched``)
#: when, on average, at least ``BATCH_OVERLAP[lanes]`` other sources lie within the cutoff of a source.
BATCH_OVERLAP = {8: 1500.0, 4: 200.0}
#: Fewest sources worth batching, sources probed for the size of a search, and the memory cap of the batch
#: buffers (one float per node and lane in every worker).
BATCH_MIN_SOURCES = 256
BATCH_PROBES = 16
BATCH_MEMORY_BYTES = 1 << 30


def _batch_lanes(csr, sources: np.ndarray, bands: np.ndarray, max_workers: int | None) -> int:
    """How many sources one static search should serve (1: one search per source).

    Batches pay when the searches of neighbouring sources overlap: the expected number of other sources
    within the cutoff of a source is the share of nodes that are sources times the nodes a search reaches,
    estimated from a few probe searches.
    """
    n = csr.n_nodes
    if len(sources) < BATCH_MIN_SOURCES or n == 0:
        return 1
    probes = np.ascontiguousarray(sources[np.linspace(0, len(sources) - 1, BATCH_PROBES).astype(np.int64)])
    ones = (np.arange(n + 1, dtype=np.int64), np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.float32))
    reached = csr.aggregate(probes, *ones, 1, bands[-1:], ["flat"], np.zeros(1, np.float32), False, max_workers)
    overlap = len(np.unique(sources)) / n * float(reached.mean())
    workers = max_workers or os.cpu_count() or 1
    for lanes in (8, 4):
        if overlap >= BATCH_OVERLAP[lanes] and n * (lanes * 4 + 9) * workers <= BATCH_MEMORY_BYTES:
            return lanes
    return 1


def _hilbert(x: np.ndarray, y: np.ndarray, order: int = 16) -> np.ndarray:
    """Position of integer points ``0 <= x, y < 2**order`` along a Hilbert curve."""
    x, y = x.astype(np.int64), y.astype(np.int64)
    d = np.zeros_like(x)
    s = 1 << (order - 1)
    while s > 0:
        rx, ry = (x & s) > 0, (y & s) > 0
        d += s * s * ((3 * rx) ^ ry)
        flip = ~ry & rx
        x, y = np.where(flip, s - 1 - x, x), np.where(flip, s - 1 - y, y)
        x, y = np.where(~ry, y, x), np.where(~ry, x, y)
        s >>= 1
    return d


def _spatial_order(urban_graph: UrbanGraph, sources: np.ndarray) -> np.ndarray:
    """Order of ``sources`` (node positions) along a Hilbert curve, so that consecutive sources are close; the
    input order when the nodes have no usable coordinates."""
    try:
        xs, ys = _node_coordinates(urban_graph)
    except ValueError:
        return np.arange(len(sources))
    x, y = xs[sources], ys[sources]
    span = max(float(np.ptp(x)), float(np.ptp(y)), 1e-9)
    scale = ((1 << 16) - 1) / span
    key = _hilbert(((x - x.min()) * scale).astype(np.int64), ((y - y.min()) * scale).astype(np.int64))
    return np.argsort(key, kind="stable")


def spread_within(
    urban_graph: UrbanGraph,
    sources: np.ndarray,
    values: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_cols: int,
    slots: np.ndarray,
    n_slots: int,
    bands: np.ndarray,
    *,
    weight: str,
    decay: str | Iterable[str] = "flat",
    betas: np.ndarray | None = None,
    reverse: bool = False,
    max_workers: int | None = None,
    clock: dict | None = None,
) -> np.ndarray:
    """The sums of :func:`sum_within` computed from the side of the values.

    Source ``i`` carries row ``i`` of ``values`` and adds it to every node around it that has a slot
    (``slots[node] >= 0``); the result is ``(n_slots, bands, n_cols)``. Cheaper than :func:`sum_within` when
    the values sit on fewer nodes than there are places to sum at. With ``clock`` every source leaves (or,
    with ``arrival_time``, arrives) at the time given.
    """
    csr = _search_graph(urban_graph, weight=weight, cutoff=None, reverse=reverse, **(clock or {}))
    if betas is None:
        betas = band_betas(bands, decay, None)
    return csr.aggregate_scatter(
        np.ascontiguousarray(sources, dtype=np.int32),
        *values,
        n_cols,
        np.ascontiguousarray(slots, dtype=np.int32),
        int(n_slots),
        np.ascontiguousarray(bands, dtype=np.float32),
        column_decays(decay, n_cols),
        betas,
        max_workers,
    )
