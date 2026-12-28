//! Python bindings: compiled into the `iduedu._rust` extension module.
//!
//! Node positions are int32, weights float32 (as in the SciPy CSR matrices of `UrbanGraph`). Every
//! kernel releases the GIL; parallel kernels run on a rayon pool of `n_threads` workers (`None`: one
//! worker per CPU).

pub mod alt;
pub mod analysis;
pub mod astar;
pub mod bidirectional;
pub mod ch;
pub mod chains;
pub mod components;
pub mod csr;
pub mod dijkstra;
pub mod flows;
mod passengers;
pub mod pbf;
pub mod pbf_write;
pub mod penalty;
pub mod pt_routes;
mod split;
mod steiner;
pub mod timetable;
mod timetable_paths;
pub mod trips;
pub mod yen;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use numpy::ndarray::{Array2, Array3, Array4};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rayon::prelude::*;

use astar::AStarScratch;
use bidirectional::BiScratch;
use csr::{Csr, Reduce};
use dijkstra::{Compact, Scratch};
use timetable::{ClockOptions, PairOptions, TdScratch, Timetable};

/// Settled nodes, costs, parents (empty without predecessors) and owning sources of one search.
type CompactPy<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
);

/// Routes as a flat node array and offsets.
type RoutesPy<'py> = (Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i64>>);

/// CSR arrays: indptr, indices, data.
type CsrPy<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
);

/// Link endpoints, costs and paths, followed by unique arcs and group components.
type SteinerPy<'py> = (
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray1<f64>>,
    RoutesPy<'py>,
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
);

type GroupDistancesPy<'py> = (
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray1<f64>>,
    RoutesPy<'py>,
);

fn pools() -> &'static Mutex<HashMap<usize, Arc<rayon::ThreadPool>>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    POOLS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Run `f` on a cached pool of `n_threads` workers (`None` or `0`: the global pool).
fn in_pool<T: Send>(n_threads: Option<usize>, f: impl FnOnce() -> T + Send) -> PyResult<T> {
    match n_threads {
        Some(n) if n > 0 => {
            let pool = {
                let mut map = pools().lock().unwrap();
                match map.get(&n) {
                    Some(pool) => pool.clone(),
                    None => {
                        let pool = rayon::ThreadPoolBuilder::new()
                            .num_threads(n)
                            .build()
                            .map_err(|e| PyValueError::new_err(e.to_string()))?;
                        let pool = Arc::new(pool);
                        map.insert(n, pool.clone());
                        pool
                    }
                }
            };
            Ok(pool.install(f))
        }
        _ => Ok(f()),
    }
}

fn check_nodes(nodes: &[i32], n: usize, what: &str) -> PyResult<()> {
    if nodes.iter().any(|&v| v < 0 || v as usize >= n) {
        return Err(PyValueError::new_err(format!("{what} out of range")));
    }
    Ok(())
}

fn check_groups(nodes: &[i32], offsets: &[i64], n: usize) -> PyResult<()> {
    check_nodes(nodes, n, "group nodes")?;
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&(nodes.len() as i64))
        || offsets.windows(2).any(|w| w[0] >= w[1])
        || offsets.len().saturating_sub(1) > i32::MAX as usize
    {
        return Err(PyValueError::new_err(
            "group_offsets must start at 0, end at len(nodes), and describe nonempty groups",
        ));
    }
    Ok(())
}

fn compact_py(py: Python<'_>, c: Compact) -> CompactPy<'_> {
    (
        c.nodes.into_pyarray(py),
        c.dist.into_pyarray(py),
        c.parents.into_pyarray(py),
        c.owners.into_pyarray(py),
    )
}

fn csr_py(py: Python<'_>, (indptr, indices, data): (Vec<i32>, Vec<i32>, Vec<f32>)) -> CsrPy<'_> {
    (
        indptr.into_pyarray(py),
        indices.into_pyarray(py),
        data.into_pyarray(py),
    )
}

/// Nearest objects of every source: flat nodes and costs, and offsets.
type NearestPy<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i64>>,
);

/// Costs, overlaps, and routes as a flat node array with offsets.
type AlternativesPy<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i64>>,
);

/// Landmarks of a graph and their cost tables, built by :meth:`CsrGraph.landmarks` for ALT searches.
#[pyclass(frozen, module = "iduedu._rust")]
struct LandmarkTable {
    table: alt::Landmarks,
}

#[pymethods]
impl LandmarkTable {
    /// Node positions of the landmarks.
    #[getter]
    fn nodes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        self.table.nodes.clone().into_pyarray(py)
    }

    /// Bytes held by the cost tables.
    #[getter]
    fn nbytes(&self) -> usize {
        self.table.nbytes()
    }
}

/// Contraction hierarchy of a graph, built by :meth:`CsrGraph.contract` for many-to-many cost tables.
#[pyclass(frozen, module = "iduedu._rust")]
struct ContractionHierarchy {
    ch: ch::Ch,
}

#[pymethods]
impl ContractionHierarchy {
    /// Number of nodes.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.ch.n()
    }

    /// Shortcuts added by the contraction.
    #[getter]
    fn n_shortcuts(&self) -> usize {
        self.ch.shortcuts()
    }

    /// Upward and downward arcs, shortcuts included.
    #[getter]
    fn n_arcs(&self) -> usize {
        self.ch.arcs()
    }

    /// Bytes held by the hierarchy.
    #[getter]
    fn nbytes(&self) -> usize {
        self.ch.nbytes()
    }

    /// Contraction rank of every node (0: contracted first).
    #[getter]
    fn ranks<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        self.ch.ranks().to_vec().into_pyarray(py)
    }

    /// Dense ``(len(sources), len(targets))`` float32 cost matrix like :meth:`CsrGraph.distance_matrix`
    /// (infinity where a target is not reached within ``cutoff``), from one upward search per target and
    /// per source joined through buckets.
    #[pyo3(signature = (sources, targets, cutoff, n_threads=None))]
    fn distance_matrix<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        cutoff: f32,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (s, t) = (sources.as_slice()?, targets.as_slice()?);
        check_nodes(s, self.ch.n(), "sources")?;
        check_nodes(t, self.ch.n(), "targets")?;
        let mut out = vec![f32::INFINITY; s.len() * t.len()];
        py.detach(|| in_pool(n_threads, || self.ch.many_to_many(s, t, cutoff, &mut out)))?;
        let arr = Array2::from_shape_vec((s.len(), t.len()), out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    /// Nodes settled (and not stalled) by the upward search from every node of ``nodes``, forward or,
    /// with ``backward``, backward, to the inclusive ``cutoff``.
    #[pyo3(signature = (nodes, backward, cutoff))]
    fn search_space<'py>(
        &self,
        py: Python<'py>,
        nodes: PyReadonlyArray1<'py, i32>,
        backward: bool,
        cutoff: f32,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let v = nodes.as_slice()?;
        check_nodes(v, self.ch.n(), "nodes")?;
        let sizes: Vec<i64> = py.detach(|| {
            let mut sc = ch::UpScratch::new(self.ch.n());
            let mut space = Vec::new();
            v.iter()
                .map(|&x| {
                    self.ch.upward(x, backward, cutoff, &mut sc, &mut space);
                    space.len() as i64
                })
                .collect()
        });
        Ok(sizes.into_pyarray(py))
    }
}

/// Costs of point-to-point queries, and their routes as a flat node array with offsets.
type PairsPy<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i64>>,
);

/// Equal-length `sources` and `targets`, checked to be node positions.
fn pair_nodes<'a>(
    sources: &'a PyReadonlyArray1<'_, i32>,
    targets: &'a PyReadonlyArray1<'_, i32>,
    n: usize,
) -> PyResult<(&'a [i32], &'a [i32])> {
    let (s, t) = (sources.as_slice()?, targets.as_slice()?);
    if s.len() != t.len() {
        return Err(PyValueError::new_err(
            "sources and targets must have the same length",
        ));
    }
    check_nodes(s, n, "sources")?;
    check_nodes(t, n, "targets")?;
    Ok((s, t))
}

/// Costs, flat routes and offsets of `n` point-to-point queries, solved in parallel chunks:
/// `solve(start, costs, flat, lengths)` fills the costs of pairs `start..start + costs.len()` and,
/// with `routes`, appends their routes to `flat` and their lengths to `lengths`.
fn solve_pairs(
    n: usize,
    routes: bool,
    solve: impl Fn(usize, &mut [f32], &mut Vec<i32>, &mut Vec<i64>) + Sync,
) -> (Vec<f32>, Vec<i32>, Vec<i64>) {
    const CHUNK: usize = 64;
    let mut costs = vec![f32::INFINITY; n];
    let chunks: Vec<(Vec<i32>, Vec<i64>)> = costs
        .par_chunks_mut(CHUNK)
        .enumerate()
        .map(|(c, out)| {
            let (mut flat, mut lengths) = (Vec::new(), Vec::new());
            solve(c * CHUNK, out, &mut flat, &mut lengths);
            (flat, lengths)
        })
        .collect();
    let mut flat = Vec::new();
    let mut offsets = Vec::new();
    if routes {
        offsets.reserve(n + 1);
        offsets.push(0i64);
        for (nodes, lengths) in chunks {
            flat.extend_from_slice(&nodes);
            for len in lengths {
                offsets.push(offsets.last().unwrap() + len);
            }
        }
    }
    (costs, flat, offsets)
}

fn pairs_py(py: Python<'_>, (costs, flat, offsets): (Vec<f32>, Vec<i32>, Vec<i64>)) -> PairsPy<'_> {
    (
        costs.into_pyarray(py),
        flat.into_pyarray(py),
        offsets.into_pyarray(py),
    )
}

/// Betweenness sums of nodes and, when asked for, of arcs.
type BetweennessPy<'py> = (Bound<'py, PyArray2<f64>>, Option<Bound<'py, PyArray2<f64>>>);

fn check_cutoffs(cutoffs: &[f32]) -> PyResult<()> {
    if cutoffs.is_empty()
        || cutoffs.iter().any(|c| c.is_nan() || *c < 0.0)
        || cutoffs.windows(2).any(|w| w[1] < w[0])
    {
        return Err(PyValueError::new_err(
            "cutoffs must be a non-empty ascending array of non-negative values",
        ));
    }
    Ok(())
}

/// One decay per value column, from their names.
fn decays_of(names: &[String], n_cols: usize) -> PyResult<Vec<analysis::Decay>> {
    if names.len() != n_cols {
        return Err(PyValueError::new_err(
            "decay must name one decay per value column",
        ));
    }
    names
        .iter()
        .map(|name| analysis::Decay::parse(name).map_err(PyValueError::new_err))
        .collect()
}

fn bands_of<'a>(
    cutoffs: &'a [f32],
    betas: &'a [f32],
    decays: &'a [analysis::Decay],
) -> PyResult<analysis::Bands<'a>> {
    check_cutoffs(cutoffs)?;
    if betas.len() != cutoffs.len() || betas.iter().any(|b| !b.is_finite() || *b < 0.0) {
        return Err(PyValueError::new_err(
            "betas must hold one finite non-negative value per cutoff",
        ));
    }
    Ok(analysis::Bands {
        cutoffs,
        betas,
        decays,
    })
}

fn add_into(mut a: Vec<f64>, b: Vec<f64>) -> Vec<f64> {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    a
}

/// Lends a [`analysis::Walk`] over pooled search buffers to its argument.
type WithWalk<'s> = dyn Fn(&mut dyn FnMut(&mut dyn analysis::Walk)) + Sync + 's;

/// Sources, sparse value rows (`indptr`, `cols`, `data`), `n_cols`, band cutoffs, decays and betas of the
/// aggregation bindings.
type AggregateArgs<'py> = (
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, f32>,
    usize,
    PyReadonlyArray1<'py, f32>,
    Vec<String>,
    PyReadonlyArray1<'py, f32>,
);

/// `aggregate` of [`CsrGraph`] and [`TimetableGraph`]: one walk per source, in parallel.
fn aggregate_py<'py>(
    py: Python<'py>,
    n: usize,
    args: AggregateArgs<'py>,
    skip_source: bool,
    n_threads: Option<usize>,
    with_walk: &WithWalk,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas) = args;
    let s = sources.as_slice()?;
    check_nodes(s, n, "sources")?;
    let values = analysis::Values {
        indptr: val_indptr.as_slice()?,
        cols: val_cols.as_slice()?,
        data: val_data.as_slice()?,
    };
    values.validate(n, n_cols).map_err(PyValueError::new_err)?;
    let (cutoffs, betas) = (cutoffs.as_slice()?, betas.as_slice()?);
    let decays = decays_of(&decay, n_cols)?;
    let bands = bands_of(cutoffs, betas, &decays)?;
    let width = cutoffs.len() * n_cols;
    let mut out = vec![0.0f64; s.len() * width];
    if width > 0 {
        py.detach(|| {
            in_pool(n_threads, || {
                out.par_chunks_mut(width)
                    .zip(s.par_iter())
                    .for_each(|(row, &src)| {
                        with_walk(&mut |w| {
                            analysis::gather(w, src, values, n_cols, bands, skip_source, row)
                        })
                    })
            })
        })?;
    }
    let arr = Array3::from_shape_vec((s.len(), cutoffs.len(), n_cols), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// `aggregate_scatter` of [`CsrGraph`] and [`TimetableGraph`]: each worker keeps one walk and one
/// accumulator; the accumulators are summed at the end.
fn aggregate_scatter_py<'py>(
    py: Python<'py>,
    n: usize,
    args: AggregateArgs<'py>,
    slots: PyReadonlyArray1<'py, i32>,
    n_slots: usize,
    n_threads: Option<usize>,
    with_walk: &WithWalk,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas) = args;
    let s = sources.as_slice()?;
    check_nodes(s, n, "sources")?;
    let values = analysis::Values {
        indptr: val_indptr.as_slice()?,
        cols: val_cols.as_slice()?,
        data: val_data.as_slice()?,
    };
    values
        .validate(s.len(), n_cols)
        .map_err(PyValueError::new_err)?;
    let slots = slots.as_slice()?;
    if slots.len() != n || slots.iter().any(|&x| x >= n_slots as i32) {
        return Err(PyValueError::new_err(
            "slots must give a slot below n_slots or -1 for every node",
        ));
    }
    let (cutoffs, betas) = (cutoffs.as_slice()?, betas.as_slice()?);
    let decays = decays_of(&decay, n_cols)?;
    let bands = bands_of(cutoffs, betas, &decays)?;
    let size = n_slots * cutoffs.len() * n_cols;
    let out = py.detach(|| {
        in_pool(n_threads, || {
            let next = AtomicUsize::new(0);
            let workers = rayon::current_num_threads().min(s.len());
            (0..workers)
                .into_par_iter()
                .map(|_| {
                    let mut acc = vec![0.0f64; size];
                    with_walk(&mut |w| loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= s.len() {
                            break;
                        }
                        let (a, b) = (values.indptr[i] as usize, values.indptr[i + 1] as usize);
                        analysis::scatter(
                            w,
                            s[i],
                            &values.cols[a..b],
                            &values.data[a..b],
                            n_cols,
                            slots,
                            bands,
                            &mut acc,
                        );
                    });
                    acc
                })
                .reduce_with(add_into)
                .unwrap_or_else(|| vec![0.0f64; size])
        })
    })?;
    let arr = Array3::from_shape_vec((n_slots, cutoffs.len(), n_cols), out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// `nearest` of [`CsrGraph`] and [`TimetableGraph`].
#[allow(clippy::too_many_arguments)]
fn nearest_py<'py>(
    py: Python<'py>,
    n: usize,
    sources: PyReadonlyArray1<'py, i32>,
    counts: PyReadonlyArray1<'py, i32>,
    k: i64,
    cutoff: f32,
    n_threads: Option<usize>,
    with_walk: &WithWalk,
) -> PyResult<NearestPy<'py>> {
    let s = sources.as_slice()?;
    check_nodes(s, n, "sources")?;
    let counts = counts.as_slice()?;
    if counts.len() != n {
        return Err(PyValueError::new_err("counts must have one entry per node"));
    }
    let found: Vec<(Vec<i32>, Vec<f32>)> = py.detach(|| {
        in_pool(n_threads, || {
            s.par_iter()
                .map(|&src| {
                    let (mut nodes, mut costs) = (Vec::new(), Vec::new());
                    with_walk(&mut |w| {
                        analysis::nearest(w, src, counts, k, cutoff, &mut nodes, &mut costs)
                    });
                    (nodes, costs)
                })
                .collect()
        })
    })?;
    let mut offsets = Vec::with_capacity(s.len() + 1);
    offsets.push(0i64);
    let (mut nodes, mut costs) = (Vec::new(), Vec::new());
    for (n, c) in found {
        nodes.extend(n);
        costs.extend(c);
        offsets.push(nodes.len() as i64);
    }
    Ok((
        nodes.into_pyarray(py),
        costs.into_pyarray(py),
        offsets.into_pyarray(py),
    ))
}

/// A weighted graph owned by Rust: the CSR arrays (validated once) and a pool of search buffers, so
/// repeated searches neither re-check the graph nor allocate arrays of the graph size.
#[pyclass(frozen, module = "iduedu._rust")]
struct CsrGraph {
    indptr: Vec<i32>,
    indices: Vec<i32>,
    data: Vec<f32>,
    scratch: Mutex<Vec<Scratch>>,
    bi_scratch: Mutex<Vec<BiScratch>>,
    astar_scratch: Mutex<Vec<AStarScratch>>,
}

impl CsrGraph {
    fn view(&self) -> Csr<'_> {
        Csr {
            indptr: &self.indptr,
            indices: &self.indices,
            data: &self.data,
        }
    }

    /// Run `f` with a pooled scratch buffer (at most one per concurrent search).
    fn with_scratch<T>(&self, f: impl FnOnce(&mut Option<Scratch>) -> T) -> T {
        let mut sc = self.scratch.lock().unwrap().pop();
        let out = f(&mut sc);
        if let Some(sc) = sc {
            self.scratch.lock().unwrap().push(sc);
        }
        out
    }

    /// Run `f` with a pooled bidirectional scratch buffer.
    fn with_bi_scratch<T>(&self, f: impl FnOnce(&mut BiScratch) -> T) -> T {
        let popped = self.bi_scratch.lock().unwrap().pop();
        let mut sc = popped.unwrap_or_else(|| BiScratch::new(self.view().n()));
        let out = f(&mut sc);
        self.bi_scratch.lock().unwrap().push(sc);
        out
    }

    /// Run `f` with a pooled A* scratch buffer.
    fn with_astar_scratch<T>(&self, f: impl FnOnce(&mut AStarScratch) -> T) -> T {
        let popped = self.astar_scratch.lock().unwrap().pop();
        let mut sc = popped.unwrap_or_else(|| AStarScratch::new(self.view().n()));
        let out = f(&mut sc);
        self.astar_scratch.lock().unwrap().push(sc);
        out
    }

    /// The view of `reverse`, checked to be the transpose of this graph (or this graph itself).
    fn reverse_of<'a>(&self, reverse: &'a CsrGraph) -> PyResult<Csr<'a>> {
        let r = reverse.view();
        if r.n() != self.view().n() || r.indices.len() != self.indices.len() {
            return Err(PyValueError::new_err(
                "reverse must be the transposed graph",
            ));
        }
        Ok(r)
    }

    /// Run `step` for every index in `0..n` on the workers of the current pool. Each worker sums into
    /// its own accumulator from `init`; the accumulators are merged at the end (`None` for `n == 0`).
    fn fold_sources<A: Send>(
        &self,
        n: usize,
        init: impl Fn() -> A + Sync,
        step: impl Fn(&mut A, usize, &mut Scratch) + Sync,
        merge: impl Fn(A, A) -> A + Sync + Send,
    ) -> Option<A> {
        let next = AtomicUsize::new(0);
        let workers = rayon::current_num_threads().min(n);
        (0..workers)
            .into_par_iter()
            .map(|_| {
                let mut acc = init();
                self.with_scratch(|sc| {
                    let sc = sc.get_or_insert_with(|| Scratch::new(self.view().n()));
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        step(&mut acc, i, sc);
                    }
                });
                acc
            })
            .reduce_with(merge)
    }
}

#[pymethods]
impl CsrGraph {
    #[new]
    fn new(
        indptr: PyReadonlyArray1<'_, i32>,
        indices: PyReadonlyArray1<'_, i32>,
        data: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<Self> {
        let g = Csr {
            indptr: indptr.as_slice()?,
            indices: indices.as_slice()?,
            data: data.as_slice()?,
        };
        g.validate(true).map_err(PyValueError::new_err)?;
        Ok(CsrGraph {
            indptr: g.indptr.to_vec(),
            indices: g.indices.to_vec(),
            data: g.data.to_vec(),
            scratch: Mutex::new(Vec::new()),
            bi_scratch: Mutex::new(Vec::new()),
            astar_scratch: Mutex::new(Vec::new()),
        })
    }

    /// Number of nodes.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.view().n()
    }

    /// Number of arcs.
    #[getter]
    fn n_arcs(&self) -> usize {
        self.indices.len()
    }

    /// The graph with every arc reversed.
    fn transpose(&self, py: Python<'_>) -> CsrGraph {
        let (indptr, indices, data) = py.detach(|| csr::transpose(self.view()));
        CsrGraph {
            indptr,
            indices,
            data,
            scratch: Mutex::new(Vec::new()),
            bi_scratch: Mutex::new(Vec::new()),
            astar_scratch: Mutex::new(Vec::new()),
        }
    }

    /// One search from all ``sources`` at once (each node is owned by its nearest source).
    ///
    /// ``targets`` empty: every reachable node; otherwise stop once all targets are settled.
    #[pyo3(signature = (sources, targets, cutoff, store_predecessors))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        cutoff: f32,
        store_predecessors: bool,
    ) -> PyResult<CompactPy<'py>> {
        let g = self.view();
        let (s, t) = (sources.as_slice()?, targets.as_slice()?);
        check_nodes(s, g.n(), "sources")?;
        check_nodes(t, g.n(), "targets")?;
        let c = py.detach(|| {
            self.with_scratch(|sc| dijkstra::search(g, s, t, cutoff, store_predecessors, sc))
        });
        Ok(compact_py(py, c))
    }

    /// One search per source, in parallel. Source ``i`` looks for
    /// ``targets[target_starts[i]:target_ends[i]]`` (an empty slice: every reachable node).
    #[pyo3(signature = (sources, targets, target_starts, target_ends, cutoff, store_predecessors, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn search_many<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        target_starts: PyReadonlyArray1<'py, i64>,
        target_ends: PyReadonlyArray1<'py, i64>,
        cutoff: f32,
        store_predecessors: bool,
        n_threads: Option<usize>,
    ) -> PyResult<Vec<CompactPy<'py>>> {
        let g = self.view();
        let (s, t) = (sources.as_slice()?, targets.as_slice()?);
        let (starts, ends) = (target_starts.as_slice()?, target_ends.as_slice()?);
        check_nodes(s, g.n(), "sources")?;
        check_nodes(t, g.n(), "targets")?;
        if starts.len() != s.len() || ends.len() != s.len() {
            return Err(PyValueError::new_err(
                "target_starts and target_ends must match sources",
            ));
        }
        if starts
            .iter()
            .zip(ends)
            .any(|(&a, &b)| a < 0 || b < a || b as usize > t.len())
        {
            return Err(PyValueError::new_err("target slice out of range"));
        }
        let results = py.detach(|| {
            in_pool(n_threads, || {
                (0..s.len())
                    .into_par_iter()
                    .map(|i| {
                        let targets = &t[starts[i] as usize..ends[i] as usize];
                        self.with_scratch(|sc| {
                            dijkstra::search(
                                g,
                                &s[i..i + 1],
                                targets,
                                cutoff,
                                store_predecessors,
                                sc,
                            )
                        })
                    })
                    .collect::<Vec<_>>()
            })
        })?;
        Ok(results.into_iter().map(|c| compact_py(py, c)).collect())
    }

    /// Shortest route of every pair ``sources[i] -> targets[i]`` by bidirectional Dijkstra, in
    /// parallel. ``reverse`` is this graph with every arc reversed (this graph itself when it is
    /// undirected). Returns the float32 costs (infinity beyond ``cutoff``) and, with ``routes``, the
    /// routes as a flat node array with ``len(sources) + 1`` offsets (empty for a pair without one).
    #[pyo3(signature = (reverse, sources, targets, cutoff, routes, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn shortest_pairs<'py>(
        &self,
        py: Python<'py>,
        reverse: &CsrGraph,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        cutoff: f32,
        routes: bool,
        n_threads: Option<usize>,
    ) -> PyResult<PairsPy<'py>> {
        let (g, r) = (self.view(), self.reverse_of(reverse)?);
        let (s, t) = pair_nodes(&sources, &targets, g.n())?;
        let out = py.detach(|| {
            in_pool(n_threads, || {
                solve_pairs(s.len(), routes, |start, costs, flat, lengths| {
                    self.with_bi_scratch(|sc| {
                        for (k, slot) in costs.iter_mut().enumerate() {
                            let before = flat.len();
                            let (a, b) = (s[start + k], t[start + k]);
                            *slot = bidirectional::shortest_pair(
                                g,
                                r,
                                a,
                                b,
                                cutoff,
                                sc,
                                routes.then_some(&mut *flat),
                            );
                            if routes {
                                lengths.push((flat.len() - before) as i64);
                            }
                        }
                    })
                })
            })
        })?;
        Ok(pairs_py(py, out))
    }

    /// Like :meth:`shortest_pairs`, by A* with the straight distance between the node coordinates
    /// ``xs``, ``ys`` (planar, in node order) as the estimate. Also returns the estimate's scale (the
    /// smallest cost per unit of straight distance over the arcs of non-zero cost; ``0``: plain
    /// Dijkstra) and slack (the most the estimate can overestimate by, through arcs of zero cost).
    #[pyo3(signature = (xs, ys, sources, targets, cutoff, routes, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn astar_pairs<'py>(
        &self,
        py: Python<'py>,
        xs: PyReadonlyArray1<'py, f64>,
        ys: PyReadonlyArray1<'py, f64>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        cutoff: f32,
        routes: bool,
        n_threads: Option<usize>,
    ) -> PyResult<(PairsPy<'py>, (f64, f32))> {
        let g = self.view();
        let (x, y) = (xs.as_slice()?, ys.as_slice()?);
        if x.len() != g.n() || y.len() != g.n() {
            return Err(PyValueError::new_err(
                "xs and ys must have one value per node",
            ));
        }
        if x.iter().chain(y).any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err("node coordinates must be finite"));
        }
        let (s, t) = pair_nodes(&sources, &targets, g.n())?;
        let (out, heuristic) = py.detach(|| {
            let h = astar::Heuristic::of(g, x, y);
            let out = in_pool(n_threads, || {
                solve_pairs(s.len(), routes, |start, costs, flat, lengths| {
                    self.with_astar_scratch(|sc| {
                        for (k, slot) in costs.iter_mut().enumerate() {
                            let before = flat.len();
                            let (a, b) = (s[start + k], t[start + k]);
                            *slot = astar::shortest_pair(
                                g,
                                x,
                                y,
                                h,
                                a,
                                b,
                                cutoff,
                                sc,
                                routes.then_some(&mut *flat),
                            );
                            if routes {
                                lengths.push((flat.len() - before) as i64);
                            }
                        }
                    })
                })
            });
            out.map(|o| (o, (h.scale, h.slack)))
        })?;
        Ok((pairs_py(py, out), heuristic))
    }

    /// Landmarks of this graph for :meth:`alt_pairs`: up to ``count`` nodes, each the farthest from
    /// those picked before, with the costs from and to every node. ``reverse`` as in
    /// :meth:`shortest_pairs` (this graph itself when undirected).
    #[pyo3(signature = (reverse, count, n_threads=None))]
    fn landmarks(
        &self,
        py: Python<'_>,
        reverse: &CsrGraph,
        count: usize,
        n_threads: Option<usize>,
    ) -> PyResult<LandmarkTable> {
        let (g, r) = (self.view(), self.reverse_of(reverse)?);
        let undirected = std::ptr::eq(self, reverse);
        let table = py.detach(|| {
            in_pool(n_threads, || {
                alt::Landmarks::build(g, (!undirected).then_some(r), count)
            })
        })?;
        Ok(LandmarkTable { table })
    }

    /// Like :meth:`shortest_pairs`, by A* with the landmark estimate of ``landmarks`` (ALT).
    #[pyo3(signature = (landmarks, sources, targets, cutoff, routes, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn alt_pairs<'py>(
        &self,
        py: Python<'py>,
        landmarks: &LandmarkTable,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        cutoff: f32,
        routes: bool,
        n_threads: Option<usize>,
    ) -> PyResult<PairsPy<'py>> {
        let g = self.view();
        let lm = &landmarks.table;
        if lm.n() != g.n() && !lm.nodes.is_empty() {
            return Err(PyValueError::new_err("landmarks belong to another graph"));
        }
        let (s, t) = pair_nodes(&sources, &targets, g.n())?;
        let out = py.detach(|| {
            in_pool(n_threads, || {
                solve_pairs(s.len(), routes, |start, costs, flat, lengths| {
                    self.with_astar_scratch(|sc| {
                        for (k, slot) in costs.iter_mut().enumerate() {
                            let before = flat.len();
                            let (a, b) = (s[start + k], t[start + k]);
                            let estimate = |v: usize| lm.estimate(v, b as usize);
                            *slot = astar::search(
                                g,
                                estimate,
                                lm.slack,
                                a,
                                b,
                                cutoff,
                                sc,
                                routes.then_some(&mut *flat),
                            );
                            if routes {
                                lengths.push((flat.len() - before) as i64);
                            }
                        }
                    })
                })
            })
        })?;
        Ok(pairs_py(py, out))
    }

    /// Alternative routes from ``source`` to ``target`` by the penalty method: real costs, the
    /// largest share of each cost on streets of an earlier route, and the routes as a flat node array
    /// with offsets. ``reverse`` as in :meth:`shortest_pairs`.
    #[pyo3(signature = (reverse, source, target, k, penalty, max_overlap, max_cost_ratio, cutoff))]
    #[allow(clippy::too_many_arguments)]
    fn alternatives<'py>(
        &self,
        py: Python<'py>,
        reverse: &CsrGraph,
        source: i32,
        target: i32,
        k: usize,
        penalty: f32,
        max_overlap: f32,
        max_cost_ratio: f32,
        cutoff: f32,
    ) -> PyResult<AlternativesPy<'py>> {
        let (g, r) = (self.view(), self.reverse_of(reverse)?);
        check_nodes(&[source, target], g.n(), "source and target")?;
        let undirected = std::ptr::eq(self, reverse);
        let found = py.detach(|| {
            self.with_bi_scratch(|sc| {
                penalty::alternatives(
                    g,
                    (!undirected).then_some(r),
                    source,
                    target,
                    k,
                    penalty,
                    max_overlap,
                    max_cost_ratio,
                    cutoff,
                    sc,
                )
            })
        });
        Ok(alternatives_py(py, found))
    }

    /// Up to ``k`` shortest loopless routes from ``source`` to ``target`` (Yen), cheapest first:
    /// their costs, and the routes as a flat node array with offsets. ``reverse`` as in
    /// :meth:`shortest_pairs`.
    #[pyo3(signature = (reverse, source, target, k, cutoff, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn k_shortest<'py>(
        &self,
        py: Python<'py>,
        reverse: &CsrGraph,
        source: i32,
        target: i32,
        k: usize,
        cutoff: f32,
        n_threads: Option<usize>,
    ) -> PyResult<PairsPy<'py>> {
        let (g, r) = (self.view(), self.reverse_of(reverse)?);
        check_nodes(&[source, target], g.n(), "source and target")?;
        let found = py.detach(|| {
            in_pool(n_threads, || {
                yen::k_shortest(g, r, source, target, k, cutoff, &self.bi_scratch)
            })
        })?;
        Ok(ranked_pairs_py(py, found))
    }

    /// Contraction hierarchy of this graph for many-to-many cost tables (built once, sequentially).
    fn contract(&self, py: Python<'_>) -> ContractionHierarchy {
        let g = self.view();
        ContractionHierarchy {
            ch: py.detach(|| ch::Ch::build(g)),
        }
    }

    /// Dense ``(len(sources), len(targets))`` float32 cost matrix, infinity where a target is not
    /// reached within ``cutoff``; one search per source, in parallel.
    #[pyo3(signature = (sources, targets, cutoff, n_threads=None))]
    fn distance_matrix<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        cutoff: f32,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let g = self.view();
        let (s, t) = (sources.as_slice()?, targets.as_slice()?);
        check_nodes(s, g.n(), "sources")?;
        check_nodes(t, g.n(), "targets")?;
        let m = t.len();
        let mut out = vec![f32::INFINITY; s.len() * m];
        if m > 0 {
            py.detach(|| {
                in_pool(n_threads, || {
                    out.par_chunks_mut(m)
                        .zip(s.par_iter())
                        .for_each(|(row, &src)| {
                            self.with_scratch(|sc| {
                                dijkstra::search_into_row(g, src, t, cutoff, sc, row)
                            })
                        })
                })
            })?;
        }
        let arr = Array2::from_shape_vec((s.len(), m), out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    /// Sums of node values around every source: ``out[i, band, col]`` adds ``weight(d) * value`` over the
    /// nodes within ``cutoffs[band]`` of ``sources[i]``. Values are sparse rows per node
    /// (``val_indptr``, ``val_cols``, ``val_data``); ``decay`` is ``"flat"``, ``"linear"``, ``"exp"``
    /// (with ``betas`` per band) or ``"inverse"``. One search per source, in parallel.
    #[pyo3(signature = (sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas, skip_source, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        val_indptr: PyReadonlyArray1<'py, i64>,
        val_cols: PyReadonlyArray1<'py, i32>,
        val_data: PyReadonlyArray1<'py, f32>,
        n_cols: usize,
        cutoffs: PyReadonlyArray1<'py, f32>,
        decay: Vec<String>,
        betas: PyReadonlyArray1<'py, f32>,
        skip_source: bool,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let g = self.view();
        let with_walk = |f: &mut dyn FnMut(&mut dyn analysis::Walk)| {
            self.with_scratch(|sc| {
                let sc = sc.get_or_insert_with(|| Scratch::new(g.n()));
                f(&mut analysis::StaticWalk { g, sc })
            })
        };
        let args = (
            sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas,
        );
        aggregate_py(py, g.n(), args, skip_source, n_threads, &with_walk)
    }

    /// :meth:`aggregate` with ``lanes`` consecutive sources (4 or 8) searched together, which shares the
    /// work of sources close to each other: order the sources so that neighbours are consecutive. The costs
    /// are those of separate searches; sums can differ in their last bits (order of addition).
    #[pyo3(signature = (sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas, skip_source, lanes, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate_batched<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        val_indptr: PyReadonlyArray1<'py, i64>,
        val_cols: PyReadonlyArray1<'py, i32>,
        val_data: PyReadonlyArray1<'py, f32>,
        n_cols: usize,
        cutoffs: PyReadonlyArray1<'py, f32>,
        decay: Vec<String>,
        betas: PyReadonlyArray1<'py, f32>,
        skip_source: bool,
        lanes: usize,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let g = self.view();
        let s = sources.as_slice()?;
        check_nodes(s, g.n(), "sources")?;
        let values = analysis::Values {
            indptr: val_indptr.as_slice()?,
            cols: val_cols.as_slice()?,
            data: val_data.as_slice()?,
        };
        values
            .validate(g.n(), n_cols)
            .map_err(PyValueError::new_err)?;
        let (cutoffs, betas) = (cutoffs.as_slice()?, betas.as_slice()?);
        let decays = decays_of(&decay, n_cols)?;
        let bands = bands_of(cutoffs, betas, &decays)?;
        let width = cutoffs.len() * n_cols;
        fn run<const L: usize>(
            g: Csr,
            s: &[i32],
            values: analysis::Values,
            n_cols: usize,
            bands: analysis::Bands,
            skip_source: bool,
            width: usize,
        ) -> Vec<f64> {
            let n_batches = s.len().div_ceil(L);
            let next = AtomicUsize::new(0);
            let workers = rayon::current_num_threads().min(n_batches).max(1);
            let parts: Vec<Vec<(usize, Vec<f64>)>> = (0..workers)
                .into_par_iter()
                .map(|_| {
                    let mut sc = analysis::BatchScratch::<L>::new(g.n());
                    let mut done = Vec::new();
                    loop {
                        let b = next.fetch_add(1, Ordering::Relaxed);
                        if b >= n_batches {
                            break;
                        }
                        let batch = &s[b * L..((b + 1) * L).min(s.len())];
                        let mut out = vec![0.0f64; batch.len() * width];
                        analysis::gather_batch(
                            g,
                            &mut sc,
                            batch,
                            values,
                            n_cols,
                            bands,
                            skip_source,
                            &mut out,
                        );
                        done.push((b, out));
                    }
                    done
                })
                .collect();
            let mut out = vec![0.0f64; s.len() * width];
            for (b, block) in parts.into_iter().flatten() {
                let start = b * L * width;
                out[start..start + block.len()].copy_from_slice(&block);
            }
            out
        }
        let out = if width == 0 || s.is_empty() {
            vec![0.0f64; s.len() * width]
        } else {
            py.detach(|| {
                in_pool(n_threads, || match lanes {
                    4 => Ok(run::<4>(g, s, values, n_cols, bands, skip_source, width)),
                    8 => Ok(run::<8>(g, s, values, n_cols, bands, skip_source, width)),
                    _ => Err(PyValueError::new_err("lanes must be 4 or 8")),
                })
            })??
        };
        let arr = Array3::from_shape_vec((s.len(), cutoffs.len(), n_cols), out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    /// The same sums as :meth:`aggregate`, computed from the side of the values: source ``i`` carries the
    /// sparse row ``i`` of values and spreads it to the nodes around it that have a slot
    /// (``slots[node] >= 0``). Returns ``(n_slots, bands, n_cols)``.
    #[pyo3(signature = (sources, val_indptr, val_cols, val_data, n_cols, slots, n_slots, cutoffs, decay, betas, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate_scatter<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        val_indptr: PyReadonlyArray1<'py, i64>,
        val_cols: PyReadonlyArray1<'py, i32>,
        val_data: PyReadonlyArray1<'py, f32>,
        n_cols: usize,
        slots: PyReadonlyArray1<'py, i32>,
        n_slots: usize,
        cutoffs: PyReadonlyArray1<'py, f32>,
        decay: Vec<String>,
        betas: PyReadonlyArray1<'py, f32>,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let g = self.view();
        let with_walk = |f: &mut dyn FnMut(&mut dyn analysis::Walk)| {
            self.with_scratch(|sc| {
                let sc = sc.get_or_insert_with(|| Scratch::new(g.n()));
                f(&mut analysis::StaticWalk { g, sc })
            })
        };
        let args = (
            sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas,
        );
        aggregate_scatter_py(py, g.n(), args, slots, n_slots, n_threads, &with_walk)
    }

    /// For every source the nearest nodes that hold objects (``counts[node] > 0``), nearest first, until
    /// ``k`` objects are found or ``cutoff`` is passed: flat node and cost arrays and
    /// ``len(sources) + 1`` offsets.
    #[pyo3(signature = (sources, counts, k, cutoff, n_threads=None))]
    fn nearest<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        counts: PyReadonlyArray1<'py, i32>,
        k: i64,
        cutoff: f32,
        n_threads: Option<usize>,
    ) -> PyResult<NearestPy<'py>> {
        let g = self.view();
        let with_walk = |f: &mut dyn FnMut(&mut dyn analysis::Walk)| {
            self.with_scratch(|sc| {
                let sc = sc.get_or_insert_with(|| Scratch::new(g.n()));
                f(&mut analysis::StaticWalk { g, sc })
            })
        };
        nearest_py(py, g.n(), sources, counts, k, cutoff, n_threads, &with_walk)
    }

    /// Betweenness sums over the shortest paths that start at ``sources``, once per cutoff band:
    /// ``(n_nodes, bands)`` for nodes and, with ``edges``, ``(n_arcs, bands)`` for the arcs of this graph
    /// in CSR order. Paths between ``s`` and ``t`` weigh ``weights[s] * weights[t]``.
    #[pyo3(signature = (sources, cutoffs, weights=None, edges=false, n_threads=None))]
    fn betweenness<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        cutoffs: PyReadonlyArray1<'py, f32>,
        weights: Option<PyReadonlyArray1<'py, f32>>,
        edges: bool,
        n_threads: Option<usize>,
    ) -> PyResult<BetweennessPy<'py>> {
        let g = self.view();
        let s = sources.as_slice()?;
        check_nodes(s, g.n(), "sources")?;
        let cutoffs = cutoffs.as_slice()?;
        check_cutoffs(cutoffs)?;
        let weights = betweenness_weights(&weights, g.n())?;
        let (n, m, bands) = (g.n(), g.indices.len(), cutoffs.len());
        let arcs = if edges { m * bands } else { 0 };
        let (nodes_out, arcs_out) = py.detach(|| {
            in_pool(n_threads, || {
                let rev = analysis::ReverseArcs::new(g);
                self.fold_sources(
                    s.len(),
                    || {
                        (
                            vec![0.0f64; n * bands],
                            vec![0.0f64; arcs],
                            analysis::Brandes::new(n),
                        )
                    },
                    |acc, i, sc| {
                        let edge_acc = if edges { Some(&mut acc.1[..]) } else { None };
                        analysis::betweenness(
                            g, &rev, sc, &mut acc.2, s[i], cutoffs, weights, &mut acc.0, edge_acc,
                        )
                    },
                    |mut a, b| {
                        a.0 = add_into(std::mem::take(&mut a.0), b.0);
                        a.1 = add_into(std::mem::take(&mut a.1), b.1);
                        a
                    },
                )
                .map(|acc| (acc.0, acc.1))
                .unwrap_or_else(|| (vec![0.0f64; n * bands], vec![0.0f64; arcs]))
            })
        })?;
        betweenness_out(py, (n, m, bands), nodes_out, arcs_out, edges)
    }

    /// Group Steiner forest over the undirected graph. ``group_offsets`` slices ``nodes`` into groups.
    #[pyo3(signature = (nodes, group_offsets, n_threads=None))]
    fn steiner_tree<'py>(
        &self,
        py: Python<'py>,
        nodes: PyReadonlyArray1<'py, i32>,
        group_offsets: PyReadonlyArray1<'py, i64>,
        n_threads: Option<usize>,
    ) -> PyResult<SteinerPy<'py>> {
        let g = self.view();
        let (nodes, offsets) = (nodes.as_slice()?, group_offsets.as_slice()?);
        check_groups(nodes, offsets, g.n())?;
        let (ends, costs, paths, path_offsets, arcs, weights, components) = py
            .detach(|| {
                in_pool(n_threads, || {
                    let forest = steiner::steiner_tree(g, nodes, offsets)?;
                    let mut ends = Vec::with_capacity(forest.links.len() * 2);
                    let mut costs = Vec::with_capacity(forest.links.len());
                    let mut paths = Vec::new();
                    let mut path_offsets = vec![0];
                    for link in forest.links {
                        ends.extend([link.a, link.b]);
                        costs.push(link.cost);
                        paths.extend(link.path);
                        path_offsets.push(paths.len() as i64);
                    }
                    let mut arcs = Vec::with_capacity(forest.arcs.len() * 2);
                    let mut weights = Vec::with_capacity(forest.arcs.len());
                    for (u, v, w) in forest.arcs {
                        arcs.extend([u, v]);
                        weights.push(w);
                    }
                    let ends = Array2::from_shape_vec((costs.len(), 2), ends).unwrap();
                    let arcs = Array2::from_shape_vec((weights.len(), 2), arcs).unwrap();
                    Ok::<_, &str>((
                        ends,
                        costs,
                        paths,
                        path_offsets,
                        arcs,
                        weights,
                        forest.components,
                    ))
                })
            })?
            .map_err(PyValueError::new_err)?;
        Ok((
            ends.into_pyarray(py),
            costs.into_pyarray(py),
            (paths.into_pyarray(py), path_offsets.into_pyarray(py)),
            arcs.into_pyarray(py),
            weights.into_pyarray(py),
            components.into_pyarray(py),
        ))
    }

    /// Directed costs and optional paths for reachable ordered pairs of distinct terminal groups.
    #[pyo3(signature = (nodes, group_offsets, cutoff=None, paths=false, n_threads=None))]
    fn group_distances<'py>(
        &self,
        py: Python<'py>,
        nodes: PyReadonlyArray1<'py, i32>,
        group_offsets: PyReadonlyArray1<'py, i64>,
        cutoff: Option<f32>,
        paths: bool,
        n_threads: Option<usize>,
    ) -> PyResult<GroupDistancesPy<'py>> {
        let g = self.view();
        let (nodes, offsets) = (nodes.as_slice()?, group_offsets.as_slice()?);
        check_groups(nodes, offsets, g.n())?;
        let cutoff = cutoff.unwrap_or(f32::INFINITY);
        if cutoff.is_nan() || cutoff < 0.0 {
            return Err(PyValueError::new_err(
                "cutoff must be non-negative and not NaN",
            ));
        }
        let (ends, costs, flat, cuts) = py.detach(|| {
            in_pool(n_threads, || {
                let mut ends = Vec::new();
                let mut costs = Vec::new();
                let mut flat = Vec::new();
                let mut cuts = vec![0];
                if offsets.len() > 2 {
                    let groups: Vec<_> = offsets
                        .windows(2)
                        .map(|w| &nodes[w[0] as usize..w[1] as usize])
                        .collect();
                    let mut targets = nodes.to_vec();
                    targets.sort_unstable();
                    targets.dedup();
                    let rows: Vec<_> = (0..groups.len())
                        .into_par_iter()
                        .map(|a| {
                            self.with_scratch(|scratch| {
                                let scratch = scratch.get_or_insert_with(|| Scratch::new(g.n()));
                                steiner::group_distances_from(
                                    g, &groups, a, &targets, cutoff, paths, scratch,
                                )
                            })
                        })
                        .collect();
                    for link in rows.into_iter().flatten() {
                        ends.extend([link.a, link.b]);
                        costs.push(link.cost);
                        if paths {
                            flat.extend(link.path);
                            cuts.push(flat.len() as i64);
                        }
                    }
                }
                (
                    Array2::from_shape_vec((costs.len(), 2), ends).unwrap(),
                    costs,
                    flat,
                    cuts,
                )
            })
        })?;
        Ok((
            ends.into_pyarray(py),
            costs.into_pyarray(py),
            (flat.into_pyarray(py), cuts.into_pyarray(py)),
        ))
    }

    /// Flows assigned along the shortest-path forest of every cluster of ``sources`` (one value per arc
    /// in CSR order). ``cluster_offsets`` slice ``sources`` and ``source_flows``; ``node_weights`` holds one
    /// attraction per node. A destination weighs ``node_weights[node] * decay(cost)`` with ``decay`` one of
    /// ``"gaussian"`` (``mean``, ``std``), ``"exp"`` (``beta``) or ``"flat"``. An arc keeps the flow of a
    /// cluster when it exceeds ``min_flow`` or when the arc leaves a source and the flow is positive.
    #[pyo3(signature = (sources, source_flows, cluster_offsets, node_weights, decay="gaussian", mean=None, std=None, beta=None, cutoff=None, min_flow=0.0, n_threads=None, homes=None))]
    #[allow(clippy::too_many_arguments)]
    fn assign_flows<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        source_flows: PyReadonlyArray1<'py, f64>,
        cluster_offsets: PyReadonlyArray1<'py, i64>,
        node_weights: PyReadonlyArray1<'py, f64>,
        decay: &str,
        mean: Option<f64>,
        std: Option<f64>,
        beta: Option<f64>,
        cutoff: Option<f32>,
        min_flow: f64,
        n_threads: Option<usize>,
        homes: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let g = self.view();
        let (s, flows, offsets, w) = (
            sources.as_slice()?,
            source_flows.as_slice()?,
            cluster_offsets.as_slice()?,
            node_weights.as_slice()?,
        );
        let (decay, cutoff) = flow_args(
            g.n(),
            (s, flows, offsets, w),
            decay,
            (mean, std, beta),
            cutoff,
            min_flow,
        )?;
        let out = py.detach(|| {
            in_pool(n_threads, || {
                flows::assign_flows(
                    g,
                    s,
                    flows,
                    offsets,
                    w,
                    decay,
                    cutoff,
                    min_flow,
                    homes.unwrap_or(usize::MAX),
                )
            })
        })?;
        Ok(out.into_pyarray(py))
    }

    /// Load given trips: group ``g`` leaves ``origins[g]`` with the rows ``offsets[g]:offsets[g + 1]`` of
    /// ``destinations`` and ``flows``. Returns the trips of every arc, shape ``(n_arcs, n_columns)``, where row
    /// ``r`` counts in the column ``columns[r]``, and the cost of every row (infinite: not reached).
    #[pyo3(signature = (origins, offsets, destinations, flows, columns, n_columns, cutoff=None, n_threads=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn load_trips<'py>(
        &self,
        py: Python<'py>,
        origins: PyReadonlyArray1<'py, i32>,
        offsets: PyReadonlyArray1<'py, i64>,
        destinations: PyReadonlyArray1<'py, i32>,
        flows: PyReadonlyArray1<'py, f64>,
        columns: PyReadonlyArray1<'py, u32>,
        n_columns: usize,
        cutoff: Option<f32>,
        n_threads: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f32>>)> {
        let g = self.view();
        let trips = trips::Trips {
            origins: origins.as_slice()?,
            offsets: offsets.as_slice()?,
            destinations: destinations.as_slice()?,
            flows: flows.as_slice()?,
        };
        let cutoff = check_trips(g.n(), &trips, cutoff)?;
        let columns = columns.as_slice()?;
        if columns.len() != trips.flows.len() || columns.iter().any(|&c| c as usize >= n_columns) {
            return Err(PyValueError::new_err(
                "columns must hold one value below n_columns per row",
            ));
        }
        let (arcs, costs) = py.detach(|| {
            in_pool(n_threads, || {
                trips::load(g, trips, columns, n_columns, cutoff)
            })
        })?;
        let arcs = Array2::from_shape_vec((g.indices.len(), n_columns), arcs)
            .expect("one value per arc and column");
        Ok((arcs.into_pyarray(py), costs.into_pyarray(py)))
    }
}

/// Routes to ``targets`` from one compact search tree: a flat node array and ``len(targets) + 1``
/// offsets (an empty slice for a target that is not in the tree). ``reverse`` lists target first.
#[pyfunction]
fn reconstruct_paths<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray1<'py, i32>,
    parents: PyReadonlyArray1<'py, i32>,
    targets: PyReadonlyArray1<'py, i32>,
    reverse: bool,
) -> PyResult<RoutesPy<'py>> {
    let (n, p, t) = (nodes.as_slice()?, parents.as_slice()?, targets.as_slice()?);
    if n.len() != p.len() {
        return Err(PyValueError::new_err(
            "nodes and parents must have the same length",
        ));
    }
    let (flat, offsets) = py.detach(|| {
        let mut flat = Vec::new();
        let mut offsets = Vec::with_capacity(t.len() + 1);
        offsets.push(0i64);
        for &target in t {
            dijkstra::reconstruct(n, p, target, reverse, &mut flat);
            offsets.push(flat.len() as i64);
        }
        (flat, offsets)
    });
    Ok((flat.into_pyarray(py), offsets.into_pyarray(py)))
}

/// CSR matrix of ``n`` nodes from arcs ``rows[k] -> cols[k]`` with ``data[k]``; parallel arcs merged
/// with ``reduce`` (``"min"`` or ``"max"``), columns sorted within rows.
#[pyfunction]
fn build_csr<'py>(
    py: Python<'py>,
    n: usize,
    rows: PyReadonlyArray1<'py, i64>,
    cols: PyReadonlyArray1<'py, i64>,
    data: PyReadonlyArray1<'py, f32>,
    reduce: &str,
) -> PyResult<CsrPy<'py>> {
    let (r, c, d) = (rows.as_slice()?, cols.as_slice()?, data.as_slice()?);
    let reduce = match reduce {
        "min" => Reduce::Min,
        "max" => Reduce::Max,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported reduce {other:?}"
            )))
        }
    };
    if r.len() != c.len() || r.len() != d.len() {
        return Err(PyValueError::new_err(
            "rows, cols and data must have the same length",
        ));
    }
    if r.iter().chain(c).any(|&v| v < 0 || v as usize >= n) {
        return Err(PyValueError::new_err("node position out of range"));
    }
    if r.len() > i32::MAX as usize {
        return Err(PyValueError::new_err("too many arcs for int32 CSR indices"));
    }
    Ok(csr_py(py, py.detach(|| csr::build(n, r, c, d, reduce))))
}

fn pattern<'a>(indptr: &'a [i32], indices: &'a [i32]) -> PyResult<()> {
    let data = vec![0f32; indices.len()];
    let g = Csr {
        indptr,
        indices,
        data: &data,
    };
    g.validate(false).map_err(PyValueError::new_err)
}

/// Connected component label of every node of a symmetric CSR pattern.
#[pyfunction]
fn connected_components<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let (ip, ix) = (indptr.as_slice()?, indices.as_slice()?);
    pattern(ip, ix)?;
    Ok(py.detach(|| components::connected(ip, ix)).into_pyarray(py))
}

/// Strongly connected component label of every node, given the CSR pattern and its transpose.
#[pyfunction]
fn strongly_connected_components<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
    rindptr: PyReadonlyArray1<'py, i32>,
    rindices: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let (ip, ix) = (indptr.as_slice()?, indices.as_slice()?);
    let (rip, rix) = (rindptr.as_slice()?, rindices.as_slice()?);
    pattern(ip, ix)?;
    pattern(rip, rix)?;
    if ip.len() != rip.len() || ix.len() != rix.len() {
        return Err(PyValueError::new_err(
            "the transpose must have the same shape",
        ));
    }
    Ok(py
        .detach(|| components::strong(ip, ix, rip, rix))
        .into_pyarray(py))
}

fn tags_py(py: Python<'_>, tags: Vec<pbf::Tags>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    tags.into_iter()
        .map(|pairs| {
            let dict = PyDict::new(py);
            for (key, value) in pairs {
                dict.set_item(key, value)?;
            }
            Ok(dict)
        })
        .collect()
}

fn degrees(values: Vec<i32>) -> Vec<f64> {
    values.into_iter().map(|v| f64::from(v) / 1e7).collect()
}

/// Sorted unique ids from an optional int64 array.
fn sorted_ids(ids: Option<PyReadonlyArray1<'_, i64>>) -> Option<Vec<i64>> {
    ids.map(|ids| {
        let mut ids: Vec<i64> = ids.as_array().iter().copied().collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    })
}

fn read_error(e: String) -> PyErr {
    pyo3::exceptions::PyOSError::new_err(e)
}

/// A clause ``(key, op, value, ignore_case)`` of an Overpass tag filter.
type ClauseIn = (String, String, Option<String>, bool);

fn clauses_of(clauses: Vec<ClauseIn>) -> PyResult<Vec<pbf::Clause>> {
    clauses
        .into_iter()
        .map(|(key, op, value, ignore_case)| pbf::Clause::new(key, &op, value, ignore_case))
        .collect::<Result<Vec<_>, _>>()
        .map_err(PyValueError::new_err)
}

fn clause_groups(groups: Option<Vec<Vec<ClauseIn>>>) -> PyResult<Option<Vec<Vec<pbf::Clause>>>> {
    groups
        .map(|groups| groups.into_iter().map(clauses_of).collect())
        .transpose()
}

fn bboxes_of(bboxes: Option<Vec<(f64, f64, f64, f64)>>) -> Option<Vec<[f64; 4]>> {
    bboxes.map(|b| b.into_iter().map(|(a, b, c, d)| [a, b, c, d]).collect())
}

/// Ways: ids, node-ref offsets, node refs, coordinate offsets, lon, lat, tags.
type WaysPy<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Vec<Bound<'py, PyDict>>,
);

/// Nodes: ids, lon, lat, tags.
type NodesPy<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Vec<Bound<'py, PyDict>>,
);

/// Relations: ids, member offsets, member types (0 node, 1 way, 2 relation), member refs, roles, tags.
type RelationsPy<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyArray1<i64>>,
    Vec<String>,
    Vec<Bound<'py, PyDict>>,
);

/// Ids of one output of `PbfFile.extract`: path, node ids, way ids, relation ids, optional bbox.
type OutputPy<'py> = (
    std::path::PathBuf,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    Option<(f64, f64, f64, f64)>,
);

/// An OpenStreetMap ``.pbf`` file. Queries decode blocks in parallel and return elements in file order;
/// the first one records a block index that lets later ones skip blocks that cannot match.
#[pyclass(frozen, module = "iduedu._rust")]
struct PbfFile {
    inner: pbf::PbfFile,
}

#[pymethods]
impl PbfFile {
    #[new]
    fn new(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let inner = py
            .detach(|| pbf::PbfFile::open(&path))
            .map_err(PyValueError::new_err)?;
        Ok(PbfFile { inner })
    }

    #[getter]
    fn path(&self) -> std::path::PathBuf {
        self.inner.path().to_path_buf()
    }

    /// The header block as a dict.
    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let header = py.detach(|| self.inner.header()).map_err(read_error)?;
        let dict = PyDict::new(py);
        dict.set_item("bbox", header.bbox.map(|b| (b[0], b[1], b[2], b[3])))?;
        dict.set_item("required_features", header.required_features)?;
        dict.set_item("optional_features", header.optional_features)?;
        dict.set_item("writing_program", header.writing_program)?;
        dict.set_item("source", header.source)?;
        dict.set_item(
            "osmosis_replication_timestamp",
            header.replication_timestamp,
        )?;
        dict.set_item(
            "osmosis_replication_sequence_number",
            header.replication_sequence_number,
        )?;
        dict.set_item("osmosis_replication_base_url", header.replication_base_url)?;
        Ok(dict)
    }

    /// Ways whose tags pass every clause ``(key, op, value, ignore_case)`` of an Overpass filter, carry one
    /// of ``any_keys``, pass every clause of one of the ``any_of`` clause groups and have an id in ``ids``
    /// (each when given). Way ``i`` has refs
    /// ``refs[ref_offsets[i]:ref_offsets[i + 1]]`` and, with ``locations``, coordinates
    /// ``lon/lat[coord_offsets[i]:coord_offsets[i + 1]]`` of its nodes found in the file. ``bboxes``
    /// (``(minx, miny, maxx, maxy)`` in degrees, needs ``locations``) keeps the ways whose coordinate box
    /// meets one of them. Without ``tags`` the tag list is empty.
    #[pyo3(signature = (clauses=Vec::new(), *, any_keys=None, any_of=None, ids=None, bboxes=None, locations=true, tags=true))]
    #[allow(clippy::too_many_arguments)]
    fn ways<'py>(
        &self,
        py: Python<'py>,
        clauses: Vec<ClauseIn>,
        any_keys: Option<Vec<String>>,
        any_of: Option<Vec<Vec<ClauseIn>>>,
        ids: Option<PyReadonlyArray1<'py, i64>>,
        bboxes: Option<Vec<(f64, f64, f64, f64)>>,
        locations: bool,
        tags: bool,
    ) -> PyResult<WaysPy<'py>> {
        let clauses = clauses_of(clauses)?;
        let any_of = clause_groups(any_of)?;
        let ids = sorted_ids(ids);
        let bboxes = bboxes_of(bboxes);
        if bboxes.is_some() && !locations {
            return Err(PyValueError::new_err("bboxes needs locations=True"));
        }
        let query = pbf::WayQuery {
            clauses: &clauses,
            any_keys: any_keys.as_deref(),
            any_of: any_of.as_deref(),
            ids: ids.as_deref(),
            tags,
        };
        let file = &self.inner;
        let (ways, coord_offsets, lon, lat) = py
            .detach(|| {
                if locations {
                    pbf::ways_with_coords(file, &query, bboxes.as_deref())
                        .map(|w| (w.ways, w.coord_offsets, w.lon, w.lat))
                } else {
                    file.ways(&query).map(|w| {
                        let offsets = vec![0i64; w.ids.len() + 1];
                        (w, offsets, Vec::new(), Vec::new())
                    })
                }
            })
            .map_err(read_error)?;
        Ok((
            ways.ids.into_pyarray(py),
            ways.ref_offsets.into_pyarray(py),
            ways.refs.into_pyarray(py),
            coord_offsets.into_pyarray(py),
            degrees(lon).into_pyarray(py),
            degrees(lat).into_pyarray(py),
            tags_py(py, ways.tags)?,
        ))
    }

    /// The nodes with one of ``ids`` found in the file, with locations (degrees) and tags.
    fn nodes<'py>(
        &self,
        py: Python<'py>,
        ids: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<NodesPy<'py>> {
        let ids = sorted_ids(Some(ids)).unwrap_or_default();
        let nodes = py.detach(|| self.inner.nodes(&ids)).map_err(read_error)?;
        Ok((
            nodes.ids.into_pyarray(py),
            degrees(nodes.lon).into_pyarray(py),
            degrees(nodes.lat).into_pyarray(py),
            tags_py(py, nodes.tags)?,
        ))
    }

    /// Tagged nodes passing every clause of one of the ``any_of`` clause groups and lying in one of
    /// ``bboxes`` (``(minx, miny, maxx, maxy)`` in degrees, when given), with locations and tags.
    #[pyo3(signature = (any_of, *, bboxes=None))]
    fn tagged_nodes<'py>(
        &self,
        py: Python<'py>,
        any_of: Vec<Vec<ClauseIn>>,
        bboxes: Option<Vec<(f64, f64, f64, f64)>>,
    ) -> PyResult<NodesPy<'py>> {
        let any_of = clause_groups(Some(any_of))?.unwrap_or_default();
        let bboxes = bboxes_of(bboxes);
        let query = pbf::NodeQuery {
            any_of: &any_of,
            bboxes: bboxes.as_deref(),
        };
        let nodes = py
            .detach(|| self.inner.tagged_nodes(&query))
            .map_err(read_error)?;
        Ok((
            nodes.ids.into_pyarray(py),
            degrees(nodes.lon).into_pyarray(py),
            degrees(nodes.lat).into_pyarray(py),
            tags_py(py, nodes.tags)?,
        ))
    }

    /// Relations with an id in ``ids``, carrying one of the ``tags`` pairs, passing every clause of one
    /// of the ``any_of`` clause groups and with a node member in ``contains_nodes``, each condition when
    /// given. Relation ``i`` has the members ``member_*[member_offsets[i]:member_offsets[i + 1]]``.
    #[pyo3(signature = (*, ids=None, tags=None, any_of=None, contains_nodes=None))]
    fn relations<'py>(
        &self,
        py: Python<'py>,
        ids: Option<PyReadonlyArray1<'py, i64>>,
        tags: Option<Vec<(String, String)>>,
        any_of: Option<Vec<Vec<ClauseIn>>>,
        contains_nodes: Option<PyReadonlyArray1<'py, i64>>,
    ) -> PyResult<RelationsPy<'py>> {
        let ids = sorted_ids(ids);
        let any_of = clause_groups(any_of)?;
        let contains_nodes = sorted_ids(contains_nodes);
        let query = pbf::RelationQuery {
            ids: ids.as_deref(),
            tags: tags.as_deref(),
            any_of: any_of.as_deref(),
            contains_nodes: contains_nodes.as_deref(),
        };
        let relations = py
            .detach(|| self.inner.relations(&query))
            .map_err(read_error)?;
        Ok((
            relations.ids.into_pyarray(py),
            relations.member_offsets.into_pyarray(py),
            relations.member_types.into_pyarray(py),
            relations.member_refs.into_pyarray(py),
            relations.member_roles,
            tags_py(py, relations.tags)?,
        ))
    }

    /// Write one new file per output ``(path, node_ids, way_ids, relation_ids, bbox)`` with exactly those
    /// elements, in one pass over this file. Headers keep the replication fields of this file.
    fn extract(
        &self,
        py: Python<'_>,
        outputs: Vec<OutputPy<'_>>,
        writing_program: String,
    ) -> PyResult<()> {
        let outputs: Vec<pbf_write::Output> = outputs
            .into_iter()
            .map(|(path, nodes, ways, relations, bbox)| pbf_write::Output {
                path,
                ids: [
                    sorted_ids(Some(nodes)).unwrap_or_default(),
                    sorted_ids(Some(ways)).unwrap_or_default(),
                    sorted_ids(Some(relations)).unwrap_or_default(),
                ],
                bbox: bbox.map(|(a, b, c, d)| [a, b, c, d]),
            })
            .collect();
        py.detach(|| pbf_write::extract(&self.inner, &outputs, &writing_program))
            .map_err(read_error)
    }
}

/// Node input of `write_pbf`: id, lon, lat (degrees) and tag pairs.
type NodeIn = (i64, f64, f64, Vec<(String, String)>);
/// Way input of `write_pbf`: id, node refs and tag pairs.
type WayIn = (i64, Vec<i64>, Vec<(String, String)>);
/// Relation input of `write_pbf`: id, members ``(type, ref, role)`` and tag pairs.
type RelationIn = (i64, Vec<(String, i64, String)>, Vec<(String, String)>);

/// Write a small ``.pbf`` file from element lists, nodes, then ways, then relations, each in the given
/// order. Member types are ``"n"``/``"node"``, ``"w"``/``"way"`` or ``"r"``/``"relation"``.
#[pyfunction]
#[pyo3(signature = (path, nodes, ways, relations, *, replication_timestamp=None, bbox=None, sorted=true, writing_program=None))]
#[allow(clippy::too_many_arguments)]
fn write_pbf(
    py: Python<'_>,
    path: std::path::PathBuf,
    nodes: Vec<NodeIn>,
    ways: Vec<WayIn>,
    relations: Vec<RelationIn>,
    replication_timestamp: Option<i64>,
    bbox: Option<(f64, f64, f64, f64)>,
    sorted: bool,
    writing_program: Option<String>,
) -> PyResult<()> {
    let to_int = |deg: f64| -> PyResult<i32> {
        let value = (deg * 1e7).round();
        if value.is_finite() && value.abs() <= f64::from(i32::MAX) {
            Ok(value as i32)
        } else {
            Err(PyValueError::new_err(format!("invalid coordinate {deg}")))
        }
    };
    let mut elements = Vec::with_capacity(nodes.len() + ways.len() + relations.len());
    for (id, lon, lat, tags) in nodes {
        elements.push(pbf_write::Element::Node {
            id,
            lon: to_int(lon)?,
            lat: to_int(lat)?,
            tags,
        });
    }
    for (id, refs, tags) in ways {
        elements.push(pbf_write::Element::Way { id, refs, tags });
    }
    for (id, members, tags) in relations {
        let members = members
            .into_iter()
            .map(|(kind, member, role)| {
                let code = match kind.as_str() {
                    "n" | "node" => pbf::Kind::Node,
                    "w" | "way" => pbf::Kind::Way,
                    "r" | "relation" => pbf::Kind::Relation,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown member type {other:?}"
                        )))
                    }
                };
                Ok((code as u8, member, role))
            })
            .collect::<PyResult<Vec<_>>>()?;
        elements.push(pbf_write::Element::Relation { id, members, tags });
    }
    let header = pbf::Header {
        bbox: bbox.map(|(a, b, c, d)| [a, b, c, d]),
        required_features: vec!["OsmSchema-V0.6".into(), "DenseNodes".into()],
        optional_features: if sorted {
            vec!["Sort.Type_then_ID".into()]
        } else {
            Vec::new()
        },
        writing_program: Some(writing_program.unwrap_or_else(|| "iduedu".into())),
        source: None,
        replication_timestamp,
        replication_sequence_number: None,
        replication_base_url: None,
    };
    py.detach(|| pbf_write::write(&path, &header, elements))
        .map_err(read_error)
}

/// Chains of edges that may be travelled against their drawing (see `chains::merge_oriented`): edges run
/// from ``starts`` to ``ends``, ``two_way`` marks the edges travelled both ways and ``keep`` the nodes that
/// must stay. Returns the edge order, whether each is travelled backwards, and ``n_chains + 1`` offsets.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn merge_oriented_chains<'py>(
    py: Python<'py>,
    starts: PyReadonlyArray1<'py, u32>,
    ends: PyReadonlyArray1<'py, u32>,
    keys: PyReadonlyArray1<'py, u32>,
    two_way: PyReadonlyArray1<'py, bool>,
    keep: PyReadonlyArray1<'py, bool>,
) -> PyResult<(
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let (s, e, k) = (starts.as_slice()?, ends.as_slice()?, keys.as_slice()?);
    let (t, kp) = (two_way.as_slice()?, keep.as_slice()?);
    if e.len() != s.len() || k.len() != s.len() || t.len() != s.len() {
        return Err(PyValueError::new_err(
            "starts, ends, keys and two_way must have the same length",
        ));
    }
    let n_nodes = kp.len();
    if s.iter().chain(e).any(|&v| v as usize >= n_nodes) {
        return Err(PyValueError::new_err("edge node out of range of keep"));
    }
    let (order, reversed, offsets) = py.detach(|| chains::merge_oriented(s, e, k, t, kp, n_nodes));
    Ok((
        order.into_pyarray(py),
        reversed.into_pyarray(py),
        offsets.into_pyarray(py),
    ))
}

/// Nodes and edges of public-transport routes: node route, id, xy, is platform; edge route, u, v, is
/// boarding, point offsets, points, speed; and the routes left out, with why.
type PtRoutesPy<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Vec<(usize, String)>,
);

type SplitPiecesPy<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

/// Split XY lines at sorted cut distances. Endpoints are cut positions, or -1/-2 for u/v.
#[pyfunction]
fn split_edges<'py>(
    py: Python<'py>,
    xy: PyReadonlyArray1<'py, f64>,
    coord_offsets: PyReadonlyArray1<'py, i64>,
    distances: PyReadonlyArray1<'py, f64>,
    cut_offsets: PyReadonlyArray1<'py, i64>,
) -> PyResult<SplitPiecesPy<'py>> {
    let (xy, coords, cuts, offsets) = (
        xy.as_slice()?,
        coord_offsets.as_slice()?,
        distances.as_slice()?,
        cut_offsets.as_slice()?,
    );
    check_offsets(coords, xy.len() / 2, "coord_offsets")?;
    check_offsets(offsets, cuts.len(), "cut_offsets")?;
    if xy.len() % 2 != 0
        || coords.len() != offsets.len()
        || coords.windows(2).any(|w| w[1] - w[0] < 2)
    {
        return Err(PyValueError::new_err(
            "Expected at least two XY coordinates per edge and one cut range per edge",
        ));
    }
    if offsets.windows(2).any(|w| {
        let edge_cuts = &cuts[w[0] as usize..w[1] as usize];
        edge_cuts.iter().any(|cut| !cut.is_finite() || *cut < 0.0)
            || edge_cuts.windows(2).any(|w| w[0] > w[1])
    }) || xy.iter().any(|value| !value.is_finite())
    {
        return Err(PyValueError::new_err(
            "Expected finite coordinates and sorted, finite, nonnegative cuts per edge",
        ));
    }
    let pieces = py.detach(|| split::split_edges(xy, coords, cuts, offsets));
    Ok((
        pieces.coords.into_pyarray(py),
        pieces.offsets.into_pyarray(py),
        pieces.edges.into_pyarray(py),
        pieces.starts.into_pyarray(py),
        pieces.ends.into_pyarray(py),
    ))
}

/// Shared checks of the rows of trips; returns the cutoff.
fn check_trips(n: usize, trips: &trips::Trips, cutoff: Option<f32>) -> PyResult<f32> {
    check_nodes(trips.origins, n, "origins")?;
    check_nodes(trips.destinations, n, "destinations")?;
    check_offsets(trips.offsets, trips.destinations.len(), "offsets")?;
    if trips.offsets.len() != trips.origins.len() + 1 {
        return Err(PyValueError::new_err(
            "offsets must have one value more than origins",
        ));
    }
    if trips.flows.len() != trips.destinations.len()
        || trips.flows.iter().any(|f| !f.is_finite() || *f < 0.0)
    {
        return Err(PyValueError::new_err(
            "flows must hold one finite non-negative value per destination",
        ));
    }
    let cutoff = cutoff.unwrap_or(f32::INFINITY);
    if cutoff.is_nan() || cutoff < 0.0 {
        return Err(PyValueError::new_err("cutoff must be non-negative"));
    }
    Ok(cutoff)
}

/// Shared checks of the flow bindings: the decay of a destination weight and the cutoff.
#[allow(clippy::type_complexity)]
fn flow_args(
    n: usize,
    (s, flows, offsets, w): (&[i32], &[f64], &[i64], &[f64]),
    decay: &str,
    (mean, std, beta): (Option<f64>, Option<f64>, Option<f64>),
    cutoff: Option<f32>,
    min_flow: f64,
) -> PyResult<(flows::FlowDecay, f32)> {
    check_nodes(s, n, "sources")?;
    if flows.len() != s.len() || flows.iter().any(|f| !f.is_finite() || *f < 0.0) {
        return Err(PyValueError::new_err(
            "source_flows must hold one finite non-negative value per source",
        ));
    }
    check_offsets(offsets, s.len(), "cluster_offsets")?;
    if w.len() != n || w.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(PyValueError::new_err(
            "node_weights must hold one finite non-negative value per node",
        ));
    }
    let decay = match (decay, mean, std, beta) {
        ("flat", _, _, _) => flows::FlowDecay::Flat,
        ("exp", _, _, Some(beta)) if beta.is_finite() && beta >= 0.0 => {
            flows::FlowDecay::Exp { beta }
        }
        ("gaussian", Some(mean), Some(std), _)
            if mean.is_finite() && std.is_finite() && std > 0.0 =>
        {
            flows::FlowDecay::Gaussian { mean, std }
        }
        ("exp", ..) => {
            return Err(PyValueError::new_err(
                "decay='exp' needs a finite non-negative beta",
            ))
        }
        ("gaussian", ..) => {
            return Err(PyValueError::new_err(
                "decay='gaussian' needs a finite mean and a finite positive std",
            ))
        }
        (other, ..) => {
            return Err(PyValueError::new_err(format!(
                "decay must be 'gaussian', 'exp' or 'flat', got {other:?}"
            )))
        }
    };
    let cutoff = cutoff.unwrap_or(f32::INFINITY);
    if cutoff.is_nan() || cutoff < 0.0 {
        return Err(PyValueError::new_err("cutoff must be non-negative"));
    }
    if !min_flow.is_finite() {
        return Err(PyValueError::new_err("min_flow must be finite"));
    }
    Ok((decay, cutoff))
}

/// Shared check of betweenness end weights: one finite non-negative value per node.
fn betweenness_weights<'a>(
    weights: &'a Option<PyReadonlyArray1<'_, f32>>,
    n: usize,
) -> PyResult<Option<&'a [f32]>> {
    match weights {
        Some(w) => {
            let w = w.as_slice()?;
            if w.len() != n || w.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(PyValueError::new_err(
                    "weights must hold one finite non-negative value per node",
                ));
            }
            Ok(Some(w))
        }
        None => Ok(None),
    }
}

/// Betweenness sums as ``(n_nodes, bands)`` and, with ``edges``, ``(n_arcs, bands)`` arrays.
fn betweenness_out(
    py: Python<'_>,
    (n, m, bands): (usize, usize, usize),
    nodes_out: Vec<f64>,
    arcs_out: Vec<f64>,
    edges: bool,
) -> PyResult<BetweennessPy<'_>> {
    let nodes_arr = Array2::from_shape_vec((n, bands), nodes_out)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let arcs_arr = if edges {
        Some(
            Array2::from_shape_vec((m, bands), arcs_out)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )
    } else {
        None
    };
    Ok((nodes_arr.into_pyarray(py), arcs_arr))
}

/// Check that `offsets` run from 0 to `len` without going back.
fn check_offsets(offsets: &[i64], len: usize, name: &str) -> PyResult<()> {
    let ok = offsets.first() == Some(&0)
        && offsets.last().is_some_and(|&last| last as usize == len)
        && offsets.windows(2).all(|w| w[0] <= w[1]);
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must rise from 0 to {len}"
        )))
    }
}

/// An ``(n, 2)`` float64 array as points.
fn xy_points(xy: &PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<Vec<pt_routes::Xy>> {
    if xy.as_array().ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "{name} must have the shape (n, 2)"
        )));
    }
    Ok(xy
        .as_slice()?
        .chunks_exact(2)
        .map(|c| [c[0], c[1]])
        .collect())
}

/// Public-transport routes, all at once (see `pt_routes`). Points are projected, in metres: ``xy`` holds
/// them all. Route ``r`` has the ways ``way_offsets[r]..way_offsets[r + 1]`` (way ``w`` with the points
/// ``way_points[w]..way_points[w + 1]`` and the speed ``way_speeds[w]``) and the members
/// ``member_offsets[r]..member_offsets[r + 1]``: stops and platforms in relation order, member ``m`` with the
/// points ``member_points[m]..member_points[m + 1]`` (one for a node, a way's for a way, which stands at its
/// centroid), the reference index ``member_refs[m]``, the rank ``member_ranks[m]`` (negative: unknown),
/// ``member_platform[m]``, and for a stop the reference index of a platform known from elsewhere
/// (``member_stand_ins[m]``, negative: none) at ``member_stand_in_xy[m]`` (NaN: beside the path). Node ids
/// are ``2 * reference``, or ``2 * reference + 1`` for a node made up from a member; ``kinds_apart`` keeps a
/// stop and a platform with one id as two nodes. A route that cannot be parsed gives nothing and is listed
/// with the reason.
#[pyfunction]
#[pyo3(signature = (xy, way_offsets, way_points, way_speeds, member_offsets, member_points, member_refs, member_ranks, member_platform, member_stand_ins, member_stand_in_xy, kinds_apart=false, n_threads=None))]
#[allow(clippy::too_many_arguments)]
fn parse_pt_routes<'py>(
    py: Python<'py>,
    xy: PyReadonlyArray2<'py, f64>,
    way_offsets: PyReadonlyArray1<'py, i64>,
    way_points: PyReadonlyArray1<'py, i64>,
    way_speeds: PyReadonlyArray1<'py, f64>,
    member_offsets: PyReadonlyArray1<'py, i64>,
    member_points: PyReadonlyArray1<'py, i64>,
    member_refs: PyReadonlyArray1<'py, i64>,
    member_ranks: PyReadonlyArray1<'py, i64>,
    member_platform: PyReadonlyArray1<'py, bool>,
    member_stand_ins: PyReadonlyArray1<'py, i64>,
    member_stand_in_xy: PyReadonlyArray2<'py, f64>,
    kinds_apart: bool,
    n_threads: Option<usize>,
) -> PyResult<PtRoutesPy<'py>> {
    let points = xy_points(&xy, "xy")?;
    let stand_in_xy = xy_points(&member_stand_in_xy, "member_stand_in_xy")?;
    let (wo, wp, ws) = (
        way_offsets.as_slice()?,
        way_points.as_slice()?,
        way_speeds.as_slice()?,
    );
    let (mo, mp) = (member_offsets.as_slice()?, member_points.as_slice()?);
    let (mr, mk, mf) = (
        member_refs.as_slice()?,
        member_ranks.as_slice()?,
        member_platform.as_slice()?,
    );
    let ms = member_stand_ins.as_slice()?;
    if mo.len() != wo.len() || wo.is_empty() {
        return Err(PyValueError::new_err(
            "way_offsets and member_offsets must have one entry per route and one more",
        ));
    }
    if wp.len() != ws.len() + 1
        || mp.len() != mr.len() + 1
        || [mk.len(), mf.len(), ms.len(), stand_in_xy.len()]
            .iter()
            .any(|&n| n != mr.len())
    {
        return Err(PyValueError::new_err(
            "way_points, way_speeds and the member arrays disagree in length",
        ));
    }
    check_offsets(wo, ws.len(), "way_offsets")?;
    check_offsets(mo, mr.len(), "member_offsets")?;
    if wp
        .iter()
        .chain(mp)
        .any(|&p| p < 0 || p as usize > points.len())
        || wp.windows(2).chain(mp.windows(2)).any(|w| w[0] > w[1])
    {
        return Err(PyValueError::new_err(
            "way_points and member_points must rise within xy",
        ));
    }
    if mr.iter().any(|&r| r < 0) {
        return Err(PyValueError::new_err("member_refs must not be negative"));
    }

    let parsed = py.detach(|| {
        let routes: Vec<pt_routes::Route> = (0..wo.len() - 1)
            .map(|r| {
                let ways = (wo[r] as usize..wo[r + 1] as usize)
                    .map(|w| pt_routes::Way {
                        coords: &points[wp[w] as usize..wp[w + 1] as usize],
                        speed: ws[w],
                    })
                    .collect();
                let (mut stops, mut platforms) = (Vec::new(), Vec::new());
                for m in mo[r] as usize..mo[r + 1] as usize {
                    let Some(at) = pt_routes::centroid(&points[mp[m] as usize..mp[m + 1] as usize])
                    else {
                        continue;
                    };
                    let member = pt_routes::Member {
                        xy: at,
                        reference: mr[m],
                        rank: mk[m],
                        stand_in: ms[m],
                        stand_in_xy: stand_in_xy[m],
                    };
                    if mf[m] {
                        platforms.push(member);
                    } else {
                        stops.push(member);
                    }
                }
                pt_routes::Route {
                    ways,
                    stops,
                    platforms,
                    kinds_apart,
                }
            })
            .collect();
        in_pool(n_threads, || pt_routes::parse_routes(&routes))
    })?;

    let (mut node_route, mut node_id, mut node_xy, mut node_platform) =
        (vec![], vec![], vec![], vec![]);
    let (mut edge_route, mut edge_u, mut edge_v, mut edge_boarding) =
        (vec![], vec![], vec![], vec![]);
    let (mut edge_offsets, mut edge_xy, mut edge_speed) = (vec![0i64], vec![], vec![]);
    let mut failed = Vec::new();
    for (r, result) in parsed.into_iter().enumerate() {
        let route = match result {
            Ok(route) => route,
            Err(message) => {
                failed.push((r, message));
                continue;
            }
        };
        for node in route.nodes {
            node_route.push(r as i64);
            node_id.push(node.id);
            node_xy.extend_from_slice(&node.xy);
            node_platform.push(node.platform);
        }
        for edge in route.edges {
            edge_route.push(r as i64);
            edge_u.push(edge.u);
            edge_v.push(edge.v);
            edge_boarding.push(edge.boarding);
            for p in &edge.coords {
                edge_xy.extend_from_slice(p);
            }
            edge_offsets.push((edge_xy.len() / 2) as i64);
            edge_speed.push(edge.speed);
        }
    }
    let n_nodes = node_id.len();
    let n_points = edge_xy.len() / 2;
    let to_err = |e: numpy::ndarray::ShapeError| PyValueError::new_err(e.to_string());
    Ok((
        node_route.into_pyarray(py),
        node_id.into_pyarray(py),
        Array2::from_shape_vec((n_nodes, 2), node_xy)
            .map_err(to_err)?
            .into_pyarray(py),
        node_platform.into_pyarray(py),
        edge_route.into_pyarray(py),
        edge_u.into_pyarray(py),
        edge_v.into_pyarray(py),
        edge_boarding.into_pyarray(py),
        edge_offsets.into_pyarray(py),
        Array2::from_shape_vec((n_points, 2), edge_xy)
            .map_err(to_err)?
            .into_pyarray(py),
        edge_speed.into_pyarray(py),
        failed,
    ))
}

fn alternatives_py(py: Python<'_>, found: Vec<penalty::Alternative>) -> AlternativesPy<'_> {
    let mut costs = Vec::with_capacity(found.len());
    let mut overlaps = Vec::with_capacity(found.len());
    let mut flat = Vec::new();
    let mut offsets = vec![0i64];
    for (cost, overlap, route) in found {
        costs.push(cost);
        overlaps.push(overlap);
        flat.extend(route);
        offsets.push(flat.len() as i64);
    }
    (
        costs.into_pyarray(py),
        overlaps.into_pyarray(py),
        flat.into_pyarray(py),
        offsets.into_pyarray(py),
    )
}

fn ranked_pairs_py(py: Python<'_>, found: Vec<(f32, Vec<i32>)>) -> PairsPy<'_> {
    let mut costs = Vec::with_capacity(found.len());
    let mut flat = Vec::new();
    let mut offsets = vec![0i64];
    for (cost, route) in found {
        costs.push(cost);
        flat.extend(route);
        offsets.push(flat.len() as i64);
    }
    pairs_py(py, (costs, flat, offsets))
}

/// A ``CsrGraph`` with a timetable: earliest-arrival searches that leave at a given time.
///
/// ``edge_u``/``edge_v`` are arcs of ``graph`` (node positions) of kind ``edge_kind``: ``-2`` boarding,
/// ``s >= 0`` travel along segment ``s``. Segment ``s`` has the trips ``seg_off[s]:seg_off[s + 1]`` of
/// ``deps`` (departures from its first stop) and ``arrs`` (arrivals at its second stop), in minutes after
/// midnight of the service day. Every other arc keeps its weight.
#[pyclass(frozen, module = "iduedu._rust")]
struct TimetableGraph {
    graph: Py<CsrGraph>,
    timetable: Timetable,
    scratch: Mutex<Vec<TdScratch>>,
    lower_weights: OnceLock<Vec<f32>>,
    landmarks: OnceLock<alt::Landmarks>,
}

type PassengerMovesPy<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
);
type PassengerDetailsPy<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
);
type PassengerLoadsPy<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    PassengerMovesPy<'py>,
    Option<PassengerDetailsPy<'py>>,
);

/// A timetable and its walking links for destination-based passenger assignment.
#[pyclass]
struct Passengers {
    network: passengers::Network,
}

#[pymethods]
impl Passengers {
    /// Return leg loads, refusal moves and optional row metrics and arc loads.
    #[pyo3(signature = (row_origin, row_departure, row_destination, row_flow, feel, share, hope, wait_weight, walk_weight, transfer_price, min_transfer, tolerance, cutoff, period, detailed, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn load<'py>(
        &self,
        py: Python<'py>,
        row_origin: PyReadonlyArray1<'py, u32>,
        row_departure: PyReadonlyArray1<'py, f32>,
        row_destination: PyReadonlyArray1<'py, u32>,
        row_flow: PyReadonlyArray1<'py, f64>,
        feel: PyReadonlyArray1<'py, f32>,
        share: PyReadonlyArray1<'py, f32>,
        hope: PyReadonlyArray1<'py, f32>,
        wait_weight: f32,
        walk_weight: f32,
        transfer_price: f32,
        min_transfer: f32,
        tolerance: f32,
        cutoff: f32,
        period: (f64, f64, usize),
        detailed: bool,
        n_threads: Option<usize>,
    ) -> PyResult<PassengerLoadsPy<'py>> {
        let rows = passengers::Rows {
            origin: row_origin.as_slice()?,
            departure: row_departure.as_slice()?,
            destination: row_destination.as_slice()?,
            flow: row_flow.as_slice()?,
        };
        let prices = passengers::Prices {
            feel: feel.as_slice()?,
            share: share.as_slice()?,
            hope: hope.as_slice()?,
            wait_weight,
            walk_weight,
            transfer_price,
            min_transfer,
            tolerance,
            cutoff,
        };
        let (start, minutes, count) = period;
        let period = passengers::Period {
            start,
            minutes,
            count,
        };
        let loads = py
            .detach(|| {
                in_pool(n_threads, || {
                    self.network.load(rows, prices, period, detailed)
                })
            })?
            .map_err(PyValueError::new_err)?;
        let (from, to, flow) = loads.moves;
        let details = loads.details.map(|details| {
            let arcs = Array2::from_shape_vec((self.network.n_arcs(), count), details.arcs)
                .expect("one value per arc and period");
            (
                details.served.into_pyarray(py),
                details.cost.into_pyarray(py),
                details.boardings.into_pyarray(py),
                arcs.into_pyarray(py),
            )
        });
        Ok((
            loads.riders.into_pyarray(py),
            loads.boarded.into_pyarray(py),
            loads.refused.into_pyarray(py),
            loads.alighted.into_pyarray(py),
            (
                from.into_pyarray(py),
                to.into_pyarray(py),
                flow.into_pyarray(py),
            ),
            details,
        ))
    }

    /// Fit boarding shares to the places available on each leg using the previous loads.
    #[allow(clippy::too_many_arguments)]
    fn fit_shares<'py>(
        &self,
        py: Python<'py>,
        riders: PyReadonlyArray1<'py, f64>,
        boarded: PyReadonlyArray1<'py, f64>,
        refused: PyReadonlyArray1<'py, f64>,
        moves: (
            PyReadonlyArray1<'py, i32>,
            PyReadonlyArray1<'py, i32>,
            PyReadonlyArray1<'py, f64>,
        ),
        alighted: PyReadonlyArray1<'py, f64>,
        room: PyReadonlyArray1<'py, f64>,
        share: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let fit = passengers::Fit {
            riders: riders.as_slice()?,
            boarded: boarded.as_slice()?,
            refused: refused.as_slice()?,
            moves: (
                moves.0.as_slice()?,
                moves.1.as_slice()?,
                moves.2.as_slice()?,
            ),
            alighted: alighted.as_slice()?,
            room: room.as_slice()?,
            share: share.as_slice()?,
        };
        Ok(py
            .detach(|| self.network.fit_shares(fit))
            .map_err(PyValueError::new_err)?
            .into_pyarray(py))
    }
}

impl TimetableGraph {
    fn lower_graph<'a>(&'a self, g: Csr<'a>) -> Csr<'a> {
        Csr {
            data: self
                .lower_weights
                .get_or_init(|| self.timetable.lower_weights(g)),
            ..g
        }
    }

    fn with_scratch<T>(&self, n: usize, f: impl FnOnce(&mut Option<TdScratch>) -> T) -> T {
        let mut sc = self.scratch.lock().unwrap().pop();
        if sc.is_none() {
            sc = Some(TdScratch::new(n));
        }
        let out = f(&mut sc);
        if let Some(sc) = sc {
            self.scratch.lock().unwrap().push(sc);
        }
        out
    }

    /// Lend a [`timetable::ClockWalk`] leaving at `departure` over a pooled buffer to `f`.
    fn with_walk(&self, g: Csr, clock: ClockOptions, f: &mut dyn FnMut(&mut dyn analysis::Walk)) {
        self.with_scratch(g.n(), |sc| {
            let sc = sc.get_or_insert_with(|| TdScratch::new(g.n()));
            f(&mut timetable::ClockWalk {
                g,
                tt: &self.timetable,
                sc,
                clock,
            })
        })
    }
}

fn clock_options(
    departure: f32,
    max_boardings: Option<u32>,
    min_transfer_min: f32,
) -> PyResult<ClockOptions> {
    if !(departure.is_finite() && departure >= 0.0) {
        return Err(PyValueError::new_err(
            "departure must be a finite number of minutes after midnight",
        ));
    }
    if min_transfer_min.is_nan() || min_transfer_min < 0.0 {
        return Err(PyValueError::new_err(
            "min_transfer_min must be non-negative",
        ));
    }
    Ok(ClockOptions {
        departure,
        max_boardings,
        min_transfer_min,
    })
}

fn timetable_compact_py(
    py: Python<'_>,
    (compact, routes): timetable::SearchResult,
) -> PyResult<Bound<'_, PyTuple>> {
    let (nodes, dist, parents, owners) = compact_py(py, compact);
    if let Some((flat, offsets)) = routes {
        (
            nodes,
            dist,
            parents,
            owners,
            (flat.into_pyarray(py), offsets.into_pyarray(py)),
        )
            .into_pyobject(py)
    } else {
        (nodes, dist, parents, owners).into_pyobject(py)
    }
}

#[pymethods]
impl TimetableGraph {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        graph: Py<CsrGraph>,
        edge_u: PyReadonlyArray1<'_, i32>,
        edge_v: PyReadonlyArray1<'_, i32>,
        edge_kind: PyReadonlyArray1<'_, i32>,
        seg_off: PyReadonlyArray1<'_, i64>,
        deps: PyReadonlyArray1<'_, f32>,
        arrs: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<Self> {
        let timetable = Timetable::build(
            graph.get().view(),
            edge_u.as_slice()?,
            edge_v.as_slice()?,
            edge_kind.as_slice()?,
            seg_off.as_slice()?,
            deps.as_slice()?,
            arrs.as_slice()?,
        )
        .map_err(PyValueError::new_err)?;
        Ok(TimetableGraph {
            graph,
            timetable,
            scratch: Mutex::new(Vec::new()),
            lower_weights: OnceLock::new(),
            landmarks: OnceLock::new(),
        })
    }

    /// Number of nodes.
    #[getter]
    fn n_nodes(&self) -> usize {
        self.graph.get().view().n()
    }

    /// Number of timetable segments.
    #[getter]
    fn n_segments(&self) -> usize {
        self.timetable.n_segments()
    }

    /// One clock route, optionally guided by coordinates (A*) or timetable landmarks (ALT).
    #[pyo3(signature = (source, target, cutoff, departure, max_boardings=None, *, min_transfer_min=0.0, coordinates=None, landmarks=0))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn shortest_pair(
        &self,
        py: Python<'_>,
        source: i32,
        target: i32,
        cutoff: f32,
        departure: f32,
        max_boardings: Option<u32>,
        min_transfer_min: f32,
        coordinates: Option<(PyReadonlyArray1<'_, f64>, PyReadonlyArray1<'_, f64>)>,
        landmarks: usize,
    ) -> PyResult<(f32, Vec<i32>)> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        check_nodes(&[source, target], g.n(), "source and target")?;
        let coords = coordinates
            .as_ref()
            .map(|(xs, ys)| -> PyResult<_> {
                let (xs, ys) = (xs.as_slice()?, ys.as_slice()?);
                if xs.len() != g.n()
                    || ys.len() != g.n()
                    || xs.iter().chain(ys).any(|v| !v.is_finite())
                {
                    return Err(PyValueError::new_err(
                        "coordinates must contain finite x and y for every node",
                    ));
                }
                Ok((xs, ys))
            })
            .transpose()?;
        let target_index = target as usize;
        Ok(py.detach(|| {
            let geometric = coords.map(|(xs, ys)| {
                let h = astar::Heuristic::of(self.lower_graph(g), xs, ys);
                move |v: usize| {
                    let length = (xs[v] - xs[target_index]).hypot(ys[v] - ys[target_index]);
                    (h.scale * length - f64::from(h.slack)).max(0.0)
                }
            });
            let alt = (landmarks > 0 && coords.is_none()).then(|| {
                let table = self.landmarks.get_or_init(|| {
                    let lower = self.lower_graph(g);
                    let (ip, ix, data) = csr::transpose(lower);
                    let reverse = Csr {
                        indptr: &ip,
                        indices: &ix,
                        data: &data,
                    };
                    alt::Landmarks::build(lower, Some(reverse), landmarks)
                });
                move |v: usize| table.clock_estimate(v, target_index)
            });
            let options = PairOptions {
                estimate: geometric
                    .as_ref()
                    .map(|h| h as _)
                    .or_else(|| alt.as_ref().map(|h| h as _)),
                ..PairOptions::default()
            };
            self.with_scratch(g.n(), |sc| {
                timetable::shortest_pair(
                    g,
                    &self.timetable,
                    source,
                    target,
                    cutoff,
                    clock,
                    &options,
                    sc.as_mut().unwrap(),
                )
            })
        }))
    }

    #[pyo3(signature = (source, target, k, cutoff, departure, max_boardings=None, n_threads=None, *, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn k_shortest<'py>(
        &self,
        py: Python<'py>,
        source: i32,
        target: i32,
        k: usize,
        cutoff: f32,
        departure: f32,
        max_boardings: Option<u32>,
        n_threads: Option<usize>,
        min_transfer_min: f32,
    ) -> PyResult<PairsPy<'py>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        check_nodes(&[source, target], g.n(), "source and target")?;
        let found = py.detach(|| {
            in_pool(n_threads, || {
                timetable_paths::k_shortest(
                    g,
                    &self.timetable,
                    source,
                    k,
                    cutoff,
                    clock,
                    |spur, options| {
                        self.with_scratch(g.n(), |sc| {
                            timetable::shortest_pair(
                                g,
                                &self.timetable,
                                spur,
                                target,
                                cutoff,
                                clock,
                                options,
                                sc.as_mut().unwrap(),
                            )
                        })
                    },
                )
            })
        })?;
        Ok(ranked_pairs_py(py, found))
    }

    #[pyo3(signature = (source, target, k, penalty, max_overlap, max_cost_ratio, cutoff, departure, max_boardings=None, *, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn alternatives<'py>(
        &self,
        py: Python<'py>,
        source: i32,
        target: i32,
        k: usize,
        penalty: f32,
        max_overlap: f32,
        max_cost_ratio: f32,
        cutoff: f32,
        departure: f32,
        max_boardings: Option<u32>,
        min_transfer_min: f32,
    ) -> PyResult<AlternativesPy<'py>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        check_nodes(&[source, target], g.n(), "source and target")?;
        let found = py.detach(|| {
            self.with_scratch(g.n(), |sc| {
                timetable_paths::alternatives(
                    g,
                    &self.timetable,
                    self.lower_graph(g).data,
                    source,
                    target,
                    k,
                    penalty,
                    max_overlap,
                    max_cost_ratio,
                    cutoff,
                    clock,
                    sc.as_mut().unwrap(),
                )
            })
        });
        Ok(alternatives_py(py, found))
    }

    /// One search from all ``sources`` at once, leaving at ``departure``; costs are minutes after it.
    #[pyo3(signature = (sources, targets, cutoff, store_predecessors, departure, max_boardings=None, *, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn search<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        cutoff: f32,
        store_predecessors: bool,
        departure: f32,
        max_boardings: Option<u32>,
        min_transfer_min: f32,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        let (s, t) = (sources.as_slice()?, targets.as_slice()?);
        check_nodes(s, g.n(), "sources")?;
        check_nodes(t, g.n(), "targets")?;
        let tt = &self.timetable;
        let c = py.detach(|| {
            self.with_scratch(g.n(), |sc| {
                timetable::search(g, tt, s, t, cutoff, clock, store_predecessors, sc)
            })
        });
        timetable_compact_py(py, c)
    }

    /// One search per source, in parallel, all leaving at ``departure``. Source ``i`` looks for
    /// ``targets[target_starts[i]:target_ends[i]]`` (an empty slice: every reachable node).
    #[pyo3(signature = (sources, targets, target_starts, target_ends, cutoff, store_predecessors, departure, max_boardings=None, n_threads=None, *, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn search_many<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        target_starts: PyReadonlyArray1<'py, i64>,
        target_ends: PyReadonlyArray1<'py, i64>,
        cutoff: f32,
        store_predecessors: bool,
        departure: f32,
        max_boardings: Option<u32>,
        n_threads: Option<usize>,
        min_transfer_min: f32,
    ) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        let (s, t) = (sources.as_slice()?, targets.as_slice()?);
        let (starts, ends) = (target_starts.as_slice()?, target_ends.as_slice()?);
        check_nodes(s, g.n(), "sources")?;
        check_nodes(t, g.n(), "targets")?;
        if starts.len() != s.len() || ends.len() != s.len() {
            return Err(PyValueError::new_err(
                "target_starts and target_ends must match sources",
            ));
        }
        if starts
            .iter()
            .zip(ends)
            .any(|(&a, &b)| a < 0 || b < a || b as usize > t.len())
        {
            return Err(PyValueError::new_err("target slice out of range"));
        }
        let tt = &self.timetable;
        let results = py.detach(|| {
            in_pool(n_threads, || {
                (0..s.len())
                    .into_par_iter()
                    .map(|i| {
                        let targets = &t[starts[i] as usize..ends[i] as usize];
                        self.with_scratch(g.n(), |sc| {
                            timetable::search(
                                g,
                                tt,
                                &s[i..i + 1],
                                targets,
                                cutoff,
                                clock,
                                store_predecessors,
                                sc,
                            )
                        })
                    })
                    .collect::<Vec<_>>()
            })
        })?;
        results
            .into_iter()
            .map(|c| timetable_compact_py(py, c))
            .collect()
    }
    /// :meth:`search` for every departure of ``departures`` (kernel clock times), plain clock and no
    /// predecessors: one tuple per departure, the work of later departures reused.
    #[pyo3(signature = (sources, targets, cutoff, departures))]
    fn window_search<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        cutoff: f32,
        departures: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        let g = self.graph.get().view();
        let (s, t, d) = (
            sources.as_slice()?,
            targets.as_slice()?,
            departures.as_slice()?,
        );
        check_nodes(s, g.n(), "sources")?;
        check_nodes(t, g.n(), "targets")?;
        let tt = &self.timetable;
        let found = py.detach(|| {
            self.with_scratch(g.n(), |sc| {
                timetable::window_search(g, tt, s, t, cutoff, d, sc.as_mut().unwrap())
            })
        });
        found
            .into_iter()
            .map(|c| timetable_compact_py(py, (c, None)))
            .collect()
    }

    /// :meth:`search_many` for every departure of ``departures`` (kernel clock times), plain clock and no
    /// predecessors: one list per departure, the work of later departures reused within each source.
    #[pyo3(signature = (sources, targets, target_starts, target_ends, cutoff, departures, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn window_search_many<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        targets: PyReadonlyArray1<'py, i32>,
        target_starts: PyReadonlyArray1<'py, i64>,
        target_ends: PyReadonlyArray1<'py, i64>,
        cutoff: f32,
        departures: PyReadonlyArray1<'py, f32>,
        n_threads: Option<usize>,
    ) -> PyResult<Vec<Vec<Bound<'py, PyTuple>>>> {
        let g = self.graph.get().view();
        let (s, t, d) = (
            sources.as_slice()?,
            targets.as_slice()?,
            departures.as_slice()?,
        );
        let (starts, ends) = (target_starts.as_slice()?, target_ends.as_slice()?);
        check_nodes(s, g.n(), "sources")?;
        check_nodes(t, g.n(), "targets")?;
        if starts.len() != s.len() || ends.len() != s.len() {
            return Err(PyValueError::new_err(
                "target_starts and target_ends must match sources",
            ));
        }
        if starts
            .iter()
            .zip(ends)
            .any(|(&a, &b)| a < 0 || b < a || b as usize > t.len())
        {
            return Err(PyValueError::new_err("target slice out of range"));
        }
        let tt = &self.timetable;
        let per_source = py.detach(|| {
            in_pool(n_threads, || {
                (0..s.len())
                    .into_par_iter()
                    .map(|i| {
                        let targets = &t[starts[i] as usize..ends[i] as usize];
                        self.with_scratch(g.n(), |sc| {
                            timetable::window_search(
                                g,
                                tt,
                                &s[i..i + 1],
                                targets,
                                cutoff,
                                d,
                                sc.as_mut().unwrap(),
                            )
                        })
                    })
                    .collect::<Vec<_>>()
            })
        })?;
        let mut by_departure: Vec<Vec<Bound<'py, PyTuple>>> =
            (0..d.len()).map(|_| Vec::with_capacity(s.len())).collect();
        for found in per_source {
            for (k, c) in found.into_iter().enumerate() {
                by_departure[k].push(timetable_compact_py(py, (c, None))?);
            }
        }
        Ok(by_departure)
    }

    /// :meth:`aggregate` for every departure of ``departures`` (kernel clock times), plain clock: shape
    /// ``(departures, sources, bands, n_cols)``, the work of later departures reused within each source.
    #[pyo3(signature = (sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas, skip_source, departures, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn window_aggregate<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        val_indptr: PyReadonlyArray1<'py, i64>,
        val_cols: PyReadonlyArray1<'py, i32>,
        val_data: PyReadonlyArray1<'py, f32>,
        n_cols: usize,
        cutoffs: PyReadonlyArray1<'py, f32>,
        decay: Vec<String>,
        betas: PyReadonlyArray1<'py, f32>,
        skip_source: bool,
        departures: PyReadonlyArray1<'py, f32>,
        n_threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray4<f64>>> {
        let g = self.graph.get().view();
        let s = sources.as_slice()?;
        check_nodes(s, g.n(), "sources")?;
        let values = analysis::Values {
            indptr: val_indptr.as_slice()?,
            cols: val_cols.as_slice()?,
            data: val_data.as_slice()?,
        };
        values
            .validate(g.n(), n_cols)
            .map_err(PyValueError::new_err)?;
        let (cutoffs, betas, d) = (
            cutoffs.as_slice()?,
            betas.as_slice()?,
            departures.as_slice()?,
        );
        let decays = decays_of(&decay, n_cols)?;
        let bands = bands_of(cutoffs, betas, &decays)?;
        let width = cutoffs.len() * n_cols;
        let block = d.len() * width;
        let mut per_source = vec![0.0f64; s.len() * block];
        if block > 0 {
            let tt = &self.timetable;
            py.detach(|| {
                in_pool(n_threads, || {
                    per_source
                        .par_chunks_mut(block)
                        .zip(s.par_iter())
                        .for_each(|(out, &src)| {
                            self.with_scratch(g.n(), |sc| {
                                timetable::window_gather(
                                    g,
                                    tt,
                                    src,
                                    values,
                                    n_cols,
                                    bands,
                                    skip_source,
                                    d,
                                    sc.as_mut().unwrap(),
                                    out,
                                )
                            })
                        })
                })
            })?;
        }
        // (sources, departures, bands, cols) -> (departures, sources, bands, cols)
        let mut out = vec![0.0f64; per_source.len()];
        for i in 0..s.len() {
            for k in 0..d.len() {
                let from = (i * d.len() + k) * width;
                let to = (k * s.len() + i) * width;
                out[to..to + width].copy_from_slice(&per_source[from..from + width]);
            }
        }
        let arr = Array4::from_shape_vec((d.len(), s.len(), cutoffs.len(), n_cols), out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(arr.into_pyarray(py))
    }

    /// :meth:`CsrGraph.aggregate` along the timetable: every search leaves at ``departure``.
    #[pyo3(signature = (sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas, skip_source, departure, max_boardings=None, n_threads=None, *, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        val_indptr: PyReadonlyArray1<'py, i64>,
        val_cols: PyReadonlyArray1<'py, i32>,
        val_data: PyReadonlyArray1<'py, f32>,
        n_cols: usize,
        cutoffs: PyReadonlyArray1<'py, f32>,
        decay: Vec<String>,
        betas: PyReadonlyArray1<'py, f32>,
        skip_source: bool,
        departure: f32,
        max_boardings: Option<u32>,
        n_threads: Option<usize>,
        min_transfer_min: f32,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        let with_walk = |f: &mut dyn FnMut(&mut dyn analysis::Walk)| self.with_walk(g, clock, f);
        let args = (
            sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas,
        );
        aggregate_py(py, g.n(), args, skip_source, n_threads, &with_walk)
    }

    /// :meth:`CsrGraph.aggregate_scatter` along the timetable: every search leaves at ``departure``.
    #[pyo3(signature = (sources, val_indptr, val_cols, val_data, n_cols, slots, n_slots, cutoffs, decay, betas, departure, max_boardings=None, n_threads=None, *, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn aggregate_scatter<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        val_indptr: PyReadonlyArray1<'py, i64>,
        val_cols: PyReadonlyArray1<'py, i32>,
        val_data: PyReadonlyArray1<'py, f32>,
        n_cols: usize,
        slots: PyReadonlyArray1<'py, i32>,
        n_slots: usize,
        cutoffs: PyReadonlyArray1<'py, f32>,
        decay: Vec<String>,
        betas: PyReadonlyArray1<'py, f32>,
        departure: f32,
        max_boardings: Option<u32>,
        n_threads: Option<usize>,
        min_transfer_min: f32,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        let with_walk = |f: &mut dyn FnMut(&mut dyn analysis::Walk)| self.with_walk(g, clock, f);
        let args = (
            sources, val_indptr, val_cols, val_data, n_cols, cutoffs, decay, betas,
        );
        aggregate_scatter_py(py, g.n(), args, slots, n_slots, n_threads, &with_walk)
    }

    /// :meth:`CsrGraph.betweenness` along the timetable: every source leaves at ``departure`` and the
    /// paths are earliest-arrival routes; equally early ones share their weight unless boardings are limited.
    #[pyo3(signature = (sources, cutoffs, weights, edges, n_threads, departure, max_boardings=None, *, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn betweenness<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        cutoffs: PyReadonlyArray1<'py, f32>,
        weights: Option<PyReadonlyArray1<'py, f32>>,
        edges: bool,
        n_threads: Option<usize>,
        departure: f32,
        max_boardings: Option<u32>,
        min_transfer_min: f32,
    ) -> PyResult<BetweennessPy<'py>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        let s = sources.as_slice()?;
        check_nodes(s, g.n(), "sources")?;
        let cutoffs = cutoffs.as_slice()?;
        check_cutoffs(cutoffs)?;
        let weights = betweenness_weights(&weights, g.n())?;
        let (n, m, bands) = (g.n(), g.indices.len(), cutoffs.len());
        let arcs = if edges { m * bands } else { 0 };
        let tt = &self.timetable;
        let (nodes_out, arcs_out) = py.detach(|| {
            in_pool(n_threads, || {
                let rev = analysis::ReverseArcs::new(g);
                let next = AtomicUsize::new(0);
                let workers = rayon::current_num_threads().min(s.len()).max(1);
                (0..workers)
                    .into_par_iter()
                    .map(|_| {
                        let mut nodes = vec![0.0f64; n * bands];
                        let mut arc_sums = vec![0.0f64; arcs];
                        let mut sc = TdScratch::new(n);
                        let analysis::Brandes { sigma, delta, rank } =
                            &mut analysis::Brandes::new(n);
                        let mut forest = timetable::ClockForest {
                            g,
                            tt,
                            sc: &mut sc,
                            clock,
                            rev: Some(&rev),
                            rank,
                            order: Vec::new(),
                        };
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= s.len() {
                                break;
                            }
                            let edge_acc = if edges { Some(&mut arc_sums[..]) } else { None };
                            analysis::accumulate(
                                &mut forest,
                                sigma,
                                delta,
                                s[i],
                                cutoffs,
                                weights,
                                &mut nodes,
                                edge_acc,
                            );
                        }
                        (nodes, arc_sums)
                    })
                    .reduce_with(|a, b| (add_into(a.0, b.0), add_into(a.1, b.1)))
                    .unwrap_or_else(|| (vec![0.0f64; n * bands], vec![0.0f64; arcs]))
            })
        })?;
        betweenness_out(py, (n, m, bands), nodes_out, arcs_out, edges)
    }

    /// :meth:`CsrGraph.assign_flows` along the timetable: every cluster leaves at ``departure`` and its
    /// trips follow the earliest-arrival forest; costs are minutes after ``departure``.
    #[pyo3(signature = (sources, source_flows, cluster_offsets, node_weights, decay="gaussian", mean=None, std=None, beta=None, cutoff=None, min_flow=0.0, n_threads=None, *, departure, max_boardings=None, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn assign_flows<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        source_flows: PyReadonlyArray1<'py, f64>,
        cluster_offsets: PyReadonlyArray1<'py, i64>,
        node_weights: PyReadonlyArray1<'py, f64>,
        decay: &str,
        mean: Option<f64>,
        std: Option<f64>,
        beta: Option<f64>,
        cutoff: Option<f32>,
        min_flow: f64,
        n_threads: Option<usize>,
        departure: f32,
        max_boardings: Option<u32>,
        min_transfer_min: f32,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        let (s, flows, offsets, w) = (
            sources.as_slice()?,
            source_flows.as_slice()?,
            cluster_offsets.as_slice()?,
            node_weights.as_slice()?,
        );
        let (decay, cutoff) = flow_args(
            g.n(),
            (s, flows, offsets, w),
            decay,
            (mean, std, beta),
            cutoff,
            min_flow,
        )?;
        let (n, tt) = (g.n(), &self.timetable);
        let out = py.detach(|| {
            in_pool(n_threads, || {
                flows::sum_clusters(
                    g.indices.len(),
                    s,
                    flows,
                    offsets,
                    || (TdScratch::new(n), analysis::new_ranks(n), Vec::new()),
                    |(sc, rank, branch), cluster, cluster_flows, out| {
                        let mut forest = timetable::ClockForest {
                            g,
                            tt,
                            sc,
                            clock,
                            rev: None,
                            rank,
                            order: Vec::new(),
                        };
                        flows::cluster_flows(
                            &mut forest,
                            branch,
                            cluster,
                            cluster_flows,
                            w,
                            decay,
                            cutoff,
                            min_flow,
                            usize::MAX,
                            out,
                        );
                    },
                )
            })
        })?;
        Ok(out.into_pyarray(py))
    }

    /// Prepare vehicle legs and walking links for destination-based passenger assignment.
    #[pyo3(signature = (departures, arrivals, next_leg, pattern, origins, destinations, max_walk, n_threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn passengers(
        &self,
        py: Python<'_>,
        departures: PyReadonlyArray1<'_, f32>,
        arrivals: PyReadonlyArray1<'_, f32>,
        next_leg: PyReadonlyArray1<'_, i32>,
        pattern: PyReadonlyArray1<'_, i32>,
        origins: PyReadonlyArray1<'_, i32>,
        destinations: PyReadonlyArray1<'_, i32>,
        max_walk: f32,
        n_threads: Option<usize>,
    ) -> PyResult<Passengers> {
        let schedule = passengers::Schedule {
            departures: departures.as_slice()?,
            arrivals: arrivals.as_slice()?,
            next_leg: next_leg.as_slice()?,
            pattern: pattern.as_slice()?,
            origins: origins.as_slice()?,
            destinations: destinations.as_slice()?,
            max_walk,
        };
        let graph = self.graph.get().view();
        let network = py
            .detach(|| {
                in_pool(n_threads, || {
                    passengers::Network::new(graph, &self.timetable, schedule)
                })
            })?
            .map_err(PyValueError::new_err)?;
        Ok(Passengers { network })
    }

    /// :meth:`CsrGraph.nearest` along the timetable: every search leaves at ``departure``.
    #[pyo3(signature = (sources, counts, k, cutoff, departure, max_boardings=None, n_threads=None, *, min_transfer_min=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn nearest<'py>(
        &self,
        py: Python<'py>,
        sources: PyReadonlyArray1<'py, i32>,
        counts: PyReadonlyArray1<'py, i32>,
        k: i64,
        cutoff: f32,
        departure: f32,
        max_boardings: Option<u32>,
        n_threads: Option<usize>,
        min_transfer_min: f32,
    ) -> PyResult<NearestPy<'py>> {
        let clock = clock_options(departure, max_boardings, min_transfer_min)?;
        let g = self.graph.get().view();
        let with_walk = |f: &mut dyn FnMut(&mut dyn analysis::Walk)| self.with_walk(g, clock, f);
        nearest_py(py, g.n(), sources, counts, k, cutoff, n_threads, &with_walk)
    }
}

#[pymodule(name = "_rust")]
fn iduedu_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CsrGraph>()?;
    m.add_class::<LandmarkTable>()?;
    m.add_class::<ContractionHierarchy>()?;
    m.add_class::<TimetableGraph>()?;
    m.add_class::<Passengers>()?;
    m.add_function(wrap_pyfunction!(reconstruct_paths, m)?)?;
    m.add_function(wrap_pyfunction!(build_csr, m)?)?;
    m.add_function(wrap_pyfunction!(connected_components, m)?)?;
    m.add_function(wrap_pyfunction!(strongly_connected_components, m)?)?;
    m.add_class::<PbfFile>()?;
    m.add_function(wrap_pyfunction!(write_pbf, m)?)?;
    m.add_function(wrap_pyfunction!(merge_oriented_chains, m)?)?;
    m.add_function(wrap_pyfunction!(split_edges, m)?)?;
    m.add_function(wrap_pyfunction!(parse_pt_routes, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
