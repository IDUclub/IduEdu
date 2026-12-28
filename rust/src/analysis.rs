//! Network analysis on top of the Dijkstra searches: sums of values within a travel cost, nearest
//! objects and betweenness.
//!
//! Every kernel works on one source at a time, so the bindings can run sources in parallel. Travel
//! costs are float32 like the graph weights; sums are float64.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::csr::Csr;
use crate::dijkstra::Scratch;

/// A single-source search that hands every settled node and its cost to `visit`, in order of cost, up
/// to the inclusive `cutoff`, and stops when `visit` returns `false`. Static weights
/// ([`StaticWalk`]) and timetable searches leaving at a fixed time share the analysis kernels this way.
pub trait Walk {
    fn walk(&mut self, source: i32, cutoff: f32, visit: &mut dyn FnMut(usize, f32) -> bool);
}

/// [`Walk`] over the static weights of a graph.
pub struct StaticWalk<'a, 'g> {
    pub g: Csr<'g>,
    pub sc: &'a mut Scratch,
}

impl Walk for StaticWalk<'_, '_> {
    fn walk(&mut self, source: i32, cutoff: f32, visit: &mut dyn FnMut(usize, f32) -> bool) {
        self.sc.walk(self.g, source, cutoff, visit);
    }
}

/// How a value counts at travel cost `d` from the source, within a band of cutoff `c`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Decay {
    /// Weight 1.
    Flat = 0,
    /// `1 - d / c` (weight 1 for an infinite cutoff).
    Linear = 1,
    /// `exp(-beta * d)` with the beta of the band.
    Exp = 2,
    /// `1 / d`; values at cost 0 do not count.
    Inverse = 3,
}

impl Decay {
    pub fn parse(name: &str) -> Result<Decay, String> {
        match name {
            "flat" => Ok(Decay::Flat),
            "linear" => Ok(Decay::Linear),
            "exp" => Ok(Decay::Exp),
            "inverse" => Ok(Decay::Inverse),
            other => Err(format!("unknown decay {other:?}")),
        }
    }
}

/// Cost bands of one aggregation: ascending inclusive `cutoffs`, each with its own `beta`, and the decay
/// of every value column.
#[derive(Clone, Copy)]
pub struct Bands<'a> {
    pub cutoffs: &'a [f32],
    pub betas: &'a [f32],
    pub decays: &'a [Decay],
}

impl Bands<'_> {
    fn max(&self) -> f32 {
        self.cutoffs.last().copied().unwrap_or(f32::INFINITY)
    }

    /// Index of the first band that holds cost `d`.
    #[inline]
    fn first(&self, d: f32) -> usize {
        self.cutoffs.partition_point(|&c| c < d)
    }

    /// Weights of cost `d` in `band`, indexed by [`Decay`].
    #[inline]
    fn weights(&self, d: f32, band: usize, with_exp: bool) -> [f64; 4] {
        let (cutoff, d64) = (self.cutoffs[band], f64::from(d));
        let linear = if cutoff.is_finite() && cutoff > 0.0 {
            1.0 - d64 / f64::from(cutoff)
        } else {
            1.0
        };
        let exp = if with_exp {
            (-f64::from(self.betas[band]) * d64).exp()
        } else {
            0.0
        };
        let inverse = if d > 0.0 { 1.0 / d64 } else { 0.0 };
        [1.0, linear, exp, inverse]
    }

    fn uses_exp(&self) -> bool {
        self.decays.contains(&Decay::Exp)
    }
}

/// Sparse rows of values: row `i` holds `(cols[k], data[k])` for `k` in `indptr[i]..indptr[i + 1]`.
#[derive(Clone, Copy)]
pub struct Values<'a> {
    pub indptr: &'a [i64],
    pub cols: &'a [i32],
    pub data: &'a [f32],
}

impl<'a> Values<'a> {
    #[inline]
    fn row(&self, i: usize) -> (&'a [i32], &'a [f32]) {
        let (a, b) = (self.indptr[i] as usize, self.indptr[i + 1] as usize);
        (&self.cols[a..b], &self.data[a..b])
    }

    /// Check the arrays against `rows` rows and `n_cols` columns.
    pub fn validate(&self, rows: usize, n_cols: usize) -> Result<(), String> {
        if self.indptr.len() != rows + 1 || self.indptr.first() != Some(&0) {
            return Err("values indptr must have one entry per row plus one and start at 0".into());
        }
        if self.indptr.windows(2).any(|w| w[1] < w[0])
            || *self.indptr.last().unwrap() as usize != self.cols.len()
            || self.cols.len() != self.data.len()
        {
            return Err("values arrays are inconsistent".into());
        }
        if self.cols.iter().any(|&c| c < 0 || c as usize >= n_cols) {
            return Err("values column out of range".into());
        }
        Ok(())
    }
}

/// Sum the values of the nodes around `source` into `out` (`bands × n_cols`, zeroed by the caller):
/// `out[band][col] = Σ weight(d) · value` over nodes within the band's cutoff. `values` has one row per
/// node. With `skip_source` the values at the source node itself do not count.
#[allow(clippy::too_many_arguments)]
pub fn gather(
    w: &mut dyn Walk,
    source: i32,
    values: Values,
    n_cols: usize,
    bands: Bands,
    skip_source: bool,
    out: &mut [f64],
) {
    let mut visit = gather_visitor(source, values, n_cols, bands, skip_source, out);
    w.walk(source, bands.max(), &mut |node, d| {
        visit(node, d);
        true
    });
}

/// The step of [`gather`] for one node reached at cost `d`, for walks that visit the nodes themselves.
pub fn gather_visitor<'a>(
    source: i32,
    values: Values<'a>,
    n_cols: usize,
    bands: Bands<'a>,
    skip_source: bool,
    out: &'a mut [f64],
) -> impl FnMut(usize, f32) + 'a {
    let n_bands = bands.cutoffs.len();
    let with_exp = bands.uses_exp();
    move |node, d| {
        if skip_source && node == source as usize {
            return;
        }
        let (cols, data) = values.row(node);
        if cols.is_empty() {
            return;
        }
        for band in bands.first(d)..n_bands {
            let w = bands.weights(d, band, with_exp);
            let row = &mut out[band * n_cols..(band + 1) * n_cols];
            for (&c, &v) in cols.iter().zip(data) {
                let c = c as usize;
                row[c] += w[bands.decays[c] as usize] * f64::from(v);
            }
        }
    }
}

/// Buffers of a search from up to `L` sources at once: `L` costs per node.
pub struct BatchScratch<const L: usize> {
    dist: Vec<[f32; L]>,
    /// Smallest cost improved at a node since it was last scanned (infinity: none pending).
    key: Vec<f32>,
    seen: Vec<bool>,
    touched: Vec<u32>,
    heap: BinaryHeap<Reverse<u64>>,
}

impl<const L: usize> BatchScratch<L> {
    pub fn new(n: usize) -> Self {
        BatchScratch {
            dist: vec![[f32::INFINITY; L]; n],
            key: vec![f32::INFINITY; n],
            seen: vec![false; n],
            touched: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    /// Costs from `sources[k]` in lane `k` (up to `L` sources) to the inclusive `cutoff`.
    ///
    /// A label-correcting search: a node is scanned in order of its smallest improved cost and relaxes all
    /// lanes at once, so the work around sources close to each other is shared. A node can be scanned more
    /// than once, when its lanes improve at different times. The final costs are the fixpoint every
    /// Dijkstra search reaches, the same floats.
    fn run(&mut self, g: Csr, sources: &[i32], cutoff: f32) {
        debug_assert!(sources.len() <= L);
        self.heap.clear();
        for (k, &s) in sources.iter().enumerate() {
            let su = s as usize;
            if !self.seen[su] {
                self.seen[su] = true;
                self.touched.push(su as u32);
            }
            self.dist[su][k] = 0.0;
            if self.key[su] != 0.0 {
                self.key[su] = 0.0;
                self.heap.push(Reverse(su as u64));
            }
        }
        while let Some(Reverse(entry)) = self.heap.pop() {
            let u = entry as u32 as usize;
            let d = f32::from_bits((entry >> 32) as u32);
            if self.key[u] != d {
                continue;
            }
            self.key[u] = f32::INFINITY;
            let du = self.dist[u];
            let (cols, weights) = g.row(u);
            for (&v, &w) in cols.iter().zip(weights) {
                let v = v as usize;
                let dv = &mut self.dist[v];
                let mut best = f32::INFINITY;
                for k in 0..L {
                    let c = du[k] + w;
                    let better = c <= cutoff && c < dv[k];
                    dv[k] = if better { c } else { dv[k] };
                    best = if better { best.min(c) } else { best };
                }
                if best < f32::INFINITY {
                    if !self.seen[v] {
                        self.seen[v] = true;
                        self.touched.push(v as u32);
                    }
                    if best < self.key[v] {
                        self.key[v] = best;
                        self.heap
                            .push(Reverse(((best.to_bits() as u64) << 32) | v as u64));
                    }
                }
            }
        }
    }

    fn reset(&mut self) {
        for &v in &self.touched {
            let v = v as usize;
            self.dist[v] = [f32::INFINITY; L];
            self.key[v] = f32::INFINITY;
            self.seen[v] = false;
        }
        self.touched.clear();
    }
}

/// [`gather`] for up to `L` sources from one batched search: `out` holds one `bands × n_cols` block per
/// source. The costs are those of separate searches; the nodes are summed in the order the batch first
/// reached them, so a sum can differ from the per-source one in its last bits.
#[allow(clippy::too_many_arguments)]
pub fn gather_batch<const L: usize>(
    g: Csr,
    sc: &mut BatchScratch<L>,
    sources: &[i32],
    values: Values,
    n_cols: usize,
    bands: Bands,
    skip_source: bool,
    out: &mut [f64],
) {
    let width = bands.cutoffs.len() * n_cols;
    if width == 0 || sources.is_empty() {
        return;
    }
    sc.run(g, sources, bands.max());
    let mut visitors: Vec<_> = out
        .chunks_mut(width)
        .zip(sources)
        .map(|(block, &s)| gather_visitor(s, values, n_cols, bands, skip_source, block))
        .collect();
    for &v in &sc.touched {
        let dv = sc.dist[v as usize];
        for (k, visit) in visitors.iter_mut().enumerate() {
            if dv[k] < f32::INFINITY {
                visit(v as usize, dv[k]);
            }
        }
    }
    sc.reset();
}

/// Spread the values of one source (`cols`, `data`) to the nodes around it:
/// `acc[slot][band][col] += weight(d) · value` for every node with a slot (`slots[node] >= 0`) within
/// the band's cutoff. `acc` is `n_slots × bands × n_cols`.
#[allow(clippy::too_many_arguments)]
pub fn scatter(
    w: &mut dyn Walk,
    source: i32,
    cols: &[i32],
    data: &[f32],
    n_cols: usize,
    slots: &[i32],
    bands: Bands,
    acc: &mut [f64],
) {
    if cols.is_empty() {
        return;
    }
    let n_bands = bands.cutoffs.len();
    let with_exp = bands.uses_exp();
    w.walk(source, bands.max(), &mut |node, d| {
        let slot = slots[node];
        if slot < 0 {
            return true;
        }
        let base = slot as usize * n_bands;
        for band in bands.first(d)..n_bands {
            let w = bands.weights(d, band, with_exp);
            let row = &mut acc[(base + band) * n_cols..(base + band + 1) * n_cols];
            for (&c, &v) in cols.iter().zip(data) {
                let c = c as usize;
                row[c] += w[bands.decays[c] as usize] * f64::from(v);
            }
        }
        true
    });
}

/// The nearest nodes holding objects: walks from `source` and appends `(node, cost)` of every node with
/// `counts[node] > 0` until at least `k` objects are found or `cutoff` is passed.
#[allow(clippy::too_many_arguments)]
pub fn nearest(
    w: &mut dyn Walk,
    source: i32,
    counts: &[i32],
    k: i64,
    cutoff: f32,
    nodes: &mut Vec<i32>,
    costs: &mut Vec<f32>,
) {
    let mut found = 0i64;
    w.walk(source, cutoff, &mut |node, d| {
        let c = counts[node];
        if c > 0 {
            nodes.push(node as i32);
            costs.push(d);
            found += i64::from(c);
        }
        found < k
    });
}

/// Position of the cheapest arc `u -> v` (the first of equally cheap ones, the arc a static search relaxed).
pub(crate) fn cheapest_arc(g: Csr, u: usize, v: usize) -> usize {
    let (cols, weights) = g.row(u);
    let mut best = (usize::MAX, f32::INFINITY);
    for (i, (&c, &w)) in cols.iter().zip(weights).enumerate() {
        if c as usize == v && (best.0 == usize::MAX || w < best.1) {
            best = (i, w);
        }
    }
    g.indptr[u] as usize + best.0
}

/// A search seen as a forest of settled entries in order of cost: the static Dijkstra settles one entry per
/// node, a timetable search one per node or, when boardings are limited, one per label. Betweenness and flow
/// assignment run on this forest, so they serve both kinds of search with one accumulation.
pub trait Forest {
    /// Grow the forest from `sources` up to the inclusive `cutoff`; the sources come first. With `targets`, stop
    /// once all of them are settled.
    fn grow(&mut self, sources: &[i32], targets: &[i32], cutoff: f32);
    /// Number of settled entries.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The entry reported for `node` (`None`: not reached).
    fn entry(&self, node: usize) -> Option<usize>;
    /// Node of an entry.
    fn node(&self, entry: usize) -> usize;
    /// Cost of an entry from the sources; non-decreasing along the entries.
    fn cost(&self, entry: usize) -> f32;
    /// Whether the entry is the one reported for its node, where the paths to the node end.
    fn ends(&self, entry: usize) -> bool;
    /// Parent entry on the search tree (`None` for a source).
    fn parent(&self, entry: usize) -> Option<usize>;
    /// Position of the arc from the parent entry to this one.
    fn arc(&self, entry: usize) -> usize;
    /// Every earlier entry whose arc reaches this one at its cost, with that arc: the predecessors of
    /// Brandes' accumulation, so that equally short paths share their weight.
    fn preds(&self, entry: usize, f: impl FnMut(usize, usize));
    /// Reset the buffers for the next search.
    fn clear(&mut self);
}

pub(crate) const UNRANKED: u32 = u32::MAX;

/// Ranks of a graph's nodes in a settle order, all unsettled.
pub fn new_ranks(n: usize) -> Vec<u32> {
    vec![UNRANKED; n]
}

/// [`Forest`] of the static Dijkstra: `tree` keeps parents for flows (multi-source), `rev` lists the
/// incoming arcs for the predecessors of betweenness.
pub struct StaticForest<'a, 'g> {
    pub g: Csr<'g>,
    pub rev: Option<&'a ReverseArcs>,
    pub sc: &'a mut Scratch,
    pub rank: &'a mut [u32],
    pub tree: bool,
}

impl Forest for StaticForest<'_, '_> {
    fn grow(&mut self, sources: &[i32], targets: &[i32], cutoff: f32) {
        if self.tree {
            self.sc.run_tree(self.g, sources, targets, cutoff);
        } else {
            self.sc.run_single(self.g, sources[0], cutoff);
        }
        for (i, &v) in self.sc.settled_order().iter().enumerate() {
            self.rank[v as usize] = i as u32;
        }
    }

    fn len(&self) -> usize {
        self.sc.settled_order().len()
    }

    #[inline]
    fn entry(&self, node: usize) -> Option<usize> {
        let rank = self.rank[node];
        (rank != UNRANKED).then_some(rank as usize)
    }

    #[inline]
    fn node(&self, entry: usize) -> usize {
        self.sc.settled_order()[entry] as usize
    }

    #[inline]
    fn cost(&self, entry: usize) -> f32 {
        self.sc.cost(self.node(entry))
    }

    #[inline]
    fn ends(&self, _entry: usize) -> bool {
        true
    }

    #[inline]
    fn parent(&self, entry: usize) -> Option<usize> {
        let p = self.sc.parent(self.node(entry));
        (p >= 0).then(|| self.rank[p as usize] as usize)
    }

    fn arc(&self, entry: usize) -> usize {
        let v = self.node(entry);
        cheapest_arc(self.g, self.sc.parent(v) as usize, v)
    }

    #[inline]
    fn preds(&self, entry: usize, mut f: impl FnMut(usize, usize)) {
        let rev = self.rev.expect("predecessors need the incoming arcs");
        let w = self.node(entry);
        let (rank_w, cost_w) = (self.rank[w], self.sc.cost(w));
        for k in rev.indptr[w]..rev.indptr[w + 1] {
            let v = rev.tail[k] as usize;
            let arc = rev.arc[k] as usize;
            if self.rank[v] < rank_w && self.sc.cost(v) + self.g.data[arc] == cost_w {
                f(self.rank[v] as usize, arc);
            }
        }
    }

    fn clear(&mut self) {
        for &v in self.sc.settled_order() {
            self.rank[v as usize] = UNRANKED;
        }
        self.sc.clear();
    }
}

/// Incoming arcs of every node: `(indptr, tail, arc)` where `arc` is the position of the arc in `g`.
pub struct ReverseArcs {
    pub(crate) indptr: Vec<usize>,
    pub(crate) tail: Vec<u32>,
    pub(crate) arc: Vec<u32>,
}

impl ReverseArcs {
    pub fn new(g: Csr) -> ReverseArcs {
        let n = g.n();
        let mut indptr = vec![0usize; n + 1];
        for &v in g.indices {
            indptr[v as usize + 1] += 1;
        }
        for i in 0..n {
            indptr[i + 1] += indptr[i];
        }
        let mut next = indptr.clone();
        let mut tail = vec![0u32; g.indices.len()];
        let mut arc = vec![0u32; g.indices.len()];
        for u in 0..n {
            let start = g.indptr[u] as usize;
            let end = g.indptr[u + 1] as usize;
            for (a, &v) in (start..end).zip(&g.indices[start..end]) {
                let v = v as usize;
                tail[next[v]] = u as u32;
                arc[next[v]] = a as u32;
                next[v] += 1;
            }
        }
        ReverseArcs { indptr, tail, arc }
    }
}

/// Per-worker buffers of the betweenness kernel: path counts and dependencies per entry, node ranks.
pub struct Brandes {
    pub(crate) sigma: Vec<f64>,
    pub(crate) delta: Vec<f64>,
    pub(crate) rank: Vec<u32>,
}

impl Brandes {
    pub fn new(n: usize) -> Brandes {
        Brandes {
            sigma: Vec::new(),
            delta: Vec::new(),
            rank: new_ranks(n),
        }
    }
}

/// Add the shortest paths that start at `source` to the betweenness sums (Brandes' dependency
/// accumulation), once per cutoff band: only paths no longer than the cutoff count.
///
/// `node_acc` is `n × bands`, `edge_acc` (optional) `arcs × bands`, indexed by the arc positions of `g`.
/// Paths between `s` and `t` weigh `weights[s] · weights[t]` (1 without weights). End points are not on
/// their own paths. Equal-cost paths share their weight.
#[allow(clippy::too_many_arguments)]
pub fn betweenness(
    g: Csr,
    rev: &ReverseArcs,
    sc: &mut Scratch,
    work: &mut Brandes,
    source: i32,
    cutoffs: &[f32],
    weights: Option<&[f32]>,
    node_acc: &mut [f64],
    edge_acc: Option<&mut [f64]>,
) {
    let Brandes { sigma, delta, rank } = work;
    let mut forest = StaticForest {
        g,
        rev: Some(rev),
        sc,
        rank,
        tree: false,
    };
    accumulate(
        &mut forest,
        sigma,
        delta,
        source,
        cutoffs,
        weights,
        node_acc,
        edge_acc,
    );
}

/// [`betweenness`] on any [`Forest`] grown from `source`; `sigma` and `delta` are per-entry buffers.
#[allow(clippy::too_many_arguments)]
pub fn accumulate<F: Forest>(
    f: &mut F,
    sigma: &mut Vec<f64>,
    delta: &mut Vec<f64>,
    source: i32,
    cutoffs: &[f32],
    weights: Option<&[f32]>,
    node_acc: &mut [f64],
    mut edge_acc: Option<&mut [f64]>,
) {
    let n_bands = cutoffs.len();
    let source_weight = weights.map_or(1.0, |w| f64::from(w[source as usize]));
    if source_weight == 0.0 {
        return;
    }
    f.grow(
        &[source],
        &[],
        cutoffs.last().copied().unwrap_or(f32::INFINITY),
    );
    let len = f.len();
    sigma.clear();
    sigma.resize(len, 0.0);
    delta.clear();
    delta.resize(len, 0.0);
    // Number of shortest paths from the source, in settling order.
    if len > 0 {
        sigma[0] = 1.0;
    }
    for e in 1..len {
        let mut paths = 0.0;
        f.preds(e, |p, _| paths += sigma[p]);
        sigma[e] = paths;
    }

    for (band, &cutoff) in cutoffs.iter().enumerate() {
        let reach = first_beyond(len, |e| f.cost(e) > cutoff);
        delta[..reach].fill(0.0);
        for e in (1..reach).rev() {
            let w = f.node(e);
            let target_weight = if f.ends(e) {
                weights.map_or(1.0, |x| f64::from(x[w]))
            } else {
                0.0
            };
            let delta_w = delta[e];
            let share = (target_weight + delta_w) / sigma[e];
            f.preds(e, |p, arc| {
                let through = sigma[p] * share;
                delta[p] += through;
                if let Some(edges) = edge_acc.as_deref_mut() {
                    edges[arc * n_bands + band] += source_weight * through;
                }
            });
            node_acc[w * n_bands + band] += source_weight * delta_w;
        }
    }
    f.clear();
}

/// The first position of a non-decreasing order that is `beyond` (`len` when none is).
fn first_beyond(len: usize, beyond: impl Fn(usize) -> bool) -> usize {
    let (mut lo, mut hi) = (0usize, len);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if beyond(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{build, Reduce};

    #[test]
    fn batched_gather_matches_separate_searches() {
        // A directed 12 x 12 grid with uneven weights and some impassable arcs.
        let side = 12i64;
        let mut edges = Vec::new();
        for i in 0..side * side {
            let (r, c) = (i / side, i % side);
            for (j, ok) in [(i + 1, c + 1 < side), (i + side, r + 1 < side)] {
                if ok {
                    let w = ((i * 7 + j * 13) % 9) as f32 * 0.37 + 0.1;
                    edges.push((i, j, w));
                    edges.push((
                        j,
                        i,
                        if (i + j) % 11 == 0 {
                            f32::INFINITY
                        } else {
                            w * 1.3
                        },
                    ));
                }
            }
        }
        let n = (side * side) as usize;
        let (ip, ix, d) = graph(n, &edges, false);
        let g = Csr {
            indptr: &ip,
            indices: &ix,
            data: &d,
        };
        let indptr: Vec<i64> = (0..=n as i64).collect();
        let cols = vec![0i32; n];
        let data: Vec<f32> = (0..n).map(|i| (i % 5) as f32 + 1.0).collect();
        let values = Values {
            indptr: &indptr,
            cols: &cols,
            data: &data,
        };
        let sources: Vec<i32> = vec![0, 1, 13, 14, 77, 140, 5, 5, 60];
        for cutoffs in [vec![2.0f32, 4.5], vec![f32::INFINITY]] {
            let betas = vec![0.3f32; cutoffs.len()];
            for decay in [Decay::Flat, Decay::Linear, Decay::Exp, Decay::Inverse] {
                let decays = [decay];
                let bands = Bands {
                    cutoffs: &cutoffs,
                    betas: &betas,
                    decays: &decays,
                };
                let width = cutoffs.len();
                let mut sc = Scratch::new(n);
                let mut expected = vec![0.0f64; sources.len() * width];
                for (k, &s) in sources.iter().enumerate() {
                    let mut w = StaticWalk { g, sc: &mut sc };
                    gather(
                        &mut w,
                        s,
                        values,
                        1,
                        bands,
                        true,
                        &mut expected[k * width..(k + 1) * width],
                    );
                }
                let mut batch = BatchScratch::<4>::new(n);
                let mut got = vec![0.0f64; sources.len() * width];
                for (chunk, out) in sources.chunks(4).zip(got.chunks_mut(4 * width)) {
                    gather_batch(g, &mut batch, chunk, values, 1, bands, true, out);
                }
                for (a, b) in got.iter().zip(&expected) {
                    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} vs {b}");
                }
            }
        }
    }

    fn graph(
        n: usize,
        edges: &[(i64, i64, f32)],
        undirected: bool,
    ) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for &(u, v, w) in edges {
            rows.push(u);
            cols.push(v);
            data.push(w);
            if undirected {
                rows.push(v);
                cols.push(u);
                data.push(w);
            }
        }
        build(n, &rows, &cols, &data, Reduce::Min)
    }

    #[test]
    fn gather_and_scatter_agree() {
        // Path 0 - 1 - 2 - 3 with unit weights; a value of 10 at node 0 and 1 at node 3.
        let (indptr, indices, data) = graph(4, &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], true);
        let g = Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        let mut sc = Scratch::new(4);
        let values = Values {
            indptr: &[0, 1, 1, 1, 2],
            cols: &[0, 0],
            data: &[10.0, 1.0],
        };
        values.validate(4, 1).unwrap();
        let bands = Bands {
            cutoffs: &[1.0, 3.0],
            betas: &[0.0, 0.0],
            decays: &[Decay::Flat],
        };
        let mut out = vec![0.0; 2];
        gather(
            &mut StaticWalk { g, sc: &mut sc },
            1,
            values,
            1,
            bands,
            false,
            &mut out,
        );
        assert_eq!(out, vec![10.0, 11.0]);

        let linear = Bands {
            decays: &[Decay::Linear],
            ..bands
        };
        let mut out = vec![0.0; 2];
        gather(
            &mut StaticWalk { g, sc: &mut sc },
            1,
            values,
            1,
            linear,
            false,
            &mut out,
        );
        assert!(
            (out[0] - 0.0).abs() < 1e-12
                && (out[1] - (10.0 * (1.0 - 1.0 / 3.0) + 1.0 / 3.0)).abs() < 1e-12
        );

        // The same sums by spreading each value from its own node.
        let slots = [-1, 0, -1, -1];
        let mut acc = vec![0.0; 2];
        scatter(
            &mut StaticWalk { g, sc: &mut sc },
            0,
            &[0],
            &[10.0],
            1,
            &slots,
            bands,
            &mut acc,
        );
        scatter(
            &mut StaticWalk { g, sc: &mut sc },
            3,
            &[0],
            &[1.0],
            1,
            &slots,
            bands,
            &mut acc,
        );
        assert_eq!(acc, vec![10.0, 11.0]);

        let mut skipped = vec![0.0; 2];
        gather(
            &mut StaticWalk { g, sc: &mut sc },
            0,
            values,
            1,
            bands,
            true,
            &mut skipped,
        );
        assert_eq!(skipped, vec![0.0, 1.0]);
    }

    #[test]
    fn nearest_stops_after_k_objects() {
        let (indptr, indices, data) = graph(4, &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], true);
        let g = Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        let mut sc = Scratch::new(4);
        let (mut nodes, mut costs) = (Vec::new(), Vec::new());
        nearest(
            &mut StaticWalk { g, sc: &mut sc },
            0,
            &[0, 2, 1, 5],
            3,
            f32::INFINITY,
            &mut nodes,
            &mut costs,
        );
        assert_eq!((nodes.clone(), costs.clone()), (vec![1, 2], vec![1.0, 2.0]));
        nodes.clear();
        costs.clear();
        nearest(
            &mut StaticWalk { g, sc: &mut sc },
            0,
            &[0, 2, 1, 5],
            9,
            2.5,
            &mut nodes,
            &mut costs,
        );
        assert_eq!(nodes, vec![1, 2]);
    }

    fn all_betweenness(
        n: usize,
        edges: &[(i64, i64, f32)],
        undirected: bool,
        cutoffs: &[f32],
    ) -> (Vec<f64>, Vec<f64>) {
        let (indptr, indices, data) = graph(n, edges, undirected);
        let g = Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        let rev = ReverseArcs::new(g);
        let mut sc = Scratch::new(n);
        let mut work = Brandes::new(n);
        let mut nodes = vec![0.0; n * cutoffs.len()];
        let mut arcs = vec![0.0; indices.len() * cutoffs.len()];
        for s in 0..n {
            betweenness(
                g,
                &rev,
                &mut sc,
                &mut work,
                s as i32,
                cutoffs,
                None,
                &mut nodes,
                Some(&mut arcs),
            );
        }
        (nodes, arcs)
    }

    #[test]
    fn betweenness_of_a_path_and_a_square() {
        // Path 0 - 1 - 2 - 3: ordered pairs through node 1 are (0,2), (0,3), (2,0), (3,0).
        let path = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)];
        let (nodes, arcs) = all_betweenness(4, &path, true, &[f32::INFINITY]);
        assert_eq!(nodes, vec![0.0, 4.0, 4.0, 0.0]);
        // Arc 0 -> 1 carries the paths from 0 to 1, 2 and 3.
        assert_eq!(arcs[0], 3.0);
        // With a cutoff of 2 only the pairs two steps apart remain.
        let (nodes, _) = all_betweenness(4, &path, true, &[1.0, 2.0]);
        assert_eq!(nodes, vec![0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 0.0]);

        // Square 0 - 1 - 2 - 3 - 0: opposite corners are joined by two equal paths, half a path each way.
        let square = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)];
        let (nodes, _) = all_betweenness(4, &square, true, &[f32::INFINITY]);
        assert_eq!(nodes, vec![1.0; 4]);

        // A one-way path has paths in one direction only.
        let (nodes, _) = all_betweenness(3, &[(0, 1, 1.0), (1, 2, 1.0)], false, &[f32::INFINITY]);
        assert_eq!(nodes, vec![0.0, 1.0, 0.0]);
    }
}
