//! Contraction hierarchy (CH) of a [`Csr`] graph and many-to-many cost tables on it.
//!
//! Preprocessing contracts the nodes one by one, least important first (edge difference plus the number
//! of contracted neighbours, updated lazily). Contracting `v` adds a shortcut `u -> w` for every pair of
//! remaining neighbours `u -> v -> w` unless a witness search from `u` that avoids `v` finds a route to
//! `w` that is no more expensive. The witness search is limited in settled nodes, so it may add a shortcut
//! that is not needed, never miss one that is: costs stay exact.
//!
//! Every arc ends up either *upward* (to a node contracted later) or *downward*; a shortest route always
//! has a form that goes up from the source and down to the target. The many-to-many query of Knopp et al.
//! (2007) runs one upward search back from every target, files the settled `(node, cost)` pairs into
//! buckets, then runs one upward search from every source and joins it with the buckets of the nodes it
//! settles. Both searches stall nodes that a higher node reaches more cheaply ("stall on demand") and
//! stop at the inclusive cutoff, which is valid because the cost of an upward part never exceeds the cost
//! of the whole route.
//!
//! Costs are float32 sums like those of [`crate::dijkstra`], added in another order (a shortcut sums its
//! arcs first), so they agree with Dijkstra up to float32 rounding.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::csr::Csr;

/// Settled-node limit of one witness search during contraction.
const WITNESS_LIMIT: usize = 500;
/// Settled-node limit of the witness searches that only estimate a priority.
const ESTIMATE_LIMIT: usize = 100;

/// Arcs of one direction as CSR arrays indexed by node.
#[derive(Default, Clone, Debug)]
struct Arcs {
    ptr: Vec<usize>,
    to: Vec<u32>,
    w: Vec<f32>,
}

impl Arcs {
    fn from_lists(lists: Vec<Vec<(u32, f32)>>) -> Arcs {
        let mut arcs = Arcs {
            ptr: Vec::with_capacity(lists.len() + 1),
            to: Vec::new(),
            w: Vec::new(),
        };
        arcs.ptr.push(0);
        for list in lists {
            for (v, w) in list {
                arcs.to.push(v);
                arcs.w.push(w);
            }
            arcs.ptr.push(arcs.to.len());
        }
        arcs
    }

    #[inline]
    fn row(&self, u: usize) -> (&[u32], &[f32]) {
        let (a, b) = (self.ptr[u], self.ptr[u + 1]);
        (&self.to[a..b], &self.w[a..b])
    }

    fn nbytes(&self) -> usize {
        self.ptr.len() * 8 + self.to.len() * 8
    }
}

/// A contraction hierarchy: the contraction rank of every node, the upward arcs out of every node
/// (forward searches) and the upward arcs into every node, read backwards (backward searches).
#[derive(Debug)]
pub struct Ch {
    rank: Vec<u32>,
    up: Arcs,
    down: Arcs,
    shortcuts: usize,
    /// Search buffers kept between queries, one per worker in use.
    pool: Mutex<Vec<UpScratch>>,
}

/// Graph being contracted: out- and in-lists of the nodes not yet contracted.
struct Dynamic {
    out: Vec<Vec<(u32, f32)>>,
    inn: Vec<Vec<(u32, f32)>>,
}

/// Keep the cheaper of an existing arc and a new one in `list`. Returns whether the list changed.
fn put_min(list: &mut Vec<(u32, f32)>, v: u32, w: f32) -> bool {
    match list.iter_mut().find(|(x, _)| *x == v) {
        Some(slot) if w < slot.1 => {
            slot.1 = w;
            true
        }
        Some(_) => false,
        None => {
            list.push((v, w));
            true
        }
    }
}

impl Dynamic {
    fn new(g: Csr) -> Dynamic {
        let n = g.n();
        let mut out = vec![Vec::new(); n];
        let mut inn = vec![Vec::new(); n];
        for (u, list) in out.iter_mut().enumerate() {
            let (cols, weights) = g.row(u);
            for (&v, &w) in cols.iter().zip(weights) {
                if v as usize != u && w.is_finite() {
                    put_min(list, v as u32, w);
                }
            }
        }
        for (u, list) in out.iter().enumerate() {
            for &(v, w) in list {
                inn[v as usize].push((u as u32, w));
            }
        }
        Dynamic { out, inn }
    }
}

/// Buffers of the bounded searches that look for witnesses.
struct Witness {
    dist: Vec<f32>,
    touched: Vec<u32>,
    heap: BinaryHeap<Reverse<u64>>,
}

#[inline]
fn key(d: f32, v: u32) -> u64 {
    ((d.to_bits() as u64) << 32) | v as u64
}

#[inline]
fn unkey(k: u64) -> (f32, usize) {
    (f32::from_bits((k >> 32) as u32), (k as u32) as usize)
}

impl Witness {
    fn new(n: usize) -> Witness {
        Witness {
            dist: vec![f32::INFINITY; n],
            touched: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    /// Bounded search from `source` that never enters `skip`; tentative costs stay readable through
    /// `dist` (each is the cost of a real route) until the next run.
    fn run(&mut self, g: &Dynamic, source: u32, skip: u32, max_cost: f32, limit: usize) {
        for &v in &self.touched {
            self.dist[v as usize] = f32::INFINITY;
        }
        self.touched.clear();
        self.heap.clear();
        self.dist[source as usize] = 0.0;
        self.touched.push(source);
        self.heap.push(Reverse(key(0.0, source)));
        let mut settled = 0usize;
        while let Some(Reverse(k)) = self.heap.pop() {
            let (d, u) = unkey(k);
            if d > self.dist[u] {
                continue;
            }
            if d > max_cost {
                break;
            }
            settled += 1;
            if settled > limit {
                break;
            }
            for &(v, w) in &g.out[u] {
                if v == skip {
                    continue;
                }
                let nd = d + w;
                let slot = &mut self.dist[v as usize];
                if nd < *slot {
                    if *slot == f32::INFINITY {
                        self.touched.push(v);
                    }
                    *slot = nd;
                    self.heap.push(Reverse(key(nd, v)));
                }
            }
        }
    }
}

/// Shortcuts that contracting `v` needs, appended to `out` as `(from, to, cost)`.
fn shortcuts_of(
    g: &Dynamic,
    v: u32,
    wit: &mut Witness,
    limit: usize,
    out: &mut Vec<(u32, u32, f32)>,
) {
    let outs = &g.out[v as usize];
    if outs.is_empty() {
        return;
    }
    for &(u, wu) in &g.inn[v as usize] {
        let max_out = outs
            .iter()
            .filter(|&&(w, _)| w != u)
            .map(|&(_, ww)| ww)
            .fold(f32::NEG_INFINITY, f32::max);
        if max_out == f32::NEG_INFINITY {
            continue;
        }
        wit.run(g, u, v, wu + max_out, limit);
        for &(w, ww) in outs {
            if w == u {
                continue;
            }
            let cost = wu + ww;
            if wit.dist[w as usize] > cost {
                out.push((u, w, cost));
            }
        }
    }
}

/// Contraction priority of `v`: twice the edge difference (shortcuts added minus arcs removed) plus the
/// number of neighbours already contracted, which spreads the contraction over the graph.
fn priority(
    dynamic: &Dynamic,
    v: u32,
    deleted: &[i32],
    wit: &mut Witness,
    found: &mut Vec<(u32, u32, f32)>,
) -> i64 {
    found.clear();
    shortcuts_of(dynamic, v, wit, ESTIMATE_LIMIT, found);
    let degree = dynamic.out[v as usize].len() + dynamic.inn[v as usize].len();
    2 * (found.len() as i64 - degree as i64) + deleted[v as usize] as i64
}

impl Ch {
    /// Contract every node of `g` (arcs of non-finite cost and loops are dropped).
    pub fn build(g: Csr) -> Ch {
        let n = g.n();
        let mut dynamic = Dynamic::new(g);
        let mut wit = Witness::new(n);
        let mut deleted = vec![0i32; n];
        let mut contracted = vec![false; n];
        let mut rank = vec![0u32; n];
        let mut up_lists: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
        let mut down_lists: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
        let mut found = Vec::new();

        // First priorities in parallel: the graph is not changed yet.
        let chunk = n.div_ceil(rayon::current_num_threads() * 8).max(1);
        let first: Vec<i64> = (0..n)
            .collect::<Vec<_>>()
            .par_chunks(chunk)
            .flat_map_iter(|vs| {
                let (mut wit, mut found) = (Witness::new(n), Vec::new());
                vs.iter()
                    .map(|&v| priority(&dynamic, v as u32, &deleted, &mut wit, &mut found))
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut queue: BinaryHeap<Reverse<(i64, u32)>> = first
            .into_iter()
            .enumerate()
            .map(|(v, p)| Reverse((p, v as u32)))
            .collect();
        let mut next_rank = 0u32;
        let mut shortcuts = Vec::new();
        let mut total_shortcuts = 0usize;
        while let Some(Reverse((p, v))) = queue.pop() {
            if contracted[v as usize] {
                continue;
            }
            // Lazy update: contract only if the fresh priority is still the smallest.
            let fresh = priority(&dynamic, v, &deleted, &mut wit, &mut found);
            if fresh > p {
                if let Some(&Reverse((top, _))) = queue.peek() {
                    if fresh > top {
                        queue.push(Reverse((fresh, v)));
                        continue;
                    }
                }
            }
            shortcuts.clear();
            shortcuts_of(&dynamic, v, &mut wit, WITNESS_LIMIT, &mut shortcuts);
            let vu = v as usize;
            rank[vu] = next_rank;
            next_rank += 1;
            contracted[vu] = true;
            let outs = std::mem::take(&mut dynamic.out[vu]);
            let inns = std::mem::take(&mut dynamic.inn[vu]);
            for &(w, _) in &outs {
                dynamic.inn[w as usize].retain(|&(x, _)| x != v);
                deleted[w as usize] += 1;
            }
            for &(u, _) in &inns {
                dynamic.out[u as usize].retain(|&(x, _)| x != v);
                deleted[u as usize] += 1;
            }
            up_lists[vu] = outs;
            down_lists[vu] = inns;
            for &(u, w, cost) in &shortcuts {
                if put_min(&mut dynamic.out[u as usize], w, cost) {
                    put_min(&mut dynamic.inn[w as usize], u, cost);
                    total_shortcuts += 1;
                }
            }
        }
        Ch {
            rank,
            up: Arcs::from_lists(up_lists),
            down: Arcs::from_lists(down_lists),
            shortcuts: total_shortcuts,
            pool: Mutex::new(Vec::new()),
        }
    }

    pub fn n(&self) -> usize {
        self.rank.len()
    }

    /// Run `f` with search buffers taken from the pool (new ones when the pool is empty).
    fn with_scratch<T>(&self, f: impl FnOnce(&mut UpScratch) -> T) -> T {
        let taken = self.pool.lock().unwrap().pop();
        let mut sc = taken.unwrap_or_else(|| UpScratch::new(self.n()));
        let out = f(&mut sc);
        self.pool.lock().unwrap().push(sc);
        out
    }

    /// Shortcuts added during contraction.
    pub fn shortcuts(&self) -> usize {
        self.shortcuts
    }

    /// Upward plus downward arcs (each original arc counted once, shortcuts included).
    pub fn arcs(&self) -> usize {
        self.up.to.len() + self.down.to.len()
    }

    pub fn nbytes(&self) -> usize {
        self.rank.len() * 4 + self.up.nbytes() + self.down.nbytes()
    }

    /// Contraction rank of every node (0: contracted first).
    pub fn ranks(&self) -> &[u32] {
        &self.rank
    }

    /// Upward search from `start` (forward, or backward with `backward`) to the inclusive `cutoff`:
    /// the settled nodes that were not stalled, with their costs.
    pub fn upward(
        &self,
        start: i32,
        backward: bool,
        cutoff: f32,
        sc: &mut UpScratch,
        space: &mut Vec<(u32, f32)>,
    ) {
        let (search, stall) = if backward {
            (&self.down, &self.up)
        } else {
            (&self.up, &self.down)
        };
        space.clear();
        sc.heap.clear();
        let s = start as usize;
        sc.dist[s] = 0.0;
        sc.touched.push(s as u32);
        sc.heap.push(Reverse(key(0.0, s as u32)));
        while let Some(Reverse(k)) = sc.heap.pop() {
            let (d, u) = unkey(k);
            if d > sc.dist[u] || sc.done[u] {
                continue;
            }
            sc.done[u] = true;
            // Stall on demand: a higher node that reaches `u` more cheaply proves `d` is not its cost.
            let (cols, weights) = stall.row(u);
            if cols
                .iter()
                .zip(weights)
                .any(|(&x, &w)| sc.dist[x as usize] + w < d)
            {
                continue;
            }
            space.push((u as u32, d));
            let (cols, weights) = search.row(u);
            for (&v, &w) in cols.iter().zip(weights) {
                let nd = d + w;
                if nd > cutoff {
                    continue;
                }
                let slot = &mut sc.dist[v as usize];
                if nd < *slot {
                    if *slot == f32::INFINITY {
                        sc.touched.push(v);
                    }
                    *slot = nd;
                    sc.heap.push(Reverse(key(nd, v)));
                }
            }
        }
        for &v in &sc.touched {
            sc.dist[v as usize] = f32::INFINITY;
            sc.done[v as usize] = false;
        }
        sc.touched.clear();
    }

    /// Costs from every source to every target, row by row into `out` (`len(sources) * len(targets)`,
    /// infinity where a target is not reached within the inclusive `cutoff`). Runs on the current rayon
    /// pool.
    pub fn many_to_many(&self, sources: &[i32], targets: &[i32], cutoff: f32, out: &mut [f32]) {
        let (n, m) = (self.n(), targets.len());
        out.fill(f32::INFINITY);
        if m == 0 || sources.is_empty() {
            return;
        }
        let spaces: Vec<Vec<(u32, f32)>> = targets
            .par_iter()
            .map(|&t| {
                let mut space = Vec::new();
                self.with_scratch(|sc| self.upward(t, true, cutoff, sc, &mut space));
                space
            })
            .collect();
        // Buckets: for every node, the targets whose backward search settled it and the cost to them.
        let mut ptr = vec![0usize; n + 1];
        for space in &spaces {
            for &(v, _) in space {
                ptr[v as usize + 1] += 1;
            }
        }
        for i in 0..n {
            ptr[i + 1] += ptr[i];
        }
        let mut fill = ptr.clone();
        let mut bucket = vec![(0u32, 0f32); ptr[n]];
        for (j, space) in spaces.iter().enumerate() {
            for &(v, d) in space {
                let slot = &mut fill[v as usize];
                bucket[*slot] = (j as u32, d);
                *slot += 1;
            }
        }
        drop(spaces);
        out.par_chunks_mut(m).zip(sources.par_iter()).for_each_init(
            Vec::new,
            |space, (row, &s)| {
                self.with_scratch(|sc| self.upward(s, false, cutoff, sc, space));
                for &(v, d) in space.iter() {
                    let v = v as usize;
                    for &(j, dt) in &bucket[ptr[v]..ptr[v + 1]] {
                        let cost = d + dt;
                        let slot = &mut row[j as usize];
                        if cost < *slot {
                            *slot = cost;
                        }
                    }
                }
                for slot in row.iter_mut() {
                    if *slot > cutoff {
                        *slot = f32::INFINITY;
                    }
                }
            },
        );
    }
}

/// Buffers of one upward search, reset through the touched nodes.
#[derive(Debug)]
pub struct UpScratch {
    dist: Vec<f32>,
    done: Vec<bool>,
    touched: Vec<u32>,
    heap: BinaryHeap<Reverse<u64>>,
}

impl UpScratch {
    pub fn new(n: usize) -> UpScratch {
        UpScratch {
            dist: vec![f32::INFINITY; n],
            done: vec![false; n],
            touched: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dijkstra::{search_into_row, Scratch};

    /// Deterministic pseudo-random numbers (xorshift).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// A directed grid with random weights, some one-way streets, zero-cost arcs and a few long jumps.
    fn graph(w: usize, seed: u64) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
        let mut rng = Rng(seed);
        let n = w * w;
        let mut rows: Vec<Vec<(i32, f32)>> = vec![Vec::new(); n];
        let mut add = |rng: &mut Rng, a: usize, b: usize| {
            let cost = if rng.next() % 10 == 0 {
                0.0
            } else {
                (rng.next() % 1000) as f32 / 37.0
            };
            rows[a].push((b as i32, cost));
            if rng.next() % 5 != 0 {
                rows[b].push((a as i32, cost));
            }
        };
        for r in 0..w {
            for c in 0..w {
                let v = r * w + c;
                if c + 1 < w {
                    add(&mut rng, v, v + 1);
                }
                if r + 1 < w {
                    add(&mut rng, v, v + w);
                }
            }
        }
        for _ in 0..w {
            let (a, b) = (
                (rng.next() % n as u64) as usize,
                (rng.next() % n as u64) as usize,
            );
            add(&mut rng, a, b);
        }
        let mut indptr = vec![0i32];
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for mut row in rows {
            row.sort_by_key(|&(v, _)| v);
            for (v, c) in row {
                indices.push(v);
                data.push(c);
            }
            indptr.push(indices.len() as i32);
        }
        (indptr, indices, data)
    }

    fn check(w: usize, seed: u64, cutoff: f32) {
        let (indptr, indices, data) = graph(w, seed);
        let g = Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        let ch = Ch::build(g);
        let n = g.n() as i32;
        let sources: Vec<i32> = (0..n).step_by(3).collect();
        let targets: Vec<i32> = (0..n).rev().step_by(2).collect();
        let mut got = vec![0f32; sources.len() * targets.len()];
        ch.many_to_many(&sources, &targets, cutoff, &mut got);
        let mut sc: Option<Scratch> = None;
        let mut row = vec![0f32; targets.len()];
        for (i, &s) in sources.iter().enumerate() {
            search_into_row(g, s, &targets, cutoff, &mut sc, &mut row);
            for (j, &want) in row.iter().enumerate() {
                let have = got[i * targets.len() + j];
                if want.is_finite() && have.is_finite() {
                    assert!(
                        (want - have).abs() <= 1e-4 * want.max(1.0),
                        "{s} -> {}: {want} != {have}",
                        targets[j]
                    );
                } else {
                    // Near the cutoff a rounding difference may move a pair across it.
                    let near = want.min(have);
                    assert!(
                        want == have || (near.is_finite() && cutoff - near <= 1e-4 * cutoff),
                        "{s} -> {}: {want} != {have}",
                        targets[j]
                    );
                }
            }
        }
    }

    #[test]
    fn many_to_many_matches_dijkstra() {
        for seed in 1..6 {
            check(12, seed, f32::INFINITY);
        }
        check(20, 99, f32::INFINITY);
    }

    #[test]
    fn cutoff_matches_dijkstra() {
        for seed in 1..4 {
            check(15, seed, 40.0);
            check(15, seed, 0.0);
        }
    }

    #[test]
    fn empty_and_disconnected() {
        // 0 -> 1, 2 isolated, 3 -> 3 loop dropped.
        let indptr = vec![0, 1, 1, 1, 2];
        let indices = vec![1, 3];
        let data = vec![2.5, 1.0];
        let g = Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        let ch = Ch::build(g);
        let mut out = vec![0f32; 4];
        ch.many_to_many(&[0, 2], &[1, 0], f32::INFINITY, &mut out);
        assert_eq!(out, vec![2.5, 0.0, f32::INFINITY, f32::INFINITY]);
        let mut none: Vec<f32> = Vec::new();
        ch.many_to_many(&[0], &[], f32::INFINITY, &mut none);
        ch.many_to_many(&[], &[1], f32::INFINITY, &mut none);
    }
}
