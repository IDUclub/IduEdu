//! Earliest-arrival searches on a graph whose public-transport arcs follow a timetable.
//!
//! The graph is the ordinary [`Csr`] of the urban graph. Every arc has a kind:
//!
//! * a static arc costs its CSR weight, whatever the time (walking, transfers, alighting);
//! * a boarding arc (platform to the route-stop node of a pattern) waits for the next departure from that
//!   node, so the route-stop node is reached when the trip leaves, as on the static graph where boarding
//!   carries the wait. It counts one boarding. A boarding arc of the reversed graph (arrive-by searches)
//!   costs nothing: there the wait is part of the travel arc it follows;
//! * a travel arc (route-stop node to the next one of the same pattern) is a segment of the timetable.
//!   Reached at time `t`, it is taken by the first trip leaving at `t` or later and costs the time until
//!   that trip arrives at the next stop.
//!
//! A label is a time on the clock, not a sum of weights, and a search starts at `departure`. Trips of a
//! pattern rarely overtake each other; where they do, a segment keeps, for every departure, the earliest
//! arrival among the trips leaving then or later (a suffix minimum), so a traveller staying on board is
//! never later than the timetable allows.
//!
//! With `max_boardings`, a label is the pair (time, boardings) and a node keeps every label that is not
//! dominated: popped in time order, a label is settled only when it needs fewer boardings than every label
//! settled at the node before it, as the rounds of RAPTOR do. The cost reported for a node is its first
//! (earliest) label. Stateful searches keep a label arena for paths and return explicit routes aligned
//! with the compact result nodes. A node's earliest label alone cannot represent every route through it.
//!
//! A minimum transfer time shifts the lookup for every forward boarding after the first. On the reversed
//! clock a boarding arc gives two choices: exit at no cost and take no more boarding arcs, or pay the
//! buffer before continuing to an earlier boarding. Paying at that arc moves the deadline for the whole
//! preceding transfer, including any walk, while leaving the first forward boarding free.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use crate::analysis::{cheapest_arc, Forest, ReverseArcs, Walk, UNRANKED};
use crate::csr::Csr;
use crate::dijkstra::Compact;

/// Arc kind of a static arc.
pub const STATIC: i32 = -1;
/// Arc kind of a boarding arc that costs nothing (reversed graphs).
pub const BOARD: i32 = -2;
/// Arc kind of a boarding arc that waits for the next departure from its head.
pub const BOARD_WAIT: i32 = -3;

fn is_boarding(kind: i32) -> bool {
    kind == BOARD || kind == BOARD_WAIT
}

/// The timetable of a graph: arc kinds aligned with the CSR arcs and the departures of every segment.
#[derive(Debug, Clone)]
pub struct Timetable {
    /// Per CSR arc: [`STATIC`], [`BOARD`] or the segment index of a travel arc.
    pub arc_kind: Vec<i32>,
    /// Segments leaving node `v`: `out_segs[out_off[v]..out_off[v + 1]]`.
    pub out_off: Vec<usize>,
    pub out_segs: Vec<u32>,
    /// Segment `s` owns `deps[seg_off[s]..seg_off[s + 1]]` and the same slice of `arrs`.
    pub seg_off: Vec<usize>,
    /// Departures from the first stop of the segment, ascending.
    pub deps: Vec<f32>,
    /// Earliest arrival at the second stop among the trips leaving at `deps[i]` or later.
    pub arrs: Vec<f32>,
}

impl Timetable {
    /// Bind special edges to the arcs of `g` and sort the segments.
    ///
    /// `edge_u[i] -> edge_v[i]` is an arc of `g` of kind `edge_kind[i]` ([`BOARD`] or a segment index);
    /// segment `s` has the trips `seg_off[s]..seg_off[s + 1]` of `deps` and `arrs` in any order.
    pub fn build(
        g: Csr,
        edge_u: &[i32],
        edge_v: &[i32],
        edge_kind: &[i32],
        seg_off: &[i64],
        deps: &[f32],
        arrs: &[f32],
    ) -> Result<Timetable, String> {
        if edge_u.len() != edge_v.len() || edge_u.len() != edge_kind.len() {
            return Err("edge_u, edge_v and edge_kind must have the same length".into());
        }
        if deps.len() != arrs.len() {
            return Err("deps and arrs must have the same length".into());
        }
        if seg_off.is_empty() || seg_off[0] != 0 || *seg_off.last().unwrap() as usize != deps.len()
        {
            return Err("seg_off must start at 0 and end at the number of trips".into());
        }
        if seg_off.windows(2).any(|w| w[1] < w[0]) {
            return Err("seg_off must not decrease".into());
        }
        let n_seg = seg_off.len() - 1;
        for (&d, &a) in deps.iter().zip(arrs) {
            if !(d.is_finite() && a.is_finite() && d >= 0.0 && a >= d) {
                return Err(
                    "trip times must be finite, non-negative, with arrival >= departure".into(),
                );
            }
        }
        let n = g.n();
        let mut arc_kind = vec![STATIC; g.indices.len()];
        for i in 0..edge_u.len() {
            let (u, v, kind) = (edge_u[i], edge_v[i], edge_kind[i]);
            if u < 0 || v < 0 || u as usize >= n || v as usize >= n {
                return Err("special edge out of range".into());
            }
            if !is_boarding(kind) && (kind < 0 || kind as usize >= n_seg) {
                return Err(format!(
                    "edge kind {kind} is neither boarding nor a segment"
                ));
            }
            let start = g.indptr[u as usize] as usize;
            let (cols, _) = g.row(u as usize);
            let Some(offset) = cols.iter().position(|&c| c == v) else {
                return Err(format!("no arc {u} -> {v} in the graph"));
            };
            let arc = start + offset;
            // Parallel boarding edges board the same way; travel edges must come one per arc (the caller
            // merges the trips of parallel ones into one segment).
            if arc_kind[arc] != STATIC && !(is_boarding(arc_kind[arc]) && arc_kind[arc] == kind) {
                return Err(format!("arc {u} -> {v} carries two timetable edges"));
            }
            arc_kind[arc] = kind;
        }
        let mut out_deps = Vec::with_capacity(deps.len());
        let mut out_arrs = Vec::with_capacity(arrs.len());
        let mut out_off = Vec::with_capacity(seg_off.len());
        out_off.push(0usize);
        let mut trips: Vec<(f32, f32)> = Vec::new();
        for s in 0..n_seg {
            let (lo, hi) = (seg_off[s] as usize, seg_off[s + 1] as usize);
            trips.clear();
            trips.extend(
                deps[lo..hi]
                    .iter()
                    .copied()
                    .zip(arrs[lo..hi].iter().copied()),
            );
            trips.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            let first = out_arrs.len();
            for &(d, a) in &trips {
                out_deps.push(d);
                out_arrs.push(a);
            }
            for i in (first..out_arrs.len().saturating_sub(1)).rev() {
                if out_arrs[i + 1] < out_arrs[i] {
                    out_arrs[i] = out_arrs[i + 1];
                }
            }
            out_off.push(out_deps.len());
        }
        let mut node_off = Vec::with_capacity(n + 1);
        let mut out_segs = Vec::new();
        node_off.push(0usize);
        for v in 0..n {
            let (lo, hi) = (g.indptr[v] as usize, g.indptr[v + 1] as usize);
            out_segs.extend(
                arc_kind[lo..hi]
                    .iter()
                    .filter(|&&k| k >= 0)
                    .map(|&k| k as u32),
            );
            node_off.push(out_segs.len());
        }
        Ok(Timetable {
            arc_kind,
            out_off: node_off,
            out_segs,
            seg_off: out_off,
            deps: out_deps,
            arrs: out_arrs,
        })
    }

    /// Arrival at the end of segment `seg` for a traveller at its start at time `t` (infinity: no trip).
    #[inline]
    pub fn arrival(&self, seg: usize, t: f32) -> f32 {
        let (lo, hi) = (self.seg_off[seg], self.seg_off[seg + 1]);
        let deps = &self.deps[lo..hi];
        let j = deps.partition_point(|&d| d < t);
        if j == deps.len() {
            f32::INFINITY
        } else {
            self.arrs[lo + j]
        }
    }

    /// The first departure at `t` or later from node `v` on any segment leaving it (infinity: none).
    #[inline]
    pub fn next_departure(&self, v: usize, t: f32) -> f32 {
        let mut best = f32::INFINITY;
        for &seg in &self.out_segs[self.out_off[v]..self.out_off[v + 1]] {
            let (lo, hi) = (self.seg_off[seg as usize], self.seg_off[seg as usize + 1]);
            let deps = &self.deps[lo..hi];
            let j = deps.partition_point(|&d| d < t);
            if j < deps.len() && deps[j] < best {
                best = deps[j];
            }
        }
        best
    }

    /// Number of segments.
    pub fn n_segments(&self) -> usize {
        self.seg_off.len() - 1
    }

    /// A static lower bound on every clock traversal, including when a trip overtakes another.
    pub fn lower_weights(&self, g: Csr) -> Vec<f32> {
        self.arc_kind
            .iter()
            .zip(g.data)
            .map(|(&kind, &weight)| match kind {
                STATIC => weight,
                BOARD | BOARD_WAIT => 0.0,
                seg => {
                    let seg = seg as usize;
                    let range = self.seg_off[seg]..self.seg_off[seg + 1];
                    self.deps[range.clone()]
                        .iter()
                        .zip(&self.arrs[range])
                        .map(|(&d, &a)| a - d)
                        .fold(f32::INFINITY, f32::min)
                }
            })
            .collect()
    }

    #[inline]
    fn arc_arrival(&self, kind: i32, v: usize, w: f32, time: f32) -> f32 {
        match kind {
            STATIC => time + w,
            BOARD => time,
            BOARD_WAIT => self.next_departure(v, time),
            seg => self.arrival(seg as usize, time),
        }
    }
}

// Heap entries start with the optional heuristic priority, then the clock time.
// Non-negative floats order like their bits.
type Entry = (u64, u32, i32, i32, i32);
type LabelHeap<Parent> = BinaryHeap<Reverse<(u64, u32, u32, i32, i32, Parent)>>;
const NO_LABEL: usize = usize::MAX;
// In a reverse search this state has taken its last boarding arc and cannot take another one.
// This exceeds the number of boardings on a nondominated path in the i32-indexed graph.
const NO_MORE_BOARDINGS: u32 = u32::MAX;

/// Clock time and boarding state at one node. A reversed prefix can leave two states there.
pub(crate) type State = (f32, u32);

#[derive(Default)]
pub(crate) struct PairOptions<'a> {
    pub(crate) estimate: Option<&'a (dyn Fn(usize) -> f64 + Sync)>,
    pub(crate) avoid_nodes: Option<&'a HashSet<i32>>,
    pub(crate) avoid_arcs: Option<&'a HashSet<(i32, i32)>>,
    pub(crate) penalties: Option<&'a [f32]>,
    pub(crate) initial: Option<[Option<State>; 2]>,
    /// Plain searches only: skip every arrival at a node no earlier than this clock time there.
    pub(crate) bound: Option<&'a [f32]>,
}

impl PairOptions<'_> {
    #[inline]
    fn priority(&self, time: f32, node: usize, n: usize) -> u64 {
        self.estimate.map_or(0, |estimate| {
            // Each float32 addition can round down by at most epsilon times the final clock.
            // A cheapest completion can be simple. Budget extra rounding for the edge bounds.
            let rounding = 1.0 + 2.0 * n as f64 * f32::EPSILON as f64;
            let time = f64::from(time);
            time.max((time + estimate(node)) / rounding).to_bits()
        })
    }

    #[inline]
    fn avoids(&self, u: i32, v: i32) -> bool {
        self.avoid_nodes.is_some_and(|nodes| nodes.contains(&v))
            || self.avoid_arcs.is_some_and(|arcs| arcs.contains(&(u, v)))
    }

    #[inline]
    fn delay(&self, arc: usize, arrival: f32) -> f32 {
        self.penalties.map_or(arrival, |p| arrival + p[arc])
    }

    fn states(&self, departure: f32) -> impl Iterator<Item = State> {
        self.initial
            .unwrap_or([Some((departure, 0)), None])
            .into_iter()
            .flatten()
    }
}

#[derive(Clone, Copy)]
pub struct ClockOptions {
    pub departure: f32,
    pub max_boardings: Option<u32>,
    pub min_transfer_min: f32,
}

impl ClockOptions {
    fn stateful(self) -> bool {
        self.max_boardings.is_some() || self.min_transfer_min > 0.0
    }

    #[inline]
    fn next_count(self, kind: i32, count: u32) -> Option<u32> {
        if !is_boarding(kind) {
            return Some(count);
        }
        if count >= self.max_boardings.unwrap_or(NO_MORE_BOARDINGS) {
            return None;
        }
        Some(if self.max_boardings.is_some() {
            count + 1
        } else {
            u32::from(kind == BOARD_WAIT)
        })
    }

    #[inline]
    fn continues(self, kind: i32, count: u32) -> bool {
        kind != BOARD
            || self.min_transfer_min == 0.0
            || count < self.max_boardings.unwrap_or(NO_MORE_BOARDINGS)
    }

    #[inline]
    fn ready(self, kind: i32, time: f32, count: u32) -> f32 {
        if kind == BOARD || (kind == BOARD_WAIT && count != 0) {
            time + self.min_transfer_min
        } else {
            time
        }
    }
}

/// Carry both possible reverse boarding states along a fixed route prefix.
pub(crate) fn advance(
    tt: &Timetable,
    clock: ClockOptions,
    kind: i32,
    v: usize,
    w: f32,
    [open, closed]: [Option<State>; 2],
) -> [Option<State>; 2] {
    let mut next = [None, None];
    if let Some((time, count)) = open {
        if !clock.stateful() {
            let arrival = tt.arc_arrival(kind, v, w, time);
            return [arrival.is_finite().then_some((arrival, 0)), None];
        }
        if let Some(k) = clock.next_count(kind, count) {
            if kind == BOARD && clock.min_transfer_min > 0.0 {
                next[1] = Some((time, NO_MORE_BOARDINGS));
            }
            if clock.continues(kind, k) {
                let arrival = tt.arc_arrival(kind, v, w, clock.ready(kind, time, count));
                next[0] = arrival.is_finite().then_some((arrival, k));
            }
        }
    }
    if let Some((time, count)) = closed.filter(|_| !is_boarding(kind)) {
        let arrival = tt.arc_arrival(kind, v, w, time);
        next[1] = arrival.is_finite().then_some((arrival, count));
    }
    next
}

/// The compact result and, when storing stateful paths, their flat nodes and offsets.
pub type SearchResult = (Compact, Option<(Vec<i32>, Vec<i64>)>);

/// Buffers of one search, reset through the list of touched nodes.
pub struct TdScratch {
    /// Earliest time a node was settled at (negative: not settled).
    first: Vec<f32>,
    /// Best tentative time of a node, used to prune pushes when boardings are not limited.
    tentative: Vec<f32>,
    owners: Vec<i32>,
    parents: Vec<i32>,
    target_mask: Vec<bool>,
    touched: Vec<u32>,
    settled_list: Vec<u32>,
    heap: BinaryHeap<Reverse<Entry>>,
    // Allocated only when a boarding limit or transfer time is requested.
    min_boardings: Vec<u32>,
    reverse_closed: Vec<bool>,
    label_heap: LabelHeap<()>,
    // Each settled label retains its node and parent label for path reconstruction.
    path_heap: LabelHeap<usize>,
    // Settled labels: node, parent label and clock time.
    labels: Vec<(i32, usize, f32)>,
    first_labels: Vec<usize>,
    // Arrivals of the later departures of a window (allocated by the first window search).
    window: WindowState,
}

impl TdScratch {
    pub fn new(n: usize) -> Self {
        TdScratch {
            first: vec![-1.0; n],
            tentative: vec![f32::INFINITY; n],
            owners: vec![-1; n],
            parents: vec![-1; n],
            target_mask: vec![false; n],
            touched: Vec::new(),
            settled_list: Vec::new(),
            heap: BinaryHeap::new(),
            min_boardings: Vec::new(),
            reverse_closed: Vec::new(),
            label_heap: BinaryHeap::new(),
            path_heap: BinaryHeap::new(),
            labels: Vec::new(),
            first_labels: Vec::new(),
            window: WindowState::default(),
        }
    }

    fn reset(&mut self, targets: &[i32], clock: ClockOptions) {
        let stateful = clock.stateful();
        let buffered = clock.min_transfer_min > 0.0;
        for &v in &self.touched {
            let v = v as usize;
            self.first[v] = -1.0;
            self.owners[v] = -1;
            if stateful {
                self.min_boardings[v] = u32::MAX;
                if buffered {
                    self.reverse_closed[v] = false;
                }
            } else {
                self.tentative[v] = f32::INFINITY;
                self.parents[v] = -1;
            }
        }
        for &t in targets {
            self.target_mask[t as usize] = false;
        }
        self.touched.clear();
        self.settled_list.clear();
        self.heap.clear();
        self.labels.clear();
    }

    fn mark_targets(&mut self, targets: &[i32]) -> usize {
        let mut targets_left = 0usize;
        for &t in targets {
            let t = t as usize;
            if !self.target_mask[t] {
                self.target_mask[t] = true;
                targets_left += 1;
            }
        }
        targets_left
    }

    #[allow(clippy::too_many_arguments)]
    fn run_plain(
        &mut self,
        g: Csr,
        tt: &Timetable,
        sources: &[i32],
        targets: &[i32],
        departure: f32,
        cutoff: f32,
        options: &PairOptions,
        visit: &mut dyn FnMut(usize, f32) -> bool,
    ) {
        let mut targets_left = self.mark_targets(targets);
        let horizon = departure + cutoff;
        for &s in sources {
            let su = s as usize;
            for (time, _) in options.states(departure) {
                if time <= horizon && self.tentative[su] > time {
                    if self.tentative[su] == f32::INFINITY {
                        self.touched.push(su as u32);
                    }
                    self.tentative[su] = time;
                    let priority = options.priority(time, su, g.n());
                    self.heap
                        .push(Reverse((priority, time.to_bits(), s, s, -1)));
                }
            }
        }
        while let Some(Reverse((_, bits, owner, node, parent))) = self.heap.pop() {
            let u = node as usize;
            let t = f32::from_bits(bits);
            let first = self.first[u] < 0.0;
            if !first && t >= self.first[u] {
                continue;
            }
            self.first[u] = t;
            self.owners[u] = owner;
            self.parents[u] = parent;
            if first {
                self.settled_list.push(u as u32);
            }
            if !visit(u, t - departure) {
                break;
            }
            if self.target_mask[u] {
                targets_left -= 1;
                if targets_left == 0 {
                    break;
                }
            }
            let start = g.indptr[u] as usize;
            let (cols, weights) = g.row(u);
            for (offset, (&v, &w)) in cols.iter().zip(weights).enumerate() {
                if options.avoids(node, v) {
                    continue;
                }
                let vu = v as usize;
                let arc = start + offset;
                let arrival = options.delay(arc, tt.arc_arrival(tt.arc_kind[arc], vu, w, t));
                if !arrival.is_finite()
                    || arrival > horizon
                    || arrival >= self.tentative[vu]
                    || options.bound.is_some_and(|b| arrival >= b[vu])
                {
                    continue;
                }
                if self.tentative[vu] == f32::INFINITY {
                    self.touched.push(v as u32);
                }
                self.tentative[vu] = arrival;
                let priority = options.priority(arrival, vu, g.n());
                self.heap
                    .push(Reverse((priority, arrival.to_bits(), owner, v, node)));
            }
        }
    }

    fn accepts_label<const BUFFERED: bool>(&self, node: usize, boardings: u32) -> bool {
        if BUFFERED && boardings == NO_MORE_BOARDINGS {
            !self.reverse_closed[node]
        } else {
            boardings < self.min_boardings[node]
        }
    }

    fn trace_label(&mut self, node: i32, parent: usize, first: bool, time: f32) -> usize {
        let label = self.labels.len();
        self.labels.push((node, parent, time));
        if first {
            self.first_labels[node as usize] = label;
        }
        label
    }

    #[allow(clippy::too_many_arguments)]
    fn run_labels<const BUFFERED: bool, Parent: Copy + Ord>(
        &mut self,
        g: Csr,
        tt: &Timetable,
        sources: &[i32],
        targets: &[i32],
        cutoff: f32,
        clock: ClockOptions,
        options: &PairOptions,
        heap: &mut LabelHeap<Parent>,
        root: Parent,
        trace: impl Fn(&mut Self, i32, Parent, bool, f32) -> Parent,
        visit: &mut dyn FnMut(usize, f32) -> bool,
    ) {
        let departure = clock.departure;
        let horizon = departure + cutoff;
        self.min_boardings.resize(g.n(), u32::MAX);
        if BUFFERED {
            self.reverse_closed.resize(g.n(), false);
        }
        let mut targets_left = self.mark_targets(targets);
        let informed = options.estimate.is_some();
        // With a heuristic, different labels of a node can settle out of clock order.
        let mut settled: HashMap<usize, Vec<(f32, u32)>> = HashMap::new();
        for &s in sources {
            for (time, count) in options.states(departure) {
                if time <= horizon {
                    let priority = options.priority(time, s as usize, g.n());
                    heap.push(Reverse((priority, time.to_bits(), count, s, s, root)));
                }
            }
        }
        while let Some(Reverse((_, bits, k, owner, node, parent))) = heap.pop() {
            let u = node as usize;
            let t = f32::from_bits(bits);
            if informed {
                let dominates =
                    |a, b| a <= b && (a == NO_MORE_BOARDINGS) == (b == NO_MORE_BOARDINGS);
                let frontier = settled.entry(u).or_default();
                if frontier
                    .iter()
                    .any(|&(time, count)| time <= t && dominates(count, k))
                {
                    continue;
                }
                frontier.retain(|&(time, count)| !(t <= time && dominates(k, count)));
                frontier.push((t, k));
            } else if !self.accepts_label::<BUFFERED>(u, k) {
                continue;
            } else if BUFFERED && k == NO_MORE_BOARDINGS {
                self.reverse_closed[u] = true;
            } else {
                self.min_boardings[u] = k;
            }
            let first = self.first[u] < 0.0;
            let label = trace(self, node, parent, first, t);
            if first {
                self.touched.push(u as u32);
                self.first[u] = t;
                self.owners[u] = owner;
                self.settled_list.push(u as u32);
                if !visit(u, t - departure) {
                    break;
                }
                if self.target_mask[u] {
                    targets_left -= 1;
                    if targets_left == 0 {
                        break;
                    }
                }
            }
            let start = g.indptr[u] as usize;
            let (cols, weights) = g.row(u);
            for (offset, (&v, &w)) in cols.iter().zip(weights).enumerate() {
                if options.avoids(node, v) {
                    continue;
                }
                let vu = v as usize;
                let arc = start + offset;
                let kind = tt.arc_kind[arc];
                let Some(count) = clock.next_count(kind, k) else {
                    continue;
                };
                if BUFFERED && kind == BOARD {
                    if informed || self.accepts_label::<BUFFERED>(vu, NO_MORE_BOARDINGS) {
                        let priority = options.priority(t, vu, g.n());
                        heap.push(Reverse((
                            priority,
                            bits,
                            NO_MORE_BOARDINGS,
                            owner,
                            v,
                            label,
                        )));
                    }
                    if !clock.continues(kind, count) {
                        continue;
                    }
                }
                // The boarding state alone can rule out this arc before doing a timetable lookup.
                if !informed && !self.accepts_label::<BUFFERED>(vu, count) {
                    continue;
                }
                let ready = if BUFFERED { clock.ready(kind, t, k) } else { t };
                let arrival = options.delay(arc, tt.arc_arrival(kind, vu, w, ready));
                if arrival.is_finite() && arrival <= horizon {
                    let priority = options.priority(arrival, vu, g.n());
                    heap.push(Reverse((
                        priority,
                        arrival.to_bits(),
                        count,
                        owner,
                        v,
                        label,
                    )));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stateful<const BUFFERED: bool>(
        &mut self,
        g: Csr,
        tt: &Timetable,
        sources: &[i32],
        targets: &[i32],
        cutoff: f32,
        clock: ClockOptions,
        store_paths: bool,
        options: &PairOptions,
        visit: &mut dyn FnMut(usize, f32) -> bool,
    ) {
        if store_paths {
            self.first_labels.resize(g.n(), NO_LABEL);
            let mut heap = std::mem::take(&mut self.path_heap);
            self.run_labels::<BUFFERED, _>(
                g,
                tt,
                sources,
                targets,
                cutoff,
                clock,
                options,
                &mut heap,
                NO_LABEL,
                Self::trace_label,
                visit,
            );
            heap.clear();
            self.path_heap = heap;
        } else {
            let mut heap = std::mem::take(&mut self.label_heap);
            self.run_labels::<BUFFERED, _>(
                g,
                tt,
                sources,
                targets,
                cutoff,
                clock,
                options,
                &mut heap,
                (),
                |_, _, _, _, _| (),
                visit,
            );
            heap.clear();
            self.label_heap = heap;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        g: Csr,
        tt: &Timetable,
        sources: &[i32],
        targets: &[i32],
        cutoff: f32,
        clock: ClockOptions,
        store_paths: bool,
        options: &PairOptions,
        visit: &mut dyn FnMut(usize, f32) -> bool,
    ) {
        if clock.min_transfer_min > 0.0 {
            self.run_stateful::<true>(
                g,
                tt,
                sources,
                targets,
                cutoff,
                clock,
                store_paths,
                options,
                visit,
            );
        } else if clock.max_boardings.is_some() {
            self.run_stateful::<false>(
                g,
                tt,
                sources,
                targets,
                cutoff,
                clock,
                store_paths,
                options,
                visit,
            );
        } else {
            self.run_plain(
                g,
                tt,
                sources,
                targets,
                clock.departure,
                cutoff,
                options,
                visit,
            );
        }
    }

    fn compact(&self, targets: &[i32], departure: f32, store_pred: bool) -> Compact {
        let keep_all = store_pred || targets.is_empty();
        let mut nodes: Vec<i32> = self
            .settled_list
            .iter()
            .filter(|&&v| keep_all || self.target_mask[v as usize])
            .map(|&v| v as i32)
            .collect();
        nodes.sort_unstable();
        let dist = nodes
            .iter()
            .map(|&i| self.first[i as usize] - departure)
            .collect();
        let owners = nodes.iter().map(|&i| self.owners[i as usize]).collect();
        let parents = if store_pred {
            nodes.iter().map(|&i| self.parents[i as usize]).collect()
        } else {
            Vec::new()
        };
        Compact {
            nodes,
            dist,
            parents,
            owners,
        }
    }

    fn routes(&self, nodes: &[i32]) -> (Vec<i32>, Vec<i64>) {
        let mut flat = Vec::new();
        let mut offsets = Vec::with_capacity(nodes.len() + 1);
        offsets.push(0);
        for &node in nodes {
            let start = flat.len();
            let mut label = self.first_labels[node as usize];
            while label != NO_LABEL {
                let (node, parent, _) = self.labels[label];
                flat.push(node);
                label = parent;
            }
            flat[start..].reverse();
            offsets.push(flat.len() as i64);
        }
        (flat, offsets)
    }
}

/// One earliest-arrival search from all `sources` leaving at `departure` (minutes after midnight of the
/// service day). Costs are minutes after `departure`; `cutoff` bounds them. `scratch` is created on first
/// use and reused.
#[allow(clippy::too_many_arguments)]
pub fn search(
    g: Csr,
    tt: &Timetable,
    sources: &[i32],
    targets: &[i32],
    cutoff: f32,
    clock: ClockOptions,
    store_pred: bool,
    scratch: &mut Option<TdScratch>,
) -> SearchResult {
    let sc = scratch.get_or_insert_with(|| TdScratch::new(g.n()));
    let stateful = clock.stateful();
    sc.run(
        g,
        tt,
        sources,
        targets,
        cutoff,
        clock,
        store_pred,
        &PairOptions::default(),
        &mut |_, _| true,
    );
    let compact = sc.compact(targets, clock.departure, store_pred && !stateful);
    let routes = (stateful && store_pred).then(|| sc.routes(&compact.nodes));
    sc.reset(targets, clock);
    (compact, routes)
}

/// Arrivals kept between the searches of a departure window (see [`window_each`]).
#[derive(Default)]
pub struct WindowState {
    /// Earliest clock time found so far at every node (infinity: none) and the source it came from.
    pub bound: Vec<f32>,
    pub owner: Vec<i32>,
    /// Nodes with a finite bound; ordered by (time bits, node) when the window keeps an order.
    pub reached: Vec<u32>,
    changed: Vec<bool>,
    merged: Vec<u32>,
}

impl WindowState {
    fn prepare(&mut self, n: usize) {
        if self.bound.len() != n {
            self.bound = vec![f32::INFINITY; n];
            self.owner = vec![-1; n];
            self.changed = vec![false; n];
        }
    }

    fn clear(&mut self) {
        for &v in &self.reached {
            self.bound[v as usize] = f32::INFINITY;
            self.owner[v as usize] = -1;
        }
        self.reached.clear();
    }

    /// Fold the nodes settled by the last search (`settled`, in settle order) into the bounds. With
    /// `ordered`, `reached` stays sorted by (time bits, node): the nodes whose time did not change keep
    /// their places and the changed ones, already in that order, are merged in.
    fn fold(&mut self, settled: &[u32], first: &[f32], owners: &[i32], ordered: bool) {
        if ordered {
            for &v in settled {
                self.changed[v as usize] = true;
            }
        }
        for &v in settled {
            let v = v as usize;
            if !ordered && self.bound[v] == f32::INFINITY {
                self.reached.push(v as u32);
            }
            self.bound[v] = first[v];
            self.owner[v] = owners[v];
        }
        if !ordered {
            return;
        }
        let key = |bound: &[f32], v: u32| (bound[v as usize].to_bits(), v);
        let mut merged = std::mem::take(&mut self.merged);
        merged.clear();
        merged.reserve(self.reached.len() + settled.len());
        let mut new = settled.iter().copied().peekable();
        for &v in &self.reached {
            if self.changed[v as usize] {
                continue;
            }
            while let Some(&s) = new.peek() {
                if key(&self.bound, s) < key(&self.bound, v) {
                    merged.push(s);
                    new.next();
                } else {
                    break;
                }
            }
            merged.push(v);
        }
        merged.extend(new);
        for &v in settled {
            self.changed[v as usize] = false;
        }
        self.merged = std::mem::replace(&mut self.reached, merged);
    }
}

/// Run the plain clock searches of a departure window from `sources` (no boarding limit, no transfer
/// time) and call `each(k, departure, state)` once the arrivals for `departures[k]` are known; `state.bound`
/// then holds the clock time of every node reached, `state.reached` lists them. Times past
/// `departure + cutoff` belong to later departures and are not reached for this one.
///
/// The departures are searched from the latest back. Every arc function is non-decreasing in the clock
/// (waiting is allowed and travel arcs keep suffix-minimum arrivals), so leaving earlier never arrives
/// later, and a label that does not beat the arrival found for a later departure leads nowhere new: the
/// search skips it, and the node keeps that arrival, the same float the search of its own would find.
/// Each search then settles only the nodes whose arrival changes. With `ordered` (one source), `reached`
/// is kept in the order a search of its own settles the nodes.
#[allow(clippy::too_many_arguments)]
pub fn window_each(
    g: Csr,
    tt: &Timetable,
    sources: &[i32],
    cutoff: f32,
    departures: &[f32],
    ordered: bool,
    sc: &mut TdScratch,
    each: &mut dyn FnMut(usize, f32, &WindowState),
) {
    let mut ws = std::mem::take(&mut sc.window);
    ws.prepare(g.n());
    let clock = ClockOptions {
        departure: 0.0,
        max_boardings: None,
        min_transfer_min: 0.0,
    };
    let mut order: Vec<usize> = (0..departures.len()).collect();
    order.sort_by(|&a, &b| departures[b].total_cmp(&departures[a]).then(a.cmp(&b)));
    for k in order {
        let departure = departures[k];
        let options = PairOptions {
            bound: Some(&ws.bound),
            ..PairOptions::default()
        };
        sc.run_plain(
            g,
            tt,
            sources,
            &[],
            departure,
            cutoff,
            &options,
            &mut |_, _| true,
        );
        ws.fold(&sc.settled_list, &sc.first, &sc.owners, ordered);
        sc.reset(&[], clock);
        each(k, departure, &ws);
    }
    ws.clear();
    sc.window = ws;
}

/// [`search`] for every departure of a window, plain clock and no predecessors, with the work of later
/// departures reused (see [`window_each`]). Results are aligned with `departures`. Owners of nodes reached
/// at the same time from several sources can differ from separate searches.
pub fn window_search(
    g: Csr,
    tt: &Timetable,
    sources: &[i32],
    targets: &[i32],
    cutoff: f32,
    departures: &[f32],
    sc: &mut TdScratch,
) -> Vec<Compact> {
    let n = g.n();
    let mut out = vec![Compact::default(); departures.len()];
    let mut wanted: Vec<i32> = targets.to_vec();
    wanted.sort_unstable();
    wanted.dedup();
    window_each(
        g,
        tt,
        sources,
        cutoff,
        departures,
        false,
        sc,
        &mut |k, departure, ws| {
            let horizon = departure + cutoff;
            let within = |v: usize| ws.bound[v] <= horizon && ws.bound[v] < f32::INFINITY;
            let nodes: Vec<i32> = if !targets.is_empty() {
                wanted
                    .iter()
                    .copied()
                    .filter(|&t| within(t as usize))
                    .collect()
            } else if ws.reached.len() * 8 > n {
                (0..n).filter(|&v| within(v)).map(|v| v as i32).collect()
            } else {
                let mut nodes: Vec<i32> = ws
                    .reached
                    .iter()
                    .filter(|&&v| within(v as usize))
                    .map(|&v| v as i32)
                    .collect();
                nodes.sort_unstable();
                nodes
            };
            out[k] = Compact {
                dist: nodes
                    .iter()
                    .map(|&v| ws.bound[v as usize] - departure)
                    .collect(),
                owners: nodes.iter().map(|&v| ws.owner[v as usize]).collect(),
                parents: Vec::new(),
                nodes,
            };
        },
    );
    out
}

/// [`crate::analysis::gather`] from `source` for every departure of a window, plain clock, with the work
/// of later departures reused (see [`window_each`]). `out` holds one `bands × n_cols` block per departure,
/// aligned with `departures`; nodes are summed in the order a search of their own visits them, so the sums
/// are the same floats.
#[allow(clippy::too_many_arguments)]
pub fn window_gather(
    g: Csr,
    tt: &Timetable,
    source: i32,
    values: crate::analysis::Values,
    n_cols: usize,
    bands: crate::analysis::Bands,
    skip_source: bool,
    departures: &[f32],
    sc: &mut TdScratch,
    out: &mut [f64],
) {
    let width = bands.cutoffs.len() * n_cols;
    let cutoff = bands.cutoffs.last().copied().unwrap_or(f32::INFINITY);
    window_each(
        g,
        tt,
        &[source],
        cutoff,
        departures,
        true,
        sc,
        &mut |k, departure, ws| {
            let horizon = departure + cutoff;
            let block = &mut out[k * width..(k + 1) * width];
            let mut visit =
                crate::analysis::gather_visitor(source, values, n_cols, bands, skip_source, block);
            for &v in &ws.reached {
                let t = ws.bound[v as usize];
                if t > horizon {
                    break;
                }
                visit(v as usize, t - departure);
            }
        },
    );
}

/// One clock search with an early exit at the target and only its route reconstructed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shortest_pair(
    g: Csr,
    tt: &Timetable,
    source: i32,
    target: i32,
    cutoff: f32,
    clock: ClockOptions,
    options: &PairOptions,
    sc: &mut TdScratch,
) -> (f32, Vec<i32>) {
    sc.run(
        g,
        tt,
        &[source],
        &[target],
        cutoff,
        clock,
        true,
        options,
        &mut |_, _| true,
    );
    let time = sc.first[target as usize];
    let result = if time < 0.0 {
        (f32::INFINITY, Vec::new())
    } else if clock.stateful() {
        (time - clock.departure, sc.routes(&[target]).0)
    } else {
        let mut route = Vec::new();
        let mut node = target;
        while node >= 0 {
            route.push(node);
            node = sc.parents[node as usize];
        }
        route.reverse();
        (time - clock.departure, route)
    };
    sc.reset(&[target], clock);
    result
}

/// [`Walk`] through a timetable, every search leaving at `departure`: the settled nodes in order of
/// arrival, with costs in minutes after `departure` (the first label of a node when boardings are limited).
pub struct ClockWalk<'a, 'g> {
    pub g: Csr<'g>,
    pub tt: &'a Timetable,
    pub sc: &'a mut TdScratch,
    pub clock: ClockOptions,
}

impl Walk for ClockWalk<'_, '_> {
    fn walk(&mut self, source: i32, cutoff: f32, visit: &mut dyn FnMut(usize, f32) -> bool) {
        self.sc.run(
            self.g,
            self.tt,
            &[source],
            &[],
            cutoff,
            self.clock,
            false,
            &PairOptions::default(),
            visit,
        );
        self.sc.reset(&[], self.clock);
    }
}

/// [`Forest`] of clock searches leaving at `clock.departure`, for betweenness and flows. Without a boarding
/// limit or transfer time an entry is a node, and the predecessors of a node are the nodes whose arc reaches
/// it at its earliest time, so equally early trips share their paths as equal costs do on a static graph.
/// Nodes reached at the same time through arcs that cost nothing (alighting, a boarding whose trip leaves at
/// once) are ordered so that these arcs and the search tree point forward; a boarding arc that would close a
/// loop with them is not a predecessor. Otherwise an entry is a settled label: the paths to a node end at its
/// first label and follow the chain of parent labels, one path per node (ties go to the label settled first).
pub struct ClockForest<'a, 'g> {
    pub g: Csr<'g>,
    pub tt: &'a Timetable,
    pub sc: &'a mut TdScratch,
    pub clock: ClockOptions,
    /// Incoming arcs, for the predecessors of betweenness.
    pub rev: Option<&'a ReverseArcs>,
    pub rank: &'a mut [u32],
    /// Settled nodes in the order of the entries (with `rev`, reordered within equal times).
    pub order: Vec<u32>,
}

impl ClockForest<'_, '_> {
    /// Whether the arc `u -> w` (position `arc`) reaches `w` at its earliest time from that of `u`.
    #[inline]
    fn tight(&self, u: usize, w: usize, arc: usize) -> bool {
        self.tt
            .arc_arrival(self.tt.arc_kind[arc], w, self.g.data[arc], self.sc.first[u])
            == self.sc.first[w]
    }

    /// Append the nodes of `group` (settled at one time, in settle order) to `order`: a topological order
    /// of the parent arcs and the tight arcs other than boardings among them (Kahn's algorithm, seeded in
    /// settle order); the nodes of a remaining loop follow in settle order.
    fn order_group(&mut self, group: &[u32], rev: &ReverseArcs) {
        let time = self.sc.first[group[0] as usize];
        for (i, &v) in group.iter().enumerate() {
            self.rank[v as usize] = i as u32;
        }
        let mut before: Vec<Vec<u32>> = vec![Vec::new(); group.len()];
        let mut waiting = vec![0u32; group.len()];
        for (i, &w) in group.iter().enumerate() {
            let w = w as usize;
            let parent = self.sc.parents[w];
            for k in rev.indptr[w]..rev.indptr[w + 1] {
                let u = rev.tail[k] as usize;
                let arc = rev.arc[k] as usize;
                if u == w || self.sc.first[u] != time || parent < 0 {
                    continue;
                }
                let forward = parent as usize == u || !is_boarding(self.tt.arc_kind[arc]);
                if forward && self.tight(u, w, arc) {
                    before[self.rank[u] as usize].push(i as u32);
                    waiting[i] += 1;
                }
            }
        }
        let start = self.order.len();
        let mut queue: std::collections::VecDeque<u32> = (0..group.len() as u32)
            .filter(|&i| waiting[i as usize] == 0)
            .collect();
        let mut placed = vec![false; group.len()];
        while let Some(i) = queue.pop_front() {
            placed[i as usize] = true;
            self.order.push(group[i as usize]);
            for &j in &before[i as usize] {
                waiting[j as usize] -= 1;
                if waiting[j as usize] == 0 {
                    queue.push_back(j);
                }
            }
        }
        if self.order.len() - start < group.len() {
            self.order.extend(
                group
                    .iter()
                    .zip(&placed)
                    .filter(|(_, &p)| !p)
                    .map(|(&v, _)| v),
            );
        }
    }
}

impl ClockForest<'_, '_> {
    #[inline]
    fn labelled(&self) -> bool {
        self.clock.stateful()
    }

    #[inline]
    fn parent_node(&self, entry: usize) -> Option<usize> {
        self.parent(entry).map(|p| self.node(p))
    }
}

impl Forest for ClockForest<'_, '_> {
    fn grow(&mut self, sources: &[i32], targets: &[i32], cutoff: f32) {
        self.sc.run(
            self.g,
            self.tt,
            sources,
            targets,
            cutoff,
            self.clock,
            true,
            &PairOptions::default(),
            &mut |_, _| true,
        );
        for &t in targets {
            self.sc.target_mask[t as usize] = false;
        }
        if self.labelled() {
            return;
        }
        let list = std::mem::take(&mut self.sc.settled_list);
        self.order.clear();
        match self.rev {
            Some(rev) => {
                let mut i = 0;
                while i < list.len() {
                    let time = self.sc.first[list[i] as usize];
                    let mut j = i + 1;
                    while j < list.len() && self.sc.first[list[j] as usize] == time {
                        j += 1;
                    }
                    if j - i == 1 {
                        self.order.push(list[i]);
                    } else {
                        self.order_group(&list[i..j], rev);
                    }
                    i = j;
                }
            }
            None => self.order.extend_from_slice(&list),
        }
        self.sc.settled_list = list;
        for (i, &v) in self.order.iter().enumerate() {
            self.rank[v as usize] = i as u32;
        }
    }

    fn len(&self) -> usize {
        if self.labelled() {
            self.sc.labels.len()
        } else {
            self.order.len()
        }
    }

    #[inline]
    fn entry(&self, node: usize) -> Option<usize> {
        if self.labelled() {
            (self.sc.first[node] >= 0.0).then(|| self.sc.first_labels[node])
        } else {
            let rank = self.rank[node];
            (rank != UNRANKED).then_some(rank as usize)
        }
    }

    #[inline]
    fn node(&self, entry: usize) -> usize {
        if self.labelled() {
            self.sc.labels[entry].0 as usize
        } else {
            self.order[entry] as usize
        }
    }

    #[inline]
    fn cost(&self, entry: usize) -> f32 {
        let time = if self.labelled() {
            self.sc.labels[entry].2
        } else {
            self.sc.first[self.node(entry)]
        };
        time - self.clock.departure
    }

    #[inline]
    fn ends(&self, entry: usize) -> bool {
        !self.labelled() || self.sc.first_labels[self.node(entry)] == entry
    }

    #[inline]
    fn parent(&self, entry: usize) -> Option<usize> {
        if self.labelled() {
            let parent = self.sc.labels[entry].1;
            (parent != NO_LABEL).then_some(parent)
        } else {
            let parent = self.sc.parents[self.node(entry)];
            (parent >= 0).then(|| self.rank[parent as usize] as usize)
        }
    }

    fn arc(&self, entry: usize) -> usize {
        let parent = self.parent_node(entry).expect("a source has no arc");
        cheapest_arc(self.g, parent, self.node(entry))
    }

    fn preds(&self, entry: usize, mut f: impl FnMut(usize, usize)) {
        if self.labelled() {
            if let Some(parent) = self.parent(entry) {
                f(parent, self.arc(entry));
            }
            return;
        }
        let rev = self.rev.expect("predecessors need the incoming arcs");
        let w = self.node(entry);
        let rank_w = self.rank[w];
        for k in rev.indptr[w]..rev.indptr[w + 1] {
            let u = rev.tail[k] as usize;
            let arc = rev.arc[k] as usize;
            if self.rank[u] < rank_w && self.tight(u, w, arc) {
                f(self.rank[u] as usize, arc);
            }
        }
    }

    fn clear(&mut self) {
        for &v in &self.order {
            self.rank[v as usize] = UNRANKED;
        }
        self.order.clear();
        self.sc.reset(&[], self.clock);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Home 0 -walk 3-> platform A 1 -board-> route A 2 -travel-> route B 3 -alight 0-> platform B 4.
    fn line() -> (Vec<i32>, Vec<i32>, Vec<f32>) {
        // CSR rows: 0:[1], 1:[2], 2:[3], 3:[4], 4:[]
        (
            vec![0, 1, 2, 3, 4, 4],
            vec![1, 2, 3, 4],
            vec![3.0, 5.0, 4.0, 0.0],
        )
    }

    fn graph<'a>(p: &'a (Vec<i32>, Vec<i32>, Vec<f32>)) -> Csr<'a> {
        Csr {
            indptr: &p.0,
            indices: &p.1,
            data: &p.2,
        }
    }

    fn timetable(g: Csr) -> Timetable {
        // Trips leave A at 2, 12, 22 and reach B 4 minutes later.
        Timetable::build(
            g,
            &[1, 2],
            &[2, 3],
            &[BOARD_WAIT, 0],
            &[0, 3],
            &[22.0, 2.0, 12.0],
            &[26.0, 6.0, 16.0],
        )
        .unwrap()
    }

    #[test]
    fn pair_heuristic_reopens_a_label_and_reuses_scratch() {
        let g = Csr {
            indptr: &[0, 2, 3, 4, 4],
            indices: &[1, 2, 2, 3],
            data: &[1.0, 4.0, 0.0, 10.0],
        };
        let tt = Timetable::build(g, &[], &[], &[], &[0], &[], &[]).unwrap();
        let mut sc = TdScratch::new(g.n());
        // The direct arc settles 2 at time 4 before node 1 is taken from the queue.
        let options = PairOptions {
            estimate: Some(&|v| if v == 1 { 10.0 } else { 0.0 }),
            ..PairOptions::default()
        };
        for cap in [None, Some(1)] {
            let clock = ClockOptions {
                departure: 0.0,
                max_boardings: cap,
                min_transfer_min: 0.0,
            };
            let expected = (11.0, vec![0, 1, 2, 3]);
            for policy in [&options, &PairOptions::default()] {
                assert_eq!(
                    shortest_pair(g, &tt, 0, 3, 15.0, clock, policy, &mut sc),
                    expected
                );
                assert_eq!(
                    shortest_pair(g, &tt, 0, 3, 10.0, clock, policy, &mut sc),
                    (f32::INFINITY, vec![])
                );
            }
        }
    }

    #[test]
    fn pair_uses_prefix_time_and_boardings_and_respects_avoid_sets() {
        let data = line();
        let g = graph(&data);
        let tt = timetable(g);
        let mut sc = TdScratch::new(g.n());
        let mut clock = ClockOptions {
            departure: 2.0,
            max_boardings: Some(2),
            min_transfer_min: 5.0,
        };
        let mut options = PairOptions {
            initial: Some([Some((10.0, 1)), None]),
            ..PairOptions::default()
        };
        // Reaching the platform at 10 after a previous boarding requires waiting until trip 22.
        assert_eq!(
            shortest_pair(g, &tt, 1, 4, f32::INFINITY, clock, &options, &mut sc),
            (24.0, vec![1, 2, 3, 4])
        );
        let unreachable = (f32::INFINITY, vec![]);
        clock.max_boardings = Some(1);
        assert_eq!(
            shortest_pair(g, &tt, 1, 4, 30.0, clock, &options, &mut sc),
            unreachable
        );
        clock.max_boardings = Some(2);
        let avoid_nodes = HashSet::from([2]);
        let avoid_arcs = HashSet::from([(2, 3)]);
        options.avoid_nodes = Some(&avoid_nodes);
        assert_eq!(
            shortest_pair(g, &tt, 1, 4, 30.0, clock, &options, &mut sc),
            unreachable
        );
        options.avoid_nodes = None;
        options.avoid_arcs = Some(&avoid_arcs);
        assert_eq!(
            shortest_pair(g, &tt, 1, 4, 30.0, clock, &options, &mut sc),
            unreachable
        );
    }

    #[test]
    fn pair_penalty_delays_the_scheduled_arrival() {
        let data = line();
        let g = graph(&data);
        let tt = timetable(g);
        let mut sc = TdScratch::new(g.n());
        let clock = ClockOptions {
            departure: 2.0,
            max_boardings: None,
            min_transfer_min: 0.0,
        };
        let options = PairOptions {
            penalties: Some(&[0.0, 0.0, 3.0, 0.0]),
            ..PairOptions::default()
        };
        // The trip still leaves at minute 12, and its arrival at minute 16 is delayed to 19.
        assert_eq!(
            shortest_pair(g, &tt, 0, 4, 30.0, clock, &options, &mut sc),
            (17.0, vec![0, 1, 2, 3, 4])
        );
    }

    #[test]
    fn waits_for_the_next_trip() {
        let p = line();
        let g = graph(&p);
        let tt = timetable(g);
        let mut sc = None;
        // Leave home at 2: at A at 5, trip of 12, at B at 16.
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[4],
            f32::INFINITY,
            ClockOptions {
                departure: 2.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.nodes, vec![4]);
        assert_eq!(c.dist, vec![14.0]);
        // Leave home at 19: at A at 22, the trip of 22 is caught.
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[4],
            f32::INFINITY,
            ClockOptions {
                departure: 19.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.dist, vec![7.0]);
        // After the last trip B is not reached.
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[4],
            f32::INFINITY,
            ClockOptions {
                departure: 20.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert!(c.nodes.is_empty());
    }

    #[test]
    fn boarding_waits_for_the_departure() {
        let p = line();
        let g = graph(&p);
        let tt = timetable(g);
        let mut sc = None;
        // At A at 5: the route-stop node is reached when the trip of 12 leaves, as on the static graph.
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[],
            f32::INFINITY,
            ClockOptions {
                departure: 2.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.nodes, vec![0, 1, 2, 3, 4]);
        assert_eq!(c.dist, vec![0.0, 3.0, 10.0, 14.0, 14.0]);
        // Boarding towards a node with no departures (3 -> 4 taken as boarding here) leads nowhere.
        let end = Timetable::build(
            g,
            &[1, 2, 3],
            &[2, 3, 4],
            &[BOARD_WAIT, 0, BOARD_WAIT],
            &[0, 3],
            &[22.0, 2.0, 12.0],
            &[26.0, 6.0, 16.0],
        )
        .unwrap();
        let (c, _) = search(
            g,
            &end,
            &[0],
            &[4],
            f32::INFINITY,
            ClockOptions {
                departure: 2.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert!(c.nodes.is_empty());
        // A free boarding arc (reversed graphs) reaches the route-stop node at once.
        let free =
            Timetable::build(g, &[1, 2], &[2, 3], &[BOARD, 0], &[0, 1], &[12.0], &[16.0]).unwrap();
        let (c, _) = search(
            g,
            &free,
            &[0],
            &[2],
            f32::INFINITY,
            ClockOptions {
                departure: 2.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.dist, vec![3.0]);
    }

    #[test]
    fn cutoff_and_boarding_limit() {
        let p = line();
        let g = graph(&p);
        let tt = timetable(g);
        let mut sc = None;
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[4],
            13.0,
            ClockOptions {
                departure: 2.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert!(c.nodes.is_empty());
        let (c, routes) = search(
            g,
            &tt,
            &[0],
            &[],
            f32::INFINITY,
            ClockOptions {
                departure: 2.0,
                max_boardings: Some(0),
                min_transfer_min: 0.0,
            },
            true,
            &mut sc,
        );
        assert_eq!(c.nodes, vec![0, 1]);
        assert!(c.parents.is_empty());
        assert_eq!(routes, Some((vec![0, 0, 1], vec![0, 1, 3])));
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[],
            f32::INFINITY,
            ClockOptions {
                departure: 2.0,
                max_boardings: Some(1),
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.nodes, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn overtaking_keeps_the_earliest_arrival() {
        let p = line();
        let g = graph(&p);
        // An express leaves at 12 and arrives at 13; a slow trip leaves at 10 and arrives at 20.
        let tt = Timetable::build(
            g,
            &[1, 2],
            &[2, 3],
            &[BOARD_WAIT, 0],
            &[0, 2],
            &[10.0, 12.0],
            &[20.0, 13.0],
        )
        .unwrap();
        let mut sc = None;
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[3],
            f32::INFINITY,
            ClockOptions {
                departure: 6.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.dist, vec![7.0]);
    }

    /// Two lines: X from platform 0 to platform 3 (fast, needs a transfer at platform 3 to line Y), and a
    /// direct but slower line Z from platform 0 to platform 6.
    #[test]
    fn fewer_boardings_are_kept_when_later() {
        // Nodes: 0 platform P, 1 route X at P, 2 route X at Q, 3 platform Q, 4 route Y at Q,
        // 5 route Y at R, 6 platform R, 7 route Z at P, 8 route Z at R.
        let indptr = vec![0, 2, 3, 4, 5, 6, 7, 7, 8, 9];
        let indices = vec![1, 7, 2, 3, 4, 5, 6, 8, 6];
        let data = vec![0.0f32; 9];
        let g = Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        // Segments: 0 X P->Q, 1 Y Q->R, 2 Z P->R.
        let tt = Timetable::build(
            g,
            &[0, 0, 3, 1, 4, 7],
            &[1, 7, 4, 2, 5, 8],
            &[BOARD, BOARD, BOARD, 0, 1, 2],
            &[0, 1, 2, 3],
            &[0.0, 5.0, 0.0],
            &[5.0, 10.0, 15.0],
        )
        .unwrap();
        let mut sc = None;
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[6],
            f32::INFINITY,
            ClockOptions {
                departure: 0.0,
                max_boardings: None,
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.dist, vec![10.0]);
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[6],
            f32::INFINITY,
            ClockOptions {
                departure: 0.0,
                max_boardings: Some(1),
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.dist, vec![15.0]);
        let (c, _) = search(
            g,
            &tt,
            &[0],
            &[6],
            f32::INFINITY,
            ClockOptions {
                departure: 0.0,
                max_boardings: Some(2),
                min_transfer_min: 0.0,
            },
            false,
            &mut sc,
        );
        assert_eq!(c.dist, vec![10.0]);
    }

    #[test]
    fn build_rejects_bad_input() {
        let p = line();
        let g = graph(&p);
        assert!(Timetable::build(g, &[0], &[2], &[BOARD], &[0], &[], &[]).is_err());
        assert!(Timetable::build(g, &[1, 1], &[2, 2], &[BOARD, BOARD], &[0], &[], &[]).is_ok());
        assert!(Timetable::build(g, &[2, 2], &[3, 3], &[0, 0], &[0, 1], &[5.0], &[6.0]).is_err());
        // A segment without trips is never taken.
        let empty = Timetable::build(g, &[2], &[3], &[0], &[0, 0], &[], &[]).unwrap();
        assert_eq!(empty.arrival(0, 0.0), f32::INFINITY);
        assert!(Timetable::build(g, &[2], &[3], &[0], &[0, 1], &[5.0], &[4.0]).is_err());
        assert!(Timetable::build(g, &[2], &[3], &[1], &[0, 1], &[5.0], &[6.0]).is_err());
    }
}
