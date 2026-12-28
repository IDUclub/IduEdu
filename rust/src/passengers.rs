//! Destination-based loading of scheduled vehicle legs.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap as StdHashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::mem;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::csr::Csr;
use crate::timetable::{Timetable, BOARD_WAIT, STATIC};

const LANES: usize = 8;
const NONE: usize = usize::MAX;
const INF: f32 = f32::INFINITY;
type Costs = [f32; LANES];
type People = [f64; LANES];
type HashMap<K, V> = StdHashMap<K, V, BuildHasherDefault<IntegerHasher>>;

#[derive(Default)]
struct IntegerHasher(u64);

impl Hasher for IntegerHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
    fn write_i64(&mut self, value: i64) {
        self.write_u64(value as u64);
    }
    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }
    fn write_i32(&mut self, value: i32) {
        self.write_u32(value as u32);
    }
}

pub(crate) struct Schedule<'a> {
    pub departures: &'a [f32],
    pub arrivals: &'a [f32],
    pub next_leg: &'a [i32],
    pub pattern: &'a [i32],
    pub origins: &'a [i32],
    pub destinations: &'a [i32],
    pub max_walk: f32,
}

pub(crate) struct Rows<'a> {
    pub origin: &'a [u32],
    pub departure: &'a [f32],
    pub destination: &'a [u32],
    pub flow: &'a [f64],
}

pub(crate) struct Prices<'a> {
    pub feel: &'a [f32],
    pub share: &'a [f32],
    pub hope: &'a [f32],
    pub wait_weight: f32,
    pub walk_weight: f32,
    pub transfer_price: f32,
    pub min_transfer: f32,
    pub tolerance: f32,
    pub cutoff: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct Period {
    pub start: f64,
    pub minutes: f64,
    pub count: usize,
}

impl Period {
    fn column(self, time: f64) -> usize {
        (((time - self.start) / self.minutes) as usize).min(self.count - 1)
    }

    fn quarter(self, time: f64) -> i64 {
        ((time - self.start) / self.minutes * 4.0).floor() as i64
    }
}

#[derive(Clone, Copy)]
struct Leg {
    input: usize,
    dep: f32,
    arr: f32,
    next: usize,
    pattern: usize,
    line: usize,
    line_pos: usize,
    arc: usize,
    group: usize,
    exit: Option<(usize, f32)>,
}

#[derive(Default)]
struct Departures {
    legs: Vec<usize>,
    base: f64,
    buckets: Vec<usize>,
}

impl Departures {
    fn index(&mut self, legs: &[Leg]) {
        let Some((&first, &last)) = self.legs.first().zip(self.legs.last()) else {
            return;
        };
        self.base = f64::from(legs[first].dep).floor();
        let width = (f64::from(legs[last].dep).floor() - self.base) as usize;
        // Fall back to binary search when a sparse timetable spans an unusually long time.
        if width > 4096.max(self.legs.len().saturating_mul(4)) {
            return;
        }
        let mut pos = 0;
        self.buckets = (0..=width)
            .map(|minute| {
                while pos < self.legs.len()
                    && f64::from(legs[self.legs[pos]].dep) < self.base + minute as f64
                {
                    pos += 1;
                }
                pos
            })
            .collect();
    }

    fn first(&self, legs: &[Leg], time: f32, after: usize) -> usize {
        let after = if after == NONE { 0 } else { after + 1 };
        if self.buckets.is_empty() {
            return self
                .legs
                .partition_point(|&leg| leg < after || legs[leg].dep < time);
        }
        let minute = (f64::from(time).floor() - self.base) as usize;
        let Some(&start) = self.buckets.get(minute) else {
            return self.legs.len();
        };
        let end = self
            .buckets
            .get(minute + 1)
            .copied()
            .unwrap_or(self.legs.len());
        start + self.legs[start..end].partition_point(|&leg| leg < after || legs[leg].dep < time)
    }
}

#[derive(Default)]
struct Line {
    departures: Departures,
    stops: Vec<(usize, usize)>,
}

struct Stop {
    place: usize,
    lines: Vec<usize>,
    departures: Departures,
    merged: usize,
}

#[derive(Clone, Copy)]
struct FootArc {
    node: usize,
    arc: usize,
    minutes: f32,
}

#[derive(Clone, Copy)]
struct Label(f32, usize);

impl PartialEq for Label {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Label {}

impl PartialOrd for Label {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Label {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| other.1.cmp(&self.1))
    }
}

struct FootSearch {
    distance: Vec<f32>,
    next: Vec<Option<FootArc>>,
    touched: Vec<usize>,
    heap: BinaryHeap<Label>,
}

impl FootSearch {
    fn new(n: usize) -> Self {
        Self {
            distance: vec![INF; n],
            next: vec![None; n],
            touched: Vec::new(),
            heap: BinaryHeap::new(),
        }
    }

    fn run(
        &mut self,
        edges: &[Vec<FootArc>],
        source: usize,
        limit: f32,
        mut visit: impl FnMut(usize, f32) -> bool,
    ) {
        for node in self.touched.drain(..) {
            self.distance[node] = INF;
            self.next[node] = None;
        }
        self.distance[source] = 0.0;
        self.touched.push(source);
        self.heap.push(Label(0.0, source));
        while let Some(Label(cost, node)) = self.heap.pop() {
            if cost > self.distance[node] {
                continue;
            }
            if !visit(node, cost) {
                self.heap.clear();
                break;
            }
            for &edge in &edges[node] {
                let next = cost + edge.minutes;
                if next <= limit && next < self.distance[edge.node] {
                    if self.distance[edge.node].is_infinite() {
                        self.touched.push(edge.node);
                    }
                    self.distance[edge.node] = next;
                    self.next[edge.node] = Some(FootArc { node, ..edge });
                    self.heap.push(Label(next, edge.node));
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct StopWalk {
    stop: usize,
    minutes: f32,
}

#[derive(Clone, Copy)]
struct StopOption {
    merged: u32,
    stop: u32,
    cost: f32,
    prefix: f32,
    ready: f32,
}

#[derive(Default)]
struct SeedBatch {
    order: Vec<usize>,
    starts: Vec<(usize, Range<usize>)>,
}

struct Seeds {
    origin: Vec<u32>,
    departure: Vec<f32>,
    destination: Vec<u32>,
    places: Vec<(usize, f32)>,
    batches: Vec<SeedBatch>,
}

type StopPlans = Arc<Vec<Vec<StopOption>>>;
type EndPlans = Arc<Vec<Vec<EndOption>>>;

#[derive(Clone, Copy)]
struct EndOption {
    merged: u32,
    prefix: f32,
}

#[derive(Default)]
struct Plans {
    seeds: Option<Arc<Seeds>>,
    starts: Option<([f32; 2], StopPlans)>,
    ends: Option<([f32; 4], EndPlans)>,
}

pub(crate) struct Network {
    legs: Vec<Leg>,
    lines: Vec<Line>,
    stops: Vec<Stop>,
    merged_len: usize,
    origins: Vec<usize>,
    destinations: Vec<usize>,
    places: Vec<usize>,
    walks: Vec<Vec<StopWalk>>,
    direct: Vec<f32>,
    reverse: Vec<Vec<FootArc>>,
    n_arcs: usize,
    n_patterns: usize,
    plans: Mutex<Plans>,
}

fn distinct_nodes(nodes: &[i32], n: usize) -> bool {
    let mut seen = HashSet::new();
    nodes
        .iter()
        .all(|&node| (node as usize) < n && seen.insert(node))
}

fn place(node: usize, index: &mut [usize], places: &mut Vec<usize>) -> usize {
    if index[node] == NONE {
        index[node] = places.len();
        places.push(node);
    }
    index[node]
}

impl Network {
    pub(crate) fn new(g: Csr<'_>, tt: &Timetable, s: Schedule<'_>) -> Result<Self, String> {
        let n = g.n();
        let count = tt.deps.len();
        if count > i32::MAX as usize {
            return Err("too many legs for int32 leg indices".into());
        }
        if [
            s.departures.len(),
            s.arrivals.len(),
            s.next_leg.len(),
            s.pattern.len(),
        ]
        .iter()
        .any(|&len| len != count)
        {
            return Err("leg arrays must match the number of timetable departures".into());
        }
        if !distinct_nodes(s.origins, n) || !distinct_nodes(s.destinations, n) {
            return Err("origins and destinations must each contain distinct graph nodes".into());
        }
        if s.max_walk.is_nan() || s.max_walk < 0.0 {
            return Err("max_walk must be non-negative".into());
        }
        let mut prev = vec![NONE; count];
        for i in 0..count {
            let (dep, arr, next) = (s.departures[i], s.arrivals[i], s.next_leg[i]);
            if !dep.is_finite() || !arr.is_finite() || arr < dep || dep != tt.deps[i] {
                return Err("leg times must match timetable departures and have finite arrival >= departure".into());
            }
            if next != -1 {
                let j = next as usize;
                if j >= count || s.departures[j] < arr || prev[j] != NONE {
                    return Err(
                        "next_leg must leave after arrival and have a unique predecessor".into(),
                    );
                }
                prev[j] = i;
            }
        }
        let mut position = vec![0; count];
        let mut visited = 0;
        for (head, &before) in prev.iter().enumerate() {
            if before != NONE {
                continue;
            }
            let mut i = head as i32;
            let mut pos = 0;
            while i != -1 {
                position[i as usize] = pos;
                pos += 1;
                visited += 1;
                i = s.next_leg[i as usize];
            }
        }
        if visited != count {
            return Err("next_leg must not contain a cycle".into());
        }
        let mut order: Vec<_> = (0..count).collect();
        order.sort_unstable_by(|&a, &b| {
            s.departures[a]
                .partial_cmp(&s.departures[b])
                .unwrap()
                .then_with(|| s.arrivals[a].partial_cmp(&s.arrivals[b]).unwrap())
                .then_with(|| position[a].cmp(&position[b]))
                .then_with(|| a.cmp(&b))
        });
        let mut global = vec![0; count];
        for (i, &input) in order.iter().enumerate() {
            global[input] = i;
        }

        let mut forward = vec![Vec::new(); n];
        let mut reverse = vec![Vec::new(); n];
        let mut segments = vec![None; tt.seg_off.len() - 1];
        let mut line_index = vec![NONE; n];
        let mut stop_index = vec![NONE; n];
        let mut place_index = vec![NONE; n];
        let mut lines: Vec<Line> = Vec::new();
        let mut stops: Vec<Stop> = Vec::new();
        let mut places = Vec::new();
        for u in 0..n {
            for arc in g.indptr[u] as usize..g.indptr[u + 1] as usize {
                let v = g.indices[arc] as usize;
                let minutes = g.data[arc];
                match tt.arc_kind[arc] {
                    STATIC => {
                        if minutes.is_nan() || minutes < 0.0 {
                            return Err("static arc minutes must be non-negative".into());
                        }
                        forward[u].push(FootArc {
                            node: v,
                            arc,
                            minutes,
                        });
                        reverse[v].push(FootArc {
                            node: u,
                            arc,
                            minutes,
                        });
                    }
                    BOARD_WAIT => {
                        if stop_index[u] == NONE {
                            stop_index[u] = stops.len();
                            stops.push(Stop {
                                place: place(u, &mut place_index, &mut places),
                                lines: Vec::new(),
                                departures: Departures::default(),
                                merged: 0,
                            });
                        }
                        let stop = stop_index[u];
                        let line = line_at(v, &mut line_index, &mut lines);
                        if lines[line]
                            .stops
                            .last()
                            .is_none_or(|&(last, _)| last != stop)
                        {
                            lines[line].stops.push((stop, arc));
                            stops[stop].lines.push(line);
                        }
                    }
                    segment if segment >= 0 => {
                        if segments[segment as usize].replace((u, v, arc)).is_some() {
                            return Err("each timetable segment must belong to one arc".into());
                        }
                        line_at(u, &mut line_index, &mut lines);
                    }
                    _ => return Err("passengers requires a forward timetable".into()),
                }
            }
        }
        let mut input_segment = vec![0; count];
        for (segment, bounds) in tt.seg_off.windows(2).enumerate() {
            if bounds[0] != bounds[1] && segments[segment].is_none() {
                return Err("every segment with departures must have a graph arc".into());
            }
            input_segment[bounds[0]..bounds[1]].fill(segment);
        }
        let mut legs = Vec::with_capacity(count);
        let mut patterns = HashMap::default();
        for (i, input) in order.into_iter().enumerate() {
            let (u, v, arc) = segments[input_segment[input]].unwrap();
            let next = if s.next_leg[input] == -1 {
                NONE
            } else {
                global[s.next_leg[input] as usize]
            };
            if next != NONE && next <= i {
                return Err("next_leg must follow its predecessor in time order".into());
            }
            let (node, exit) = match forward[v].as_slice() {
                [edge] => (edge.node, Some((edge.arc, edge.minutes))),
                _ => (v, None),
            };
            let line = line_index[u];
            let line_pos = lines[line].departures.legs.len();
            lines[line].departures.legs.push(i);
            for &(stop, _) in &lines[line].stops {
                stops[stop].departures.legs.push(i);
            }
            let n_patterns = patterns.len();
            let pattern = *patterns.entry(s.pattern[input]).or_insert(n_patterns);
            legs.push(Leg {
                input,
                dep: s.departures[input],
                arr: s.arrivals[input],
                next,
                pattern,
                line,
                line_pos,
                arc,
                group: place(node, &mut place_index, &mut places),
                exit,
            });
        }
        let mut merged_len = 0;
        for stop in &mut stops {
            stop.departures.index(&legs);
            stop.merged = merged_len;
            merged_len += stop.departures.legs.len();
        }
        for line in &mut lines {
            line.departures.index(&legs);
        }
        let origins: Vec<_> = s
            .origins
            .iter()
            .map(|&node| place(node as usize, &mut place_index, &mut places))
            .collect();
        let destinations: Vec<_> = s.destinations.iter().map(|&node| node as usize).collect();
        let mut walk_start = vec![false; places.len()];
        for &start in origins.iter().chain(legs.iter().map(|leg| &leg.group)) {
            walk_start[start] = true;
        }
        let walks = places
            .par_iter()
            .zip(walk_start)
            .map_init(
                || FootSearch::new(n),
                |search, (&node, needed)| {
                    let mut found = Vec::new();
                    if !needed {
                        return found;
                    }
                    search.run(&forward, node, s.max_walk, |v, minutes| {
                        if stop_index[v] != NONE {
                            found.push(StopWalk {
                                stop: stop_index[v],
                                minutes,
                            });
                        }
                        true
                    });
                    found
                },
            )
            .collect();
        let len = destinations
            .len()
            .checked_mul(places.len())
            .filter(|&len| len <= isize::MAX as usize / mem::size_of::<f32>())
            .ok_or("too many walking distances")?;
        let mut direct = vec![INF; len];
        if !places.is_empty() {
            direct
                .par_chunks_mut(places.len() * LANES)
                .enumerate()
                .for_each_init(
                    || FootSearch::new(n),
                    |search, (batch, distances)| {
                        let lanes = distances.len() / places.len();
                        for (lane, &node) in destinations
                            .iter()
                            .skip(batch * LANES)
                            .take(LANES)
                            .enumerate()
                        {
                            search.run(&reverse, node, s.max_walk, |v, minutes| {
                                if place_index[v] != NONE {
                                    distances[place_index[v] * lanes + lane] = minutes;
                                }
                                true
                            });
                        }
                    },
                );
        }
        Ok(Self {
            legs,
            lines,
            stops,
            merged_len,
            origins,
            destinations,
            places,
            walks,
            direct,
            reverse,
            n_arcs: g.indices.len(),
            n_patterns: patterns.len(),
            plans: Mutex::default(),
        })
    }
}

fn line_at(node: usize, index: &mut [usize], lines: &mut Vec<Line>) -> usize {
    if index[node] == NONE {
        index[node] = lines.len();
        lines.push(Line::default());
    }
    index[node]
}

// Suffix costs are relative to the first departure in the suffix.
fn weighted(weight: f32, minutes: f32) -> f32 {
    if !minutes.is_finite() {
        INF
    } else if minutes == 0.0 {
        0.0
    } else {
        weight * minutes
    }
}

#[derive(Clone, Copy)]
enum Action {
    Stay(usize),
    Walk(f32),
    Board {
        leg: usize,
        pattern: usize,
        stop: usize,
    },
}

#[derive(Clone, Copy)]
struct OptionCost {
    action: Action,
    value: f32,
}

#[derive(Clone, Copy)]
enum Event {
    Start { place: usize, time: f32 },
    End(usize),
    Refused(usize),
}

#[derive(Clone, Copy)]
struct Context {
    place: usize,
    time: f32,
    offset: f32,
    after: usize,
}

#[derive(Clone, Copy, Default)]
struct Outcome {
    served: f64,
    minutes: f64,
    boardings: f64,
}

impl Outcome {
    fn add(&mut self, other: Self, fraction: f64, minutes: f64, boardings: f64) {
        self.served += fraction * other.served;
        self.minutes += fraction * (other.minutes + other.served * minutes);
        self.boardings += fraction * (other.boardings + other.served * boardings);
    }
}

type Moves = HashMap<(usize, usize), f64>;
type WalkKey = (usize, usize, i64);
type WalkBins = HashMap<WalkKey, (f64, f64)>;

#[derive(Default)]
struct Ledger {
    moves: Moves,
    arcs: HashMap<usize, f64>,
    walks: WalkBins,
    rows: Vec<(usize, Outcome)>,
}

impl Ledger {
    fn arc(&mut self, period: Period, arc: usize, time: f32, flow: f64) {
        if flow > 0.0 {
            *self
                .arcs
                .entry(arc * period.count + period.column(f64::from(time)))
                .or_default() += flow;
        }
    }

    fn walk(&mut self, period: Period, start: usize, end: usize, time: f64, flow: f64) {
        if flow > 0.0 && start != end {
            let (amount, mean) = self
                .walks
                .entry((start, end, period.quarter(time)))
                .or_default();
            *amount += flow;
            *mean += (time - *mean) * (flow / *amount);
        }
    }
}

const SUM_UNITS: f64 = (1u64 << 60) as f64;

struct LegTape {
    leg: usize,
    lane: usize,
    end: Range<usize>,
    refused: Range<usize>,
}

struct RowTape {
    event: Event,
    rows: Range<usize>,
    choices: [Range<usize>; LANES],
}

struct Worker {
    ride: Vec<Costs>,
    target: Vec<[u32; LANES]>,
    line_min: Vec<Costs>,
    merged: Vec<Costs>,
    want: Vec<People>,
    aboard: Vec<People>,
    cursor: Vec<usize>,
    choices: [Vec<OptionCost>; LANES],
    fallback: [Vec<OptionCost>; LANES],
    patterns: Vec<usize>,
    touched_patterns: Vec<usize>,
    selected: Vec<(Action, f64)>,
    tape: Vec<(Action, f64)>,
    leg_tape: Vec<LegTape>,
    row_tape: Vec<RowTape>,
    outcomes: HashMap<(usize, usize), (Outcome, Outcome)>,
    sums: Vec<[u64; 4]>,
}

impl Worker {
    fn new(net: &Network) -> Self {
        let n = net.legs.len();
        Self {
            ride: vec![[INF; LANES]; n],
            target: vec![[0; LANES]; n],
            line_min: vec![[INF; LANES]; n],
            merged: vec![[INF; LANES]; net.merged_len],
            want: vec![[0.0; LANES]; n],
            aboard: vec![[0.0; LANES]; n],
            cursor: vec![0; net.stops.len()],
            choices: std::array::from_fn(|_| Vec::new()),
            fallback: std::array::from_fn(|_| Vec::new()),
            patterns: vec![NONE; net.n_patterns],
            touched_patterns: Vec::new(),
            selected: Vec::new(),
            tape: Vec::new(),
            leg_tape: Vec::new(),
            row_tape: Vec::new(),
            outcomes: HashMap::default(),
            sums: vec![[0; 4]; n],
        }
    }
}

struct Batch<'a> {
    net: &'a Network,
    prices: &'a Prices<'a>,
    feel: &'a [f32],
    share: &'a [f32],
    /// The part of the people that is expected to get in: it decides where they go.
    hope: &'a [f32],
    period: Period,
    detailed: bool,
    direct: &'a [f32],
    destinations: &'a [usize],
    ends: Option<&'a [Vec<EndOption>]>,
    total: f64,
}

fn add_people(slot: &mut f64, flow: f64) {
    // Negative zero marks a detailed query with no passengers.
    *slot = if *slot == 0.0 && flow == 0.0 {
        -0.0
    } else {
        *slot + flow
    };
}

fn has_people(flow: f64) -> bool {
    flow != 0.0 || flow.is_sign_negative()
}

impl Worker {
    fn select(&mut self, lane: usize, tolerance: f32, cutoff: f32) {
        self.selected.clear();
        let choices = &mut self.choices[lane];
        if let [only] = choices.as_slice() {
            if only.value <= cutoff {
                self.selected.push((only.action, 1.0));
            }
            return;
        }
        let best = choices
            .iter()
            .fold(INF, |best, option| best.min(option.value));
        if !best.is_finite() || best > cutoff {
            return;
        }
        if tolerance == 0.0 {
            let first = choices.iter().find(|option| option.value == best).unwrap();
            self.selected.push((first.action, 1.0));
            return;
        }
        for i in 0..choices.len() {
            let Action::Board { pattern, .. } = choices[i].action else {
                continue;
            };
            let first = self.patterns[pattern];
            if first == NONE {
                self.patterns[pattern] = i;
                self.touched_patterns.push(pattern);
                continue;
            }
            if choices[i].value < choices[first].value {
                choices[first] = choices[i];
            }
            choices[i].value = INF;
        }
        for pattern in self.touched_patterns.drain(..) {
            self.patterns[pattern] = NONE;
        }
        let mut total = 0.0;
        for &option in choices.iter() {
            if option.value.is_finite() {
                let weight = if tolerance.is_infinite() {
                    1.0
                } else {
                    f64::from(tolerance) - (f64::from(option.value) - f64::from(best))
                };
                if weight > 0.0 {
                    self.selected.push((option.action, weight));
                    total += weight;
                }
            }
        }
        for (_, weight) in &mut self.selected {
            *weight /= total;
        }
    }
}

impl Batch<'_> {
    fn distribute(
        &self,
        w: &mut Worker,
        ledger: &mut Ledger,
        event: Event,
        lane: usize,
        flow: f64,
    ) -> (Range<usize>, f64) {
        let cutoff = if matches!(event, Event::Start { .. }) {
            self.prices.cutoff
        } else {
            INF
        };
        w.select(lane, self.prices.tolerance, cutoff);
        let start = w.tape.len();
        let mut off = if matches!(event, Event::End(_)) && w.selected.is_empty() {
            flow
        } else {
            0.0
        };
        if let Some(context) = self.context(event) {
            let from = self.net.places[context.place];
            let time = f64::from(context.time) + f64::from(context.offset);
            for &(action, fraction) in &w.selected {
                let people = flow * fraction;
                match action {
                    Action::Stay(leg) => add_people(&mut w.aboard[leg][lane], people),
                    Action::Walk(_) => {
                        off += people;
                        if self.detailed {
                            ledger.walk(self.period, from, self.destinations[lane], time, people);
                        }
                    }
                    Action::Board { leg, stop, .. } => {
                        off += people;
                        add_people(&mut w.want[leg][lane], people);
                        if let Event::Refused(i) = event {
                            if people > 0.0 {
                                let key = (self.net.legs[i].input, self.net.legs[leg].input);
                                *ledger.moves.entry(key).or_default() += people;
                            }
                        }
                        if self.detailed {
                            let target = self.net.legs[leg];
                            let arc = self.net.lines[target.line]
                                .stops
                                .iter()
                                .find(|&&(q, _)| q == stop)
                                .unwrap()
                                .1;
                            ledger.arc(
                                self.period,
                                arc,
                                target.dep,
                                people * f64::from(self.share[leg]),
                            );
                            ledger.walk(
                                self.period,
                                from,
                                self.net.places[self.net.stops[stop].place],
                                time,
                                people,
                            );
                        }
                    }
                }
                if self.detailed {
                    w.tape.push((action, fraction));
                }
            }
        }
        (start..w.tape.len(), off)
    }

    fn seed(
        &self,
        w: &mut Worker,
        rows: &Rows<'_>,
        seeds: &Seeds,
        index: usize,
        starts: Option<&[Vec<StopOption>]>,
        ledger: &mut Ledger,
    ) {
        let batch = &seeds.batches[index];
        for (start, range) in &batch.starts {
            let (place, time) = seeds.places[*start];
            let mut people = [0.0; LANES];
            let mut active = [false; LANES];
            for &row in &batch.order[range.clone()] {
                let lane = rows.destination[row] as usize % LANES;
                people[lane] += rows.flow[row];
                active[lane] |= rows.flow[row] > 0.0 || self.detailed;
            }
            if !active.iter().any(|x| *x) {
                continue;
            }
            let event = Event::Start { place, time };
            self.options(
                w,
                event,
                active,
                starts.map(|items| items[*start].as_slice()),
            );
            let mut choices = std::array::from_fn(|_| 0..0);
            for lane in 0..LANES {
                if active[lane] {
                    choices[lane] = self.distribute(w, ledger, event, lane, people[lane]).0;
                }
            }
            if self.detailed {
                w.row_tape.push(RowTape {
                    event,
                    rows: range.clone(),
                    choices,
                });
            }
        }
    }

    fn forward(&self, w: &mut Worker, ledger: &mut Ledger) {
        for (i, &leg) in self.net.legs.iter().enumerate() {
            let active =
                (0..LANES).any(|lane| has_people(w.want[i][lane]) || has_people(w.aboard[i][lane]));
            if !active {
                continue;
            }
            let want = mem::take(&mut w.want[i]);
            let aboard = mem::take(&mut w.aboard[i]);
            let share = f64::from(self.share[i]);
            let boarded = want.map(|flow| flow * share);
            let refused: People = std::array::from_fn(|lane| (want[lane] - boarded[lane]).max(0.0));
            let riders: People = std::array::from_fn(|lane| aboard[lane] + boarded[lane]);
            let end_active = std::array::from_fn(|lane| {
                has_people(aboard[lane]) || (share > 0.0 && has_people(want[lane]))
            });
            let refused_active = std::array::from_fn(|lane| share < 1.0 && has_people(want[lane]));
            let mut ends: [_; LANES] = std::array::from_fn(|_| 0..0);
            let mut refusals: [_; LANES] = std::array::from_fn(|_| 0..0);
            let mut off = 0.0;
            if end_active.iter().any(|&active| active) {
                let event = Event::End(i);
                self.options(w, event, end_active, None);
                for lane in 0..LANES {
                    if end_active[lane] {
                        let (tape, amount) = self.distribute(w, ledger, event, lane, riders[lane]);
                        ends[lane] = tape;
                        off += amount;
                    }
                }
            }
            if refused_active.iter().any(|&active| active) {
                let event = Event::Refused(i);
                self.options(w, event, refused_active, None);
                for lane in 0..LANES {
                    if refused_active[lane] {
                        refusals[lane] = self.distribute(w, ledger, event, lane, refused[lane]).0;
                    }
                }
            }
            let total: f64 = riders.iter().sum();
            if self.total > 0.0 {
                let values = [total, boarded.iter().sum(), refused.iter().sum(), off];
                for (sum, value) in w.sums[i].iter_mut().zip(values) {
                    *sum += (value / self.total * SUM_UNITS).round() as u64;
                }
            }
            if self.detailed {
                ledger.arc(self.period, leg.arc, leg.dep, total);
                if let Some((arc, _)) = leg.exit {
                    ledger.arc(self.period, arc, leg.arr, off);
                }
                for (lane, (end, refused)) in ends.into_iter().zip(refusals).enumerate() {
                    if end_active[lane] || refused_active[lane] {
                        w.leg_tape.push(LegTape {
                            leg: i,
                            lane,
                            end,
                            refused,
                        });
                    }
                }
            }
        }
    }

    fn outcome(&self, w: &Worker, event: Event, lane: usize, range: Range<usize>) -> Outcome {
        let mut result = Outcome::default();
        let Some(context) = self.context(event) else {
            return result;
        };
        for &(action, fraction) in &w.tape[range] {
            match action {
                Action::Walk(minutes) => result.add(
                    Outcome {
                        served: 1.0,
                        ..Outcome::default()
                    },
                    fraction,
                    f64::from(minutes) + f64::from(context.offset),
                    0.0,
                ),
                Action::Board { leg, .. } => {
                    let target = w.outcomes[&(leg, lane)].1;
                    result.add(
                        target,
                        fraction,
                        f64::from(self.net.legs[leg].dep) - f64::from(context.time),
                        0.0,
                    );
                }
                Action::Stay(leg) => {
                    let target = w.outcomes[&(leg, lane)].0;
                    result.add(
                        target,
                        fraction,
                        f64::from(self.net.legs[leg].arr) - f64::from(context.time),
                        0.0,
                    );
                }
            }
        }
        result
    }

    fn replay(&self, w: &mut Worker, ledger: &mut Ledger, rows: &Rows<'_>, order: &[usize]) {
        for tape in w.leg_tape.iter().rev() {
            let end = self.outcome(w, Event::End(tape.leg), tape.lane, tape.end.clone());
            let mut want =
                self.outcome(w, Event::Refused(tape.leg), tape.lane, tape.refused.clone());
            let share = f64::from(self.share[tape.leg]);
            want.served *= 1.0 - share;
            want.minutes *= 1.0 - share;
            want.boardings *= 1.0 - share;
            let leg = self.net.legs[tape.leg];
            want.add(end, share, f64::from(leg.arr) - f64::from(leg.dep), 1.0);
            w.outcomes.insert((tape.leg, tape.lane), (end, want));
        }
        for tape in &w.row_tape {
            let outcomes: [Outcome; LANES] = std::array::from_fn(|lane| {
                self.outcome(w, tape.event, lane, tape.choices[lane].clone())
            });
            for &row in &order[tape.rows.clone()] {
                ledger
                    .rows
                    .push((row, outcomes[rows.destination[row] as usize % LANES]));
            }
        }
        w.outcomes.clear();
        w.tape.clear();
        w.leg_tape.clear();
        w.row_tape.clear();
    }
}

pub(crate) type MoveArrays = (Vec<i32>, Vec<i32>, Vec<f64>);

pub(crate) struct Details {
    pub served: Vec<f64>,
    pub cost: Vec<f64>,
    pub boardings: Vec<f64>,
    pub arcs: Vec<f64>,
}

pub(crate) struct Loads {
    pub riders: Vec<f64>,
    pub boarded: Vec<f64>,
    pub refused: Vec<f64>,
    pub alighted: Vec<f64>,
    pub moves: MoveArrays,
    pub details: Option<Details>,
}

impl Network {
    fn seeds(&self, rows: &Rows<'_>) -> Arc<Seeds> {
        let mut cache = self.plans.lock().unwrap();
        if let Some(seeds) = &cache.seeds {
            if seeds.origin == rows.origin
                && seeds.departure == rows.departure
                && seeds.destination == rows.destination
            {
                return Arc::clone(seeds);
            }
        }
        let mut batches: Vec<_> = (0..self.destinations.len().div_ceil(LANES))
            .map(|_| SeedBatch::default())
            .collect();
        for (row, &dest) in rows.destination.iter().enumerate() {
            batches[dest as usize / LANES].order.push(row);
        }
        batches.par_iter_mut().for_each(|batch| {
            batch.order.sort_unstable_by(|&a, &b| {
                rows.origin[a]
                    .cmp(&rows.origin[b])
                    .then_with(|| rows.departure[a].total_cmp(&rows.departure[b]))
                    .then_with(|| a.cmp(&b))
            });
        });
        let mut index = HashMap::default();
        let mut places = Vec::new();
        for batch in &mut batches {
            let mut start = 0;
            while start < batch.order.len() {
                let row = batch.order[start];
                let origin = rows.origin[row];
                let time = rows.departure[row];
                let key = (origin, if time == 0.0 { 0 } else { time.to_bits() });
                let id = *index.entry(key).or_insert_with(|| {
                    places.push((self.origins[origin as usize], time));
                    places.len() - 1
                });
                let mut end = start + 1;
                while let Some(&row) = batch.order.get(end) {
                    if rows.origin[row] != origin || rows.departure[row] != time {
                        break;
                    }
                    end += 1;
                }
                batch.starts.push((id, start..end));
                start = end;
            }
        }
        let seeds = Arc::new(Seeds {
            origin: rows.origin.to_vec(),
            departure: rows.departure.to_vec(),
            destination: rows.destination.to_vec(),
            places,
            batches,
        });
        cache.seeds = Some(Arc::clone(&seeds));
        cache.starts = None;
        seeds
    }

    fn stop_options(&self, context: Context, prices: &Prices<'_>) -> Vec<StopOption> {
        let mut result = Vec::with_capacity(self.walks[context.place].len());
        for walk in &self.walks[context.place] {
            let minutes = context.offset + walk.minutes;
            let cost = weighted(prices.walk_weight, minutes);
            if !cost.is_finite() {
                break;
            }
            let ready = context.time + minutes;
            let stop = &self.stops[walk.stop];
            let pos = stop.departures.first(&self.legs, ready, context.after);
            if let Some(&first) = stop.departures.legs.get(pos) {
                let prefix = cost + weighted(prices.wait_weight, self.legs[first].dep - ready);
                if prefix.is_finite() {
                    result.push(StopOption {
                        merged: (stop.merged + pos) as u32,
                        stop: walk.stop as u32,
                        cost,
                        prefix,
                        ready,
                    });
                }
            }
        }
        result
    }

    fn stop_plans(
        &self,
        seeds: &Arc<Seeds>,
        prices: &Prices<'_>,
    ) -> (Option<StopPlans>, Option<EndPlans>) {
        if self.merged_len > u32::MAX as usize {
            return (None, None);
        }
        let mut cache = self.plans.lock().unwrap();
        let start_key = [prices.walk_weight, prices.wait_weight];
        let end_key = [
            prices.walk_weight,
            prices.wait_weight,
            prices.transfer_price,
            prices.min_transfer,
        ];
        let same_rows = cache
            .seeds
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, seeds));
        let starts = cache
            .starts
            .as_ref()
            .filter(|(key, _)| same_rows && *key == start_key)
            .map(|(_, plan)| Arc::clone(plan))
            .or_else(|| {
                let cells = seeds
                    .places
                    .iter()
                    .map(|(place, _)| self.walks[*place].len())
                    .sum::<usize>();
                if cells > 8_000_000 {
                    return None;
                }
                let plans = Arc::new(
                    seeds
                        .places
                        .par_iter()
                        .map(|&(place, time)| {
                            self.stop_options(
                                Context {
                                    place,
                                    time,
                                    offset: 0.0,
                                    after: NONE,
                                },
                                prices,
                            )
                        })
                        .collect(),
                );
                if same_rows {
                    cache.starts = Some((start_key, Arc::clone(&plans)));
                }
                Some(plans)
            });
        let ends = cache
            .ends
            .as_ref()
            .filter(|(key, _)| *key == end_key)
            .map(|(_, plan)| Arc::clone(plan))
            .or_else(|| {
                let cells = self
                    .legs
                    .iter()
                    .map(|leg| self.walks[leg.group].len())
                    .sum::<usize>();
                if cells > 90_000_000 {
                    return None;
                }
                let plans = Arc::new(
                    self.legs
                        .par_iter()
                        .enumerate()
                        .map(|(after, leg)| {
                            let offset = leg.exit.map_or(0.0, |(_, minutes)| minutes);
                            self.walks[leg.group]
                                .iter()
                                .map(|walk| {
                                    let stop = &self.stops[walk.stop];
                                    let minutes = offset + walk.minutes;
                                    let ready = leg.arr + minutes;
                                    let pos = stop.departures.first(
                                        &self.legs,
                                        ready + prices.min_transfer,
                                        after,
                                    );
                                    if let Some(&first) = stop.departures.legs.get(pos) {
                                        let cost = weighted(prices.walk_weight, minutes)
                                            + prices.transfer_price;
                                        let prefix = cost
                                            + weighted(
                                                prices.wait_weight,
                                                self.legs[first].dep - ready,
                                            );
                                        EndOption {
                                            merged: (stop.merged + pos) as u32,
                                            prefix,
                                        }
                                    } else {
                                        EndOption {
                                            merged: 0,
                                            prefix: INF,
                                        }
                                    }
                                })
                                .collect()
                        })
                        .collect(),
                );
                cache.ends = Some((end_key, Arc::clone(&plans)));
                Some(plans)
            });
        (starts, ends)
    }

    pub(crate) fn n_arcs(&self) -> usize {
        self.n_arcs
    }

    pub(crate) fn load(
        &self,
        rows: Rows<'_>,
        prices: Prices<'_>,
        period: Period,
        detailed: bool,
    ) -> Result<Loads, String> {
        let n = self.legs.len();
        if prices.feel.len() != n
            || prices.share.len() != n
            || prices.hope.len() != n
            || prices.feel.iter().any(|&x| x.is_nan() || x < 0.0)
            || [prices.share, prices.hope]
                .iter()
                .any(|part| part.iter().any(|x| !(0.0..=1.0).contains(x)))
        {
            return Err(
                "feel, share and hope need one non-negative value per leg, with share at most 1"
                    .into(),
            );
        }
        if [
            prices.wait_weight,
            prices.walk_weight,
            prices.transfer_price,
            prices.min_transfer,
            prices.tolerance,
            prices.cutoff,
        ]
        .iter()
        .any(|&value| value.is_nan() || value < 0.0)
        {
            return Err(
                "weights, transfer settings, tolerance and cutoff must be non-negative".into(),
            );
        }
        let n_rows = rows.flow.len();
        if [
            rows.origin.len(),
            rows.departure.len(),
            rows.destination.len(),
        ]
        .iter()
        .any(|&len| len != n_rows)
        {
            return Err("row arrays must have the same length".into());
        }
        if rows
            .origin
            .iter()
            .any(|&i| i as usize >= self.origins.len())
            || rows
                .destination
                .iter()
                .any(|&i| i as usize >= self.destinations.len())
            || rows.departure.iter().any(|t| !t.is_finite())
            || rows
                .flow
                .iter()
                .any(|&flow| !flow.is_finite() || flow < 0.0)
        {
            return Err(
                "rows must contain valid indices, finite departures and finite non-negative flows"
                    .into(),
            );
        }
        let total: f64 = rows.flow.iter().sum();
        if !total.is_finite() {
            return Err("total row flow must be finite".into());
        }
        let arc_cells = self
            .n_arcs
            .checked_mul(period.count)
            .filter(|&n| n <= isize::MAX as usize / 8);
        if !(period.start.is_finite()
            && period.minutes.is_finite()
            && period.minutes > 0.0
            && period.count > 0)
            || arc_cells.is_none()
        {
            return Err("period must be (finite start, positive minutes, positive count) with a valid arc shape".into());
        }

        let feel: Vec<_> = self.legs.iter().map(|leg| prices.feel[leg.input]).collect();
        let share: Vec<_> = self
            .legs
            .iter()
            .map(|leg| prices.share[leg.input])
            .collect();
        let hope: Vec<_> = self.legs.iter().map(|leg| prices.hope[leg.input]).collect();
        let seeds = self.seeds(&rows);
        let (starts, ends) = self.stop_plans(&seeds, &prices);
        let active: Vec<_> = seeds
            .batches
            .iter()
            .enumerate()
            .filter(|(_, batch)| !batch.order.is_empty())
            .collect();
        // Choice records are sparse. Leave extra space for them in detailed loads.
        let lane_bytes = 3 * 4 + 2 * 8 + if detailed { 12 } else { 0 };
        let worker_bytes = n
            .saturating_mul(LANES * lane_bytes + mem::size_of::<[u64; 4]>())
            .saturating_add(self.merged_len.saturating_mul(LANES * 4));
        let worker_limit = (3_000_000_000 / worker_bytes.max(1)).max(1);
        let width = rayon::current_num_threads()
            .min(worker_limit)
            .min(active.len())
            .max(1);
        let mut workers: Vec<_> = (0..width).map(|_| None).collect();
        let mut moves = Moves::default();
        let mut walks = WalkBins::default();
        let mut details = detailed.then(|| Details {
            served: vec![0.0; n_rows],
            cost: vec![f64::INFINITY; n_rows],
            boardings: vec![0.0; n_rows],
            arcs: vec![0.0; arc_cells.unwrap()],
        });
        // Limit pending detailed ledgers but let workers take another batch as soon as they finish.
        let pending = width * if detailed { 2 } else { 8 };
        for wave in active.chunks(pending) {
            let next = AtomicUsize::new(0);
            let ledgers: Vec<_> = (0..wave.len()).map(|_| OnceLock::new()).collect();
            workers.par_iter_mut().for_each(|worker| loop {
                let job = next.fetch_add(1, Relaxed);
                let Some(&(batch, seed_batch)) = wave.get(job) else {
                    break;
                };
                let start = batch * LANES;
                let columns = start..(start + LANES).min(self.destinations.len());
                let stride = self.places.len() * LANES;
                let batch = Batch {
                    net: self,
                    prices: &prices,
                    feel: &feel,
                    share: &share,
                    hope: &hope,
                    period,
                    detailed,
                    total,
                    destinations: &self.destinations[columns],
                    ends: ends.as_deref().map(Vec::as_slice),
                    direct: &self.direct
                        [batch * stride..((batch + 1) * stride).min(self.direct.len())],
                };
                let w = worker.get_or_insert_with(|| Worker::new(self));
                let mut ledger = Ledger::default();
                batch.backward(w);
                batch.seed(
                    w,
                    &rows,
                    &seeds,
                    start / LANES,
                    starts.as_deref().map(Vec::as_slice),
                    &mut ledger,
                );
                batch.forward(w, &mut ledger);
                if detailed {
                    batch.replay(w, &mut ledger, &rows, &seed_batch.order);
                }
                let placed = ledgers[job].set(ledger);
                debug_assert!(placed.is_ok());
            });
            // Merge batches in destination order, independent of which worker ran them.
            for ledger in ledgers.into_iter().map(|entry| entry.into_inner().unwrap()) {
                for (key, flow) in ledger.moves {
                    *moves.entry(key).or_default() += flow;
                }
                if let Some(details) = details.as_mut() {
                    for (key, flow) in ledger.arcs {
                        details.arcs[key] += flow;
                    }
                    for (key, (flow, time)) in ledger.walks {
                        let (amount, mean) = walks.entry(key).or_default();
                        *amount += flow;
                        *mean += (time - *mean) * (flow / *amount);
                    }
                    for (row, outcome) in ledger.rows {
                        details.served[row] = outcome.served.clamp(0.0, 1.0);
                        if outcome.served > 0.0 {
                            details.cost[row] = outcome.minutes / outcome.served;
                            details.boardings[row] = outcome.boardings / outcome.served;
                        }
                    }
                }
            }
        }
        let mut sums = vec![[0; 4]; n];
        for worker in workers.into_iter().flatten() {
            for (output, values) in sums.iter_mut().zip(worker.sums) {
                for (sum, value) in output.iter_mut().zip(values) {
                    *sum += value;
                }
            }
        }
        if let Some(details) = details.as_mut() {
            self.trace_walks(walks, period, &mut details.arcs);
        }
        let mut result = Loads {
            riders: Vec::with_capacity(n),
            boarded: Vec::with_capacity(n),
            refused: Vec::with_capacity(n),
            alighted: Vec::with_capacity(n),
            moves: (Vec::new(), Vec::new(), Vec::new()),
            details,
        };
        for values in [
            &mut result.riders,
            &mut result.boarded,
            &mut result.refused,
            &mut result.alighted,
        ] {
            values.resize(n, 0.0);
        }
        for (leg, sum) in self.legs.iter().zip(sums) {
            let [riders, boarded, refused, alighted] = sum.map(|s| s as f64 / SUM_UNITS * total);
            result.riders[leg.input] = riders;
            result.boarded[leg.input] = boarded;
            result.refused[leg.input] = refused;
            result.alighted[leg.input] = alighted;
        }
        let mut moves: Vec<_> = moves.into_iter().collect();
        moves.sort_unstable_by_key(|&(key, _)| key);
        for ((from, to), flow) in moves {
            result.moves.0.push(from as i32);
            result.moves.1.push(to as i32);
            result.moves.2.push(flow);
        }
        Ok(result)
    }

    fn trace_walks(&self, bins: WalkBins, period: Period, arcs: &mut [f64]) {
        let mut bins: Vec<_> = bins.into_iter().collect();
        bins.sort_unstable_by_key(|&((start, end, quarter), _)| (end, start, quarter));
        let groups: Vec<_> = bins.chunk_by(|a, b| (a.0).1 == (b.0).1).collect();
        let scratch = || (FootSearch::new(self.reverse.len()), HashSet::new());
        if groups.len() < 512 {
            let mut scratch = scratch();
            for group in groups {
                self.trace_group(group, period, &mut scratch, |index, flow| {
                    arcs[index] += flow
                });
            }
            return;
        }
        let paths: Vec<_> = groups
            .par_iter()
            .map_init(scratch, |scratch, group| {
                let mut loads = HashMap::<usize, f64>::default();
                self.trace_group(group, period, scratch, |index, flow| {
                    *loads.entry(index).or_default() += flow;
                });
                loads
            })
            .collect();
        for path in paths {
            for (index, flow) in path {
                arcs[index] += flow;
            }
        }
    }

    fn trace_group(
        &self,
        group: &[(WalkKey, (f64, f64))],
        period: Period,
        (search, starts): &mut (FootSearch, HashSet<usize>),
        mut add: impl FnMut(usize, f64),
    ) {
        let ((_, end, _), _) = group[0];
        starts.extend(group.iter().map(|&((start, _, _), _)| start));
        search.run(&self.reverse, end, INF, |node, _| {
            starts.remove(&node);
            !starts.is_empty()
        });
        starts.clear();
        for &((mut node, _, _), (flow, mut time)) in group {
            while node != end {
                let Some(edge) = search.next[node] else {
                    break;
                };
                add(edge.arc * period.count + period.column(time), flow);
                time += f64::from(edge.minutes);
                node = edge.node;
            }
        }
    }
}

pub(crate) struct Fit<'a> {
    pub riders: &'a [f64],
    pub boarded: &'a [f64],
    pub refused: &'a [f64],
    pub moves: (&'a [i32], &'a [i32], &'a [f64]),
    pub alighted: &'a [f64],
    pub room: &'a [f64],
    pub share: &'a [f32],
}

impl Network {
    pub(crate) fn fit_shares(&self, fit: Fit<'_>) -> Result<Vec<f32>, String> {
        let n = self.legs.len();
        let finite = [fit.riders, fit.boarded, fit.refused, fit.alighted];
        if finite
            .iter()
            .any(|values| values.len() != n || values.iter().any(|&x| !x.is_finite() || x < 0.0))
            || fit.room.len() != n
            || fit.room.iter().any(|&x| x.is_nan() || x < 0.0)
            || fit.share.len() != n
            || fit.share.iter().any(|x| !(0.0..=1.0).contains(x))
        {
            return Err(
                "fit arrays must have one non-negative value per leg and valid room and share"
                    .into(),
            );
        }
        let (from, to, flow) = fit.moves;
        if from.len() != to.len() || from.len() != flow.len() {
            return Err("move arrays must have the same length".into());
        }
        let mut global = vec![0; n];
        for (i, leg) in self.legs.iter().enumerate() {
            global[leg.input] = i;
        }
        let mut incoming = vec![0.0; n];
        let mut outgoing = vec![Vec::new(); n];
        let mut moved = vec![0.0; n];
        for ((&from, &to), &amount) in from.iter().zip(to).zip(flow) {
            if from as usize >= n || to as usize >= n || !amount.is_finite() || amount < 0.0 {
                return Err(
                    "moves must hold valid leg indices and finite non-negative flows".into(),
                );
            }
            let (i, j) = (global[from as usize], global[to as usize]);
            if i >= j {
                return Err("moves must go to a later leg".into());
            }
            if amount > 0.0 {
                incoming[j] += amount;
                moved[i] += amount;
                outgoing[i].push((j, amount));
            }
        }
        let mut result = vec![1.0; n];
        let mut carry = vec![0.0; n];
        let mut retry = vec![0.0; n];
        for (i, leg) in self.legs.iter().enumerate() {
            let input = leg.input;
            let new = (fit.boarded[input] + fit.refused[input] - incoming[i]).max(0.0);
            let queue = new + retry[i];
            let stay = if fit.riders[input] > 0.0 {
                (1.0 - fit.alighted[input] / fit.riders[input]).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let boarded = (fit.room[input] - carry[i]).max(0.0).min(queue);
            if queue > 0.0 {
                result[input] = (boarded / queue) as f32;
            }
            if leg.next != NONE {
                carry[leg.next] = (carry[i] + boarded) * stay;
            }
            let refused = queue - boarded;
            if moved[i] > 0.0 {
                for &(target, flow) in &outgoing[i] {
                    retry[target] += refused * (flow / moved[i]);
                }
            } else if let Some(&target) = self.lines[leg.line].departures.legs.get(leg.line_pos + 1)
            {
                retry[target] += refused;
            }
        }
        Ok(result)
    }
}

impl Batch<'_> {
    fn direct_minutes(&self, place: usize, lane: usize) -> f32 {
        let lanes = self.destinations.len();
        if lane < lanes {
            self.direct[place * lanes + lane]
        } else {
            INF
        }
    }

    fn walk_value(&self, place: usize, offset: f32, lane: usize) -> f32 {
        weighted(
            self.prices.walk_weight,
            offset + self.direct_minutes(place, lane),
        )
    }

    fn stay(&self, leg: Leg, w: &Worker) -> Costs {
        if leg.next == NONE {
            return [INF; LANES];
        }
        let wait = weighted(self.feel[leg.next], self.net.legs[leg.next].dep - leg.arr);
        w.ride[leg.next].map(|cost| wait + cost)
    }

    #[inline(always)]
    fn continuation(&self, w: &Worker, i: usize, leg: Leg) -> Costs {
        let offset = leg.exit.map_or(0.0, |(_, minutes)| minutes);
        let stay = self.stay(leg, w);
        let lanes = self.destinations.len();
        let mut best = std::array::from_fn(|lane| {
            if lane < lanes {
                stay[lane].min(self.walk_value(leg.group, offset, lane))
            } else {
                0.0
            }
        });
        if let Some(plans) = self.ends {
            let walks = &self.net.walks[leg.group];
            for (block, chunk) in plans[i].chunks(4).enumerate() {
                let lower = weighted(self.prices.walk_weight, offset + walks[block * 4].minutes)
                    + self.prices.transfer_price;
                if best.iter().all(|&cost| lower >= cost) {
                    break;
                }
                for plan in chunk {
                    if !plan.prefix.is_finite() {
                        continue;
                    }
                    let values = w.merged[plan.merged as usize];
                    for lane in 0..LANES {
                        let cost = plan.prefix + values[lane];
                        if cost < best[lane] {
                            best[lane] = cost;
                        }
                    }
                }
            }
            return best;
        }
        let p = self.prices;
        for walk in &self.net.walks[leg.group] {
            let minutes = offset + walk.minutes;
            let walk_cost = weighted(p.walk_weight, minutes) + p.transfer_price;
            if best[..lanes].iter().all(|&cost| walk_cost >= cost) {
                break;
            }
            let ready = leg.arr + minutes;
            let stop = &self.net.stops[walk.stop];
            let pos = stop
                .departures
                .first(&self.net.legs, ready + p.min_transfer, i);
            if let Some(&first) = stop.departures.legs.get(pos) {
                let prefix = walk_cost + weighted(p.wait_weight, self.net.legs[first].dep - ready);
                let values = w.merged[stop.merged + pos];
                for lane in 0..LANES {
                    best[lane] = best[lane].min(prefix + values[lane]);
                }
            }
        }
        best
    }

    fn backward(&self, w: &mut Worker) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // The feature check ensures the worker can execute AVX2 instructions.
            unsafe { self.backward_avx2(w) };
            return;
        }
        self.backward_impl(w);
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn backward_avx2(&self, w: &mut Worker) {
        self.backward_impl(w);
    }

    #[inline(always)]
    fn backward_impl(&self, w: &mut Worker) {
        let net = self.net;
        let wait = self.prices.wait_weight;
        for (cursor, stop) in w.cursor.iter_mut().zip(&net.stops) {
            *cursor = stop.departures.legs.len();
        }
        for (i, &leg) in net.legs.iter().enumerate().rev() {
            let continuation = self.continuation(w, i, leg);
            let paid = weighted(self.feel[i], leg.arr - leg.dep);
            let ride = continuation.map(|cost| paid + cost);
            w.ride[i] = ride;
            let line = &net.lines[leg.line];
            let share = self.hope[i];
            let mut board = ride;
            if share < 1.0 {
                if let Some(&(q, _)) = line.stops.first() {
                    let stop = &net.stops[q];
                    let j = w.cursor[q];
                    let later = if let Some(&later) = stop.departures.legs.get(j) {
                        let delay = weighted(wait, net.legs[later].dep - leg.dep);
                        w.merged[stop.merged + j].map(|cost| cost + delay)
                    } else {
                        [INF; LANES]
                    };
                    for lane in 0..LANES {
                        let refused = later[lane]
                            .min(self.walk_value(stop.place, 0.0, lane))
                            .min(ride[lane] + 120.0);
                        board[lane] = if share == 0.0 {
                            refused
                        } else {
                            share * ride[lane] + (1.0 - share) * refused
                        };
                    }
                }
            }
            let mut minimum = board;
            let mut target = [i as u32; LANES];
            if let Some(&next) = line.departures.legs.get(leg.line_pos + 1) {
                let delay = weighted(wait, net.legs[next].dep - leg.dep);
                for lane in 0..LANES {
                    let later = delay + w.line_min[next][lane];
                    if later < board[lane] || (later == board[lane] && share == 0.0) {
                        minimum[lane] = later;
                        target[lane] = w.target[next][lane];
                    }
                }
            }
            w.line_min[i] = minimum;
            w.target[i] = target;
            for &(q, _) in &line.stops {
                let stop = &net.stops[q];
                let j = w.cursor[q] - 1;
                w.cursor[q] = j;
                w.merged[stop.merged + j] = if let Some(&next) = stop.departures.legs.get(j + 1) {
                    let delay = weighted(wait, net.legs[next].dep - leg.dep);
                    std::array::from_fn(|lane| {
                        board[lane].min(delay + w.merged[stop.merged + j + 1][lane])
                    })
                } else {
                    board
                };
            }
        }
    }

    fn context(&self, event: Event) -> Option<Context> {
        match event {
            Event::Start { place, time } => Some(Context {
                place,
                time,
                offset: 0.0,
                after: NONE,
            }),
            Event::End(i) => {
                let leg = self.net.legs[i];
                Some(Context {
                    place: leg.group,
                    time: leg.arr,
                    offset: leg.exit.map_or(0.0, |(_, minutes)| minutes),
                    after: i,
                })
            }
            Event::Refused(i) => {
                let leg = self.net.legs[i];
                let &(stop, _) = self.net.lines[leg.line].stops.first()?;
                Some(Context {
                    place: self.net.stops[stop].place,
                    time: leg.dep,
                    offset: 0.0,
                    after: i,
                })
            }
        }
    }

    fn options(
        &self,
        w: &mut Worker,
        event: Event,
        active: [bool; LANES],
        planned: Option<&[StopOption]>,
    ) {
        for choices in w.choices.iter_mut().chain(&mut w.fallback) {
            choices.clear();
        }
        let Some(context) = self.context(event) else {
            return;
        };
        let net = self.net;
        let transfer = match event {
            Event::End(i) => Some(net.legs[i].pattern),
            _ => None,
        };
        let stay = match event {
            Event::End(i) => self.stay(net.legs[i], w),
            _ => [INF; LANES],
        };
        let mut best = [INF; LANES];
        for lane in 0..LANES {
            if !active[lane] {
                continue;
            }
            if let Event::End(i) = event {
                if stay[lane].is_finite() {
                    w.choices[lane].push(OptionCost {
                        action: Action::Stay(net.legs[i].next),
                        value: stay[lane],
                    });
                }
            }
            let minutes = self.direct_minutes(context.place, lane);
            let value = self.walk_value(context.place, context.offset, lane);
            if value.is_finite() {
                w.choices[lane].push(OptionCost {
                    action: Action::Walk(minutes),
                    value,
                });
            }
            best[lane] = stay[lane].min(value);
        }
        let refused_walk;
        let end_plan = match event {
            Event::End(i) => self.ends.map(|plans| plans[i].as_slice()),
            _ => None,
        };
        let walks = if planned.is_some() || end_plan.is_some() {
            &[][..]
        } else if let Event::Refused(i) = event {
            refused_walk = [StopWalk {
                stop: net.lines[net.legs[i].line].stops[0].0,
                minutes: 0.0,
            }];
            &refused_walk[..]
        } else {
            &net.walks[context.place]
        };
        let p = self.prices;
        let (price, buffer) = if transfer.is_some() {
            (p.transfer_price, p.min_transfer)
        } else {
            (0.0, 0.0)
        };
        let lookups = walks.iter().filter_map(|walk| {
            let minutes = context.offset + walk.minutes;
            let cost = weighted(p.walk_weight, minutes) + price;
            let ready = context.time + minutes;
            let stop = &net.stops[walk.stop];
            let pos = stop
                .departures
                .first(&net.legs, ready + buffer, context.after);
            let &first = stop.departures.legs.get(pos)?;
            let prefix = cost + weighted(p.wait_weight, net.legs[first].dep - ready);
            Some((stop.merged + pos, walk.stop, cost, prefix, ready))
        });
        let end_lookups = end_plan
            .unwrap_or_default()
            .iter()
            .zip(&net.walks[context.place])
            .filter(|(plan, _)| plan.prefix.is_finite())
            .map(|(plan, walk)| {
                let minutes = context.offset + walk.minutes;
                (
                    plan.merged as usize,
                    walk.stop,
                    weighted(p.walk_weight, minutes) + price,
                    plan.prefix,
                    context.time + minutes,
                )
            });
        let planned = planned.unwrap_or_default().iter().map(|p| {
            (
                p.merged as usize,
                p.stop as usize,
                p.cost,
                p.prefix,
                p.ready,
            )
        });
        for (merged, q, cost, lower, ready) in planned.chain(end_lookups).chain(lookups) {
            if !cost.is_finite()
                || (0..LANES).all(|lane| !active[lane] || cost > best[lane] + p.tolerance)
            {
                break;
            }
            let stop = &net.stops[q];
            let possible: [bool; LANES] = std::array::from_fn(|lane| {
                let bound = lower + w.merged[merged][lane];
                active[lane] && bound.is_finite() && bound <= best[lane] + p.tolerance
            });
            if !possible.iter().any(|&yes| yes) {
                continue;
            }
            for &r in &stop.lines {
                let (first, prefix) = if stop.lines.len() == 1 {
                    (stop.departures.legs[merged - stop.merged], lower)
                } else {
                    let line = &net.lines[r];
                    let pos = line
                        .departures
                        .first(&net.legs, ready + buffer, context.after);
                    let Some(&first) = line.departures.legs.get(pos) else {
                        continue;
                    };
                    (
                        first,
                        cost + weighted(p.wait_weight, net.legs[first].dep - ready),
                    )
                };
                for lane in 0..LANES {
                    let value = prefix + w.line_min[first][lane];
                    if !possible[lane] || !value.is_finite() || value > best[lane] + p.tolerance {
                        continue;
                    }
                    let leg = w.target[first][lane] as usize;
                    let pattern = net.legs[leg].pattern;
                    let option = OptionCost {
                        action: Action::Board {
                            leg,
                            pattern,
                            stop: q,
                        },
                        value,
                    };
                    if transfer == Some(pattern) {
                        if !best[lane].is_finite() {
                            w.fallback[lane].push(option);
                        }
                    } else {
                        if p.tolerance == 0.0 {
                            if value >= best[lane] {
                                continue;
                            }
                            w.choices[lane].clear();
                        }
                        best[lane] = best[lane].min(value);
                        w.choices[lane].push(option);
                    }
                }
            }
        }
        for lane in 0..LANES {
            if w.choices[lane].is_empty() {
                mem::swap(&mut w.choices[lane], &mut w.fallback[lane]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timetable::{search, ClockOptions};

    struct Fixture {
        ptr: Vec<i32>,
        index: Vec<i32>,
        weight: Vec<f32>,
        tt: Timetable,
    }

    impl Fixture {
        fn new(
            n: usize,
            edges: &[(i32, i32, f32, i32)],
            offsets: &[i64],
            dep: &[f32],
            arr: &[f32],
        ) -> Self {
            let mut edges = edges.to_vec();
            edges.sort_unstable_by_key(|&(u, v, _, _)| (u, v));
            let mut ptr = vec![0; n + 1];
            for &(u, _, _, _) in &edges {
                ptr[u as usize + 1] += 1;
            }
            for i in 0..n {
                ptr[i + 1] += ptr[i];
            }
            let index: Vec<_> = edges.iter().map(|&(_, v, _, _)| v).collect();
            let weight: Vec<_> = edges.iter().map(|&(_, _, w, _)| w).collect();
            let mut special_u = Vec::new();
            let mut special_v = Vec::new();
            let mut kinds = Vec::new();
            for &(u, v, _, kind) in &edges {
                if kind != STATIC {
                    special_u.push(u);
                    special_v.push(v);
                    kinds.push(kind);
                }
            }
            let g = Csr {
                indptr: &ptr,
                indices: &index,
                data: &weight,
            };
            let tt =
                Timetable::build(g, &special_u, &special_v, &kinds, offsets, dep, arr).unwrap();
            Self {
                ptr,
                index,
                weight,
                tt,
            }
        }

        fn graph(&self) -> Csr<'_> {
            Csr {
                indptr: &self.ptr,
                indices: &self.index,
                data: &self.weight,
            }
        }

        fn network(
            &self,
            arr: &[f32],
            next: &[i32],
            pattern: &[i32],
            destinations: &[i32],
        ) -> Network {
            Network::new(
                self.graph(),
                &self.tt,
                Schedule {
                    departures: &self.tt.deps,
                    arrivals: arr,
                    next_leg: next,
                    pattern,
                    origins: &[0],
                    destinations,
                    max_walk: 100.0,
                },
            )
            .unwrap()
        }
    }

    const PERIOD: Period = Period {
        start: 0.0,
        minutes: 4.0,
        count: 5,
    };

    fn prices<'a>(feel: &'a [f32], share: &'a [f32]) -> Prices<'a> {
        Prices {
            feel,
            share,
            hope: share,
            walk_weight: 1.0,
            wait_weight: 1.0,
            transfer_price: 0.0,
            min_transfer: 0.0,
            tolerance: 0.0,
            cutoff: INF,
        }
    }

    fn close(x: f64, y: f64) {
        assert!((x - y).abs() < 1e-6, "{x} != {y}");
    }

    #[test]
    fn hand_calculated_transfer() {
        let edges = [
            (0, 1, 2.0, STATIC),
            (1, 2, 0.0, BOARD_WAIT),
            (2, 3, 0.0, 1),
            (3, 4, 1.0, STATIC),
            (4, 5, 0.0, BOARD_WAIT),
            (5, 6, 0.0, 0),
            (6, 7, 1.0, STATIC),
            (7, 8, 2.0, STATIC),
        ];
        let arr = [16.0, 8.0];
        let f = Fixture::new(9, &edges, &[0, 1, 2], &[12.0, 5.0], &arr);
        let net = f.network(&arr, &[-1; 2], &[1, 0], &[8]);
        let rows = || Rows {
            origin: &[0],
            departure: &[1.0],
            destination: &[0],
            flow: &[30.0],
        };
        let mut p = prices(&[1.0; 2], &[1.0; 2]);
        p.transfer_price = 7.0;
        p.min_transfer = 3.0;
        p.cutoff = 25.0;
        let load = net.load(rows(), p, PERIOD, true).unwrap();
        assert_eq!(load.riders, [30.0, 30.0]);
        assert_eq!(load.boarded, load.riders);
        assert_eq!(load.alighted, load.riders);
        assert_eq!(load.refused, [0.0; 2]);
        let detail = load.details.unwrap();
        assert_eq!(detail.served, [1.0]);
        assert_eq!(detail.cost, [18.0]);
        assert_eq!(detail.boardings, [2.0]);
        let expected = [0, 1, 1, 2, 3, 3, 4, 4];
        for (&column, arc) in expected.iter().zip(detail.arcs.chunks_exact(PERIOD.count)) {
            assert_eq!(arc[column], 30.0);
            assert_eq!(arc.iter().sum::<f64>(), 30.0);
        }
        let mut p = prices(&[1.0; 2], &[1.0; 2]);
        p.transfer_price = 7.0;
        p.cutoff = 24.0;
        assert_eq!(
            net.load(rows(), p, PERIOD, true)
                .unwrap()
                .details
                .unwrap()
                .served,
            [0.0]
        );
        let mut p = prices(&[1.0; 2], &[1.0; 2]);
        p.min_transfer = 3.01;
        assert_eq!(net.load(rows(), p, PERIOD, false).unwrap().riders, [0.0; 2]);
        let late = Rows {
            departure: &[3.01],
            ..rows()
        };
        let p = prices(&[1.0; 2], &[1.0; 2]);
        assert_eq!(net.load(late, p, PERIOD, false).unwrap().riders, [0.0; 2]);
        let p = prices(&[1.0; 2], &[1.0; 2]);
        assert_eq!(
            net.load(rows(), p, PERIOD, false).unwrap().riders,
            [30.0; 2]
        );
    }

    #[test]
    fn random_timetables_match_clock_search() {
        let edges = [
            (0, 1, 2.0, STATIC),
            (0, 8, 40.0, STATIC),
            (1, 2, 0.0, BOARD_WAIT),
            (2, 3, 0.0, 0),
            (3, 4, 1.0, STATIC),
            (3, 6, 0.0, 1),
            (4, 5, 0.0, BOARD_WAIT),
            (5, 6, 0.0, 2),
            (6, 7, 1.0, STATIC),
            (7, 8, 1.0, STATIC),
        ];
        let mut seed = 87u32;
        let mut random = |bound: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) % bound) as f32
        };
        let origins = [0; 24];
        let departures: Vec<_> = (0..24).rev().map(|i| i as f32).collect();
        for _ in 0..32 {
            let mut dep = [0.0; 9];
            let mut arr = [0.0; 9];
            for k in 0..3 {
                let base = (k * 12) as f32;
                dep[k] = base + 2.0 + random(3);
                arr[k] = dep[k] + 1.0 + random(3);
                dep[k + 3] = arr[k] + random(2);
                arr[k + 3] = dep[k + 3] + 5.0 + random(3);
                dep[k + 6] = base + 7.0 + random(3);
                arr[k + 6] = dep[k + 6] + 1.0 + random(4);
            }
            let f = Fixture::new(9, &edges, &[0, 3, 6, 9], &dep, &arr);
            let net = f.network(
                &arr,
                &[3, 4, 5, -1, -1, -1, -1, -1, -1],
                &[0, 0, 0, 0, 0, 0, 1, 1, 1],
                &[8],
            );
            for price in [0.0, 3.0, 8.0] {
                let mut p = prices(&[1.0; 9], &[1.0; 9]);
                p.transfer_price = price;
                let detail = net
                    .load(
                        Rows {
                            origin: &origins,
                            departure: &departures,
                            destination: &[0; 24],
                            flow: &[1.0; 24],
                        },
                        p,
                        PERIOD,
                        true,
                    )
                    .unwrap()
                    .details
                    .unwrap();
                for (i, &departure) in departures.iter().enumerate() {
                    let clock = |max_boardings| {
                        search(
                            f.graph(),
                            &f.tt,
                            &[0],
                            &[8],
                            INF,
                            ClockOptions {
                                departure,
                                max_boardings,
                                min_transfer_min: 0.0,
                            },
                            false,
                            &mut None,
                        )
                        .0
                        .dist[0]
                    };
                    let expected = if price == 0.0 {
                        clock(None)
                    } else {
                        (0u32..=4)
                            .map(|b| clock(Some(b)) + price * b.saturating_sub(1) as f32)
                            .fold(INF, f32::min)
                    };
                    assert_eq!(detail.served[i], 1.0);
                    close(
                        detail.cost[i] + f64::from(price) * (detail.boardings[i] - 1.0).max(0.0),
                        f64::from(expected),
                    );
                }
            }
        }
    }

    #[test]
    fn equal_time_legs_stay_aboard_in_vehicle_order() {
        let edges = [(0, 1, 0.0, BOARD_WAIT), (1, 2, 0.0, 1), (2, 3, 0.0, 0)];
        let arr = [5.0, 5.0];
        let f = Fixture::new(4, &edges, &[0, 1, 2], &[5.0; 2], &arr);
        let net = f.network(&arr, &[-1, 0], &[0; 2], &[3]);
        let load = net
            .load(
                Rows {
                    origin: &[0],
                    departure: &[1.0],
                    destination: &[0],
                    flow: &[4.0],
                },
                prices(&[1.0; 2], &[1.0; 2]),
                PERIOD,
                true,
            )
            .unwrap();
        assert_eq!(load.riders, [4.0, 4.0]);
        assert_eq!(load.boarded, [0.0, 4.0]);
        assert_eq!(load.alighted, [4.0, 0.0]);
        let details = load.details.unwrap();
        assert_eq!(details.served, [1.0]);
        assert_eq!(details.cost, [4.0]);
        assert_eq!(details.boardings, [1.0]);
    }

    #[test]
    fn walks_use_the_flow_weighted_clock_in_each_quarter() {
        let edges = [(0, 1, 3.5, STATIC), (1, 2, 1.0, STATIC)];
        let f = Fixture::new(3, &edges, &[0], &[], &[]);
        let net = f.network(&[], &[], &[], &[2]);
        let details = net
            .load(
                Rows {
                    origin: &[0, 0, 0],
                    departure: &[0.1, 0.9, 0.0],
                    destination: &[0, 0, 0],
                    flow: &[1.0, 3.0, 0.0],
                },
                prices(&[], &[]),
                PERIOD,
                true,
            )
            .unwrap()
            .details
            .unwrap();
        assert_eq!(details.served, [1.0; 3]);
        assert_eq!(details.cost, [4.5; 3]);
        assert_eq!(details.boardings, [0.0; 3]);
        assert_eq!(
            details.arcs,
            [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn tolerance_splits_by_pattern() {
        let edges = [
            (0, 1, 0.0, BOARD_WAIT),
            (0, 2, 0.0, BOARD_WAIT),
            (0, 3, 0.0, BOARD_WAIT),
            (1, 4, 0.0, 0),
            (2, 4, 0.0, 1),
            (3, 4, 0.0, 2),
        ];
        let arr = [6.0, 7.0, 8.0];
        let f = Fixture::new(5, &edges, &[0, 1, 2, 3], &[0.0; 3], &arr);
        let net = f.network(&arr, &[-1; 3], &[0, 0, 1], &[4]);
        let mut p = prices(&[1.0; 3], &[1.0; 3]);
        p.tolerance = 4.0;
        let load = net
            .load(
                Rows {
                    origin: &[0],
                    departure: &[0.0],
                    destination: &[0],
                    flow: &[60.0],
                },
                p,
                PERIOD,
                true,
            )
            .unwrap();
        for (&actual, expected) in load.riders.iter().zip([40.0, 0.0, 20.0]) {
            close(actual, expected);
        }
        close(load.details.unwrap().cost[0], 20.0 / 3.0);
    }

    #[test]
    fn refusals_fit_places_and_conserve_across_batches() {
        let mut edges = vec![(0, 1, 0.0, BOARD_WAIT), (1, 2, 0.0, 0)];
        edges.extend((3..20).map(|node| (2, node, 1.0, STATIC)));
        let arr = [6.0, 9.0, 12.0];
        let f = Fixture::new(20, &edges, &[0, 3], &[2.0, 5.0, 8.0], &arr);
        let destinations: Vec<_> = (3..20).collect();
        let net = f.network(&arr, &[-1; 3], &[0; 3], &destinations);
        let row_dest: Vec<_> = (0..17).rev().collect();
        let run = |share: &[f32], threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    net.load(
                        Rows {
                            origin: &[0; 17],
                            departure: &[0.0; 17],
                            destination: &row_dest,
                            flow: &[10.0; 17],
                        },
                        prices(&[1.0; 3], share),
                        PERIOD,
                        true,
                    )
                    .unwrap()
                })
        };
        let mut share = vec![1.0; 3];
        for _ in 0..3 {
            let load = run(&share, 1);
            share = net
                .fit_shares(Fit {
                    riders: &load.riders,
                    boarded: &load.boarded,
                    refused: &load.refused,
                    moves: (&load.moves.0, &load.moves.1, &load.moves.2),
                    alighted: &load.alighted,
                    room: &[85.0, 42.5, 21.25],
                    share: &share,
                })
                .unwrap();
        }
        assert_eq!(share, [0.5; 3]);
        let serial = run(&share, 1);
        let parallel = run(&share, 4);
        assert_eq!(serial.riders, parallel.riders);
        assert_eq!(serial.boarded, parallel.boarded);
        assert_eq!(serial.alighted, parallel.alighted);
        assert_eq!(serial.refused, parallel.refused);
        assert_eq!(serial.moves, parallel.moves);
        assert_eq!(serial.moves, (vec![0, 1], vec![1, 2], vec![85.0, 42.5]));
        assert_eq!(serial.riders, serial.alighted);
        assert_eq!(serial.riders, [85.0, 42.5, 21.25]);
        let details = serial.details.unwrap();
        let other = parallel.details.unwrap();
        assert_eq!(details.served, other.served);
        assert_eq!(details.cost, other.cost);
        assert_eq!(details.boardings, other.boardings);
        assert_eq!(details.arcs, other.arcs);
        assert_eq!(details.served, [0.875; 17]);
        close(
            details.served.iter().map(|f| f * 10.0).sum(),
            serial.alighted.iter().sum(),
        );
        assert_eq!(details.boardings, [1.0; 17]);
        close(
            details.cost[0],
            (7.0 * 0.5 + 10.0 * 0.25 + 13.0 * 0.125) / 0.875,
        );
    }
}
