//! Yen and penalty routes on the same clock as the point-to-point search.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use rayon::prelude::*;

use crate::csr::Csr;
use crate::penalty::Alternative;
use crate::timetable::{
    advance, shortest_pair, ClockOptions, PairOptions, State, TdScratch, Timetable,
};

fn arc_index(g: Csr, u: i32, v: i32) -> usize {
    let (cols, _) = g.row(u as usize);
    g.indptr[u as usize] as usize + cols.iter().position(|&col| col == v).unwrap()
}

fn prefixes(g: Csr, tt: &Timetable, clock: ClockOptions, route: &[i32]) -> Vec<[Option<State>; 2]> {
    let mut states = [Some((clock.departure, 0)), None];
    let mut out = vec![states];
    for edge in route.windows(2) {
        let arc = arc_index(g, edge[0], edge[1]);
        states = advance(
            tt,
            clock,
            tt.arc_kind[arc],
            edge[1] as usize,
            g.data[arc],
            states,
        );
        out.push(states);
    }
    out
}

fn elapsed(clock: ClockOptions, states: [Option<State>; 2]) -> f32 {
    states
        .into_iter()
        .flatten()
        .map(|(t, _)| t - clock.departure)
        .fold(f32::INFINITY, f32::min)
}

fn erase_loops(route: Vec<i32>) -> Vec<i32> {
    let mut positions = HashMap::new();
    let mut simple = Vec::with_capacity(route.len());
    for node in route {
        if let Some(&i) = positions.get(&node) {
            for removed in simple.drain(i + 1..) {
                positions.remove(&removed);
            }
        } else {
            positions.insert(node, simple.len());
            simple.push(node);
        }
    }
    simple
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn k_shortest(
    g: Csr,
    tt: &Timetable,
    source: i32,
    k: usize,
    cutoff: f32,
    clock: ClockOptions,
    search: impl Fn(i32, &PairOptions) -> (f32, Vec<i32>) + Sync,
) -> Vec<(f32, Vec<i32>)> {
    if k == 0 {
        return Vec::new();
    }
    let (cost, route) = search(source, &PairOptions::default());
    if !cost.is_finite() {
        return Vec::new();
    }
    // On a buffered reverse search a label can revisit a node after closing boarding.
    // Removing that cycle keeps the earlier clock and permits at least the same continuations.
    let route = erase_loops(route);
    let states = prefixes(g, tt, clock, &route);
    let mut seen = HashSet::from([route.clone()]);
    let mut accepted = vec![(elapsed(clock, *states.last().unwrap()), route)];
    let mut candidates = BinaryHeap::new();
    while accepted.len() < k {
        let path = &accepted.last().unwrap().1;
        let states = prefixes(g, tt, clock, path);
        let spurs: Vec<_> = (0..path.len() - 1)
            .into_par_iter()
            .filter_map(|i| {
                let spur = path[i];
                let root = &path[..=i];
                let avoid_nodes = root[..i].iter().copied().collect();
                let avoid_arcs = accepted
                    .iter()
                    .map(|(_, route)| route)
                    .filter(|route| route.len() > i + 1 && route.starts_with(root))
                    .map(|route| (spur, route[i + 1]))
                    .collect();
                let options = PairOptions {
                    avoid_nodes: Some(&avoid_nodes),
                    avoid_arcs: Some(&avoid_arcs),
                    initial: Some(states[i]),
                    ..PairOptions::default()
                };
                let (cost, suffix) = search(spur, &options);
                if !cost.is_finite() {
                    return None;
                }
                let route: Vec<_> = root[..i]
                    .iter()
                    .copied()
                    .chain(erase_loops(suffix))
                    .collect();
                let states = prefixes(g, tt, clock, &route);
                let cost = elapsed(clock, *states.last().unwrap());
                (cost.is_finite() && cost <= cutoff).then_some((cost.to_bits(), route))
            })
            .collect();
        for (cost, route) in spurs {
            if seen.insert(route.clone()) {
                candidates.push(Reverse((cost, route)));
            }
        }
        let Some(Reverse((cost, route))) = candidates.pop() else {
            break;
        };
        accepted.push((f32::from_bits(cost), route));
    }
    accepted
}

type Street = (i32, i32);

fn streets(route: &[i32]) -> impl Iterator<Item = Street> + '_ {
    route.windows(2).map(|e| (e[0].min(e[1]), e[0].max(e[1])))
}

struct TimedRoute {
    cost: f32,
    nodes: Vec<i32>,
    streets: HashSet<Street>,
}

impl TimedRoute {
    fn overlap(&self, other: &Self, g: Csr, weights: &[f32]) -> f32 {
        if self.cost == 0.0 {
            return 1.0;
        }
        let shared = streets(&self.nodes)
            .zip(self.nodes.windows(2))
            .filter(|(street, _)| other.streets.contains(street))
            .map(|(_, e)| weights[arc_index(g, e[0], e[1])])
            .sum::<f32>();
        (shared / self.cost).min(1.0)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn alternatives(
    g: Csr,
    tt: &Timetable,
    weights: &[f32],
    source: i32,
    target: i32,
    k: usize,
    penalty: f32,
    max_overlap: f32,
    max_cost_ratio: f32,
    cutoff: f32,
    clock: ClockOptions,
    sc: &mut TdScratch,
) -> Vec<Alternative> {
    let mut kept: Vec<TimedRoute> = Vec::new();
    let mut seen = HashSet::new();
    let mut delays = vec![0.0; g.data.len()];
    let mut shortest = f32::INFINITY;
    let mut by_street: HashMap<Street, f32> = HashMap::new();
    for _ in 0..k.saturating_mul(4) {
        let options = PairOptions {
            penalties: Some(&delays),
            ..PairOptions::default()
        };
        let (found, nodes) =
            shortest_pair(g, tt, source, target, f32::INFINITY, clock, &options, sc);
        if !found.is_finite() {
            break;
        }
        let nodes = erase_loops(nodes);
        let states = prefixes(g, tt, clock, &nodes);
        let cost = elapsed(clock, *states.last().unwrap());
        if kept.is_empty() {
            if cost > cutoff {
                break;
            }
            shortest = cost;
        }
        if seen.insert(nodes.clone())
            && cost <= cutoff
            && (kept.is_empty() || cost <= shortest * max_cost_ratio)
        {
            let route = TimedRoute {
                cost,
                streets: streets(&nodes).collect(),
                nodes: nodes.clone(),
            };
            if kept
                .iter()
                .all(|other| route.overlap(other, g, weights) <= max_overlap)
            {
                kept.push(route);
                if kept.len() == k {
                    break;
                }
            }
        }
        let mut changed = false;
        for (street, edge) in streets(&nodes).zip(nodes.windows(2)) {
            let (u, v) = (edge[0], edge[1]);
            let arc = arc_index(g, u, v);
            if weights[arc] == 0.0 {
                continue;
            }
            let factor = by_street.entry(street).or_insert(1.0);
            *factor *= penalty;
            delays[arc] = weights[arc] * (*factor - 1.0);
            changed = true;
            if let Some(offset) = g.row(v as usize).0.iter().position(|&col| col == u) {
                let back = g.indptr[v as usize] as usize + offset;
                if weights[back] > 0.0 {
                    delays[back] = weights[back] * (*factor - 1.0);
                }
            }
        }
        if !changed {
            break;
        }
    }
    kept.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let overlaps: Vec<_> = kept
        .iter()
        .enumerate()
        .map(|(i, route)| {
            kept.iter()
                .enumerate()
                .filter(|(j, _)| i != *j)
                .map(|(_, other)| route.overlap(other, g, weights))
                .fold(0.0, f32::max)
        })
        .collect();
    kept.into_iter()
        .zip(overlaps)
        .map(|(r, o)| (r.cost, o, r.nodes))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timetable::BOARD_WAIT;

    #[test]
    fn yen_and_penalties_follow_separate_schedules() {
        let g = Csr {
            indptr: &[0, 1, 3, 4, 5, 6, 7, 7],
            indices: &[1, 2, 4, 3, 6, 5, 6],
            data: &[3.0, 80.0, 60.0, 50.0, 0.0, 40.0, 0.0],
        };
        let tt = Timetable::build(
            g,
            &[1, 1, 2, 4],
            &[2, 4, 3, 5],
            &[BOARD_WAIT, BOARD_WAIT, 0, 1],
            &[0, 2, 4],
            &[9.0, 24.0, 15.0, 25.0],
            &[13.0, 28.0, 17.0, 27.0],
        )
        .unwrap();
        let clock = ClockOptions {
            departure: 2.0,
            max_boardings: Some(1),
            min_transfer_min: 5.0,
        };
        let expected = vec![(11.0, vec![0, 1, 2, 3, 6]), (15.0, vec![0, 1, 4, 5, 6])];
        assert_eq!(
            k_shortest(g, &tt, 0, 3, f32::INFINITY, clock, |spur, options| {
                shortest_pair(
                    g,
                    &tt,
                    spur,
                    6,
                    f32::INFINITY,
                    clock,
                    options,
                    &mut TdScratch::new(g.n()),
                )
            }),
            expected,
        );
        let weights = tt.lower_weights(g);
        assert_eq!(weights, vec![3.0, 0.0, 0.0, 4.0, 0.0, 2.0, 0.0]);
        let found = alternatives(
            g,
            &tt,
            &weights,
            0,
            6,
            2,
            4.0,
            0.7,
            1.4,
            f32::INFINITY,
            clock,
            &mut TdScratch::new(g.n()),
        );
        assert_eq!(
            found
                .into_iter()
                .map(|(cost, _, path)| (cost, path))
                .collect::<Vec<_>>(),
            expected,
        );
    }
}
